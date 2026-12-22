pub mod budget;
pub mod engines;
pub mod integrity;
pub mod process;
pub mod registry;
pub mod traits;
pub mod types;

use std::sync::{Arc, Condvar, Mutex};
use traits::InferenceEngine;
use types::{InferenceOutput, InferenceTaskRequest};

pub struct AppState {
    pub registry: Mutex<registry::ModelRegistry>,
    pub load_slot_condvar: Condvar,
    pub residency_changed: Arc<tokio::sync::Notify>,
}

impl AppState {
    pub fn new(config: &crate::config::ModelRegistry) -> Self {
        Self {
            registry: Mutex::new(registry::ModelRegistry::new(config.clone())),
            load_slot_condvar: Condvar::new(),
            residency_changed: Arc::new(tokio::sync::Notify::new()),
        }
    }

    pub fn notify_residency_changed(&self) {
        self.residency_changed.notify_waiters();
    }

    pub fn get_engine(&self, id: &str) -> Result<Arc<dyn InferenceEngine>, String> {
        self.get_engine_inner(id, None, false)
    }

    pub fn load_model(&self, id: &str) -> Result<(), String> {
        let model = {
            let registry = self.registry.lock().map_err(|err| err.to_string())?;
            registry
                .config
                .models
                .iter()
                .find(|model| model.id == id)
                .filter(|model| model.is_local())
                .cloned()
                .ok_or_else(|| format!("Select an exact local model ID: '{id}'"))?
        };
        self.get_local_engine(&model, false).map(drop)
    }

    pub fn unload_model(&self, id: &str) -> Result<bool, String> {
        let engine = {
            let mut registry = self.registry.lock().map_err(|err| err.to_string())?;
            if !registry
                .config
                .models
                .iter()
                .any(|model| model.id == id && model.is_local())
            {
                return Err(format!("Select an exact local model ID: '{id}'"));
            }
            if registry.loading.contains_key(id) {
                return Err(format!(
                    "Model '{id}' is still loading; retry when loading finishes"
                ));
            }
            if registry
                .engines
                .get(id)
                .is_some_and(|engine| Arc::strong_count(engine) > 1)
            {
                return Err(format!(
                    "Model '{id}' is in use; retry after its requests finish"
                ));
            }
            let engine = registry.engines.remove(id);
            registry.engine_configs.remove(id);
            registry.lru_keys.retain(|key| key != id);
            registry.last_used.remove(id);
            registry.load_durations.remove(id);
            registry.load_evictions.remove(id);
            engine
        };
        let unloaded = engine.is_some();
        drop(engine);
        if unloaded {
            crate::telemetry::model_evicted(id, "manually unloaded");
            self.load_slot_condvar.notify_all();
            self.notify_residency_changed();
        }
        Ok(unloaded)
    }

    pub fn get_local_engine(
        &self,
        expected: &crate::config::ModelConfig,
        resident_only: bool,
    ) -> Result<Arc<dyn InferenceEngine>, String> {
        self.get_engine_inner(&expected.id, Some(expected), resident_only)
    }

    fn get_engine_inner(
        &self,
        id: &str,
        expected: Option<&crate::config::ModelConfig>,
        resident_only: bool,
    ) -> Result<Arc<dyn InferenceEngine>, String> {
        loop {
            let mut registry = self
                .registry
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());

            if let Some(expected) = expected {
                if !expected.is_local()
                    || !registry
                        .config
                        .models
                        .iter()
                        .any(|model| model.id == id && model == expected)
                {
                    return Err(
                        "Local model configuration changed before engine acquisition".into(),
                    );
                }
                if registry.engines.contains_key(id)
                    && registry.engine_configs.get(id) != Some(expected)
                {
                    return Err(
                        "Resident engine does not match the checked local configuration".into(),
                    );
                }
            }

            if let Some(engine) = registry.get_loaded(id) {
                return Ok(engine);
            }
            if resident_only {
                return Err("Model is no longer resident".into());
            }

            if let Some(model) = registry.config.find(id) {
                if engines::speech::requires_live_session(model) {
                    return Err(engines::speech::LIVE_ONLY.into());
                }
                if model
                    .engine_plan()
                    .iter()
                    .any(|kind| registry.updating_engines.contains(kind))
                {
                    drop(
                        self.load_slot_condvar
                            .wait(registry)
                            .unwrap_or_else(|p| p.into_inner()),
                    );
                    continue;
                }
            }

            if let Some(barrier) = registry.get_loading(id) {
                drop(registry);
                let mut state = barrier.mutex.lock().unwrap_or_else(|p| p.into_inner());
                while let registry::LoadState::Loading = *state {
                    state = barrier
                        .condvar
                        .wait(state)
                        .unwrap_or_else(|p| p.into_inner());
                }
                match &*state {
                    registry::LoadState::Ready(res) => {
                        if expected.is_none() || res.is_err() {
                            return res.clone();
                        }
                        continue;
                    }
                    registry::LoadState::Loading => unreachable!(),
                }
            }

            if !registry.loading.is_empty() {
                registry = self
                    .load_slot_condvar
                    .wait(registry)
                    .unwrap_or_else(|p| p.into_inner());
                continue;
            }

            let (model_config, server_config, vram_before, barrier) = registry.prepare_load(id)?;
            self.notify_residency_changed();

            let canonical_id = model_config.id.clone();

            drop(registry);

            struct LoadGuard<'a> {
                canonical_id: String,
                barrier: Arc<registry::LoadBarrier>,
                state: &'a AppState,
                completed: bool,
            }
            impl<'a> Drop for LoadGuard<'a> {
                fn drop(&mut self) {
                    if !self.completed {
                        let mut reg = self
                            .state
                            .registry
                            .lock()
                            .unwrap_or_else(|p| p.into_inner());
                        let err_msg = format!(
                            "Model '{}' loading panicked or aborted unexpectedly",
                            self.canonical_id
                        );
                        reg.fail_load(&self.canonical_id, &err_msg);
                        let mut st = self.barrier.mutex.lock().unwrap_or_else(|p| p.into_inner());
                        *st = registry::LoadState::Ready(Err(err_msg));
                        self.barrier.condvar.notify_all();
                        self.state.load_slot_condvar.notify_all();
                        self.state.notify_residency_changed();
                    }
                }
            }

            let mut guard = LoadGuard {
                canonical_id: canonical_id.clone(),
                barrier: barrier.clone(),
                state: self,
                completed: false,
            };

            let load_started = std::time::Instant::now();
            let load_res =
                registry::ModelRegistry::create_engine(&model_config, &server_config, vram_before);

            let mut registry = self
                .registry
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());

            guard.completed = true;

            match load_res {
                Ok((engine, engine_kind)) => {
                    registry.finish_load(
                        &model_config,
                        engine.clone(),
                        engine_kind,
                        load_started,
                        vram_before,
                    );
                    let mut st = barrier.mutex.lock().unwrap_or_else(|p| p.into_inner());
                    *st = registry::LoadState::Ready(Ok(engine.clone()));
                    barrier.condvar.notify_all();
                    self.load_slot_condvar.notify_all();
                    self.notify_residency_changed();
                    return Ok(engine);
                }
                Err(e) => {
                    let err_msg = format!("Failed to load model '{}': {}", canonical_id, e);
                    registry.fail_load(&canonical_id, &err_msg);
                    let mut st = barrier.mutex.lock().unwrap_or_else(|p| p.into_inner());
                    *st = registry::LoadState::Ready(Err(err_msg.clone()));
                    barrier.condvar.notify_all();
                    self.load_slot_condvar.notify_all();
                    self.notify_residency_changed();
                    return Err(err_msg);
                }
            }
        }
    }

    pub fn try_reserve_engine_update(
        self: &Arc<Self>,
        kind: crate::config::EngineKind,
    ) -> Option<EngineUpdateGuard> {
        let mut registry = self.registry.lock().unwrap_or_else(|p| p.into_inner());
        registry
            .engine_leases
            .retain(|(_, lease)| lease.strong_count() > 0);
        if !registry.loading.is_empty()
            || registry.updating_engines.contains(&kind)
            || registry
                .engine_leases
                .iter()
                .any(|(k, lease)| *k == kind && lease.strong_count() > 0)
        {
            return None;
        }
        registry.updating_engines.insert(kind);
        Some(EngineUpdateGuard {
            state: self.clone(),
            kind,
        })
    }

    pub fn evict_idle(&self, idle: std::time::Duration) -> Vec<String> {
        let mut registry = self
            .registry
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let evicted = registry.evict_idle(idle);
        if !evicted.is_empty() {
            self.load_slot_condvar.notify_all();
            self.notify_residency_changed();
        }
        evicted
    }

    pub fn loaded_models(&self) -> Vec<String> {
        let registry = self
            .registry
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        registry.loaded_models()
    }

    pub fn execute_task(
        &self,
        engine_id: &str,
        task: &InferenceTaskRequest,
        on_token: Option<&mut dyn FnMut(&str) -> bool>,
    ) -> Result<InferenceOutput, String> {
        let engine = self.get_engine(engine_id)?;
        engine.execute(task, on_token).map_err(|e| e.to_string())
    }
}

pub struct EngineUpdateGuard {
    state: Arc<AppState>,
    kind: crate::config::EngineKind,
}
impl Drop for EngineUpdateGuard {
    fn drop(&mut self) {
        let mut registry = self
            .state
            .registry
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        registry.updating_engines.remove(&self.kind);
        self.state.load_slot_condvar.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    struct MockEngine(&'static str);
    impl traits::InferenceEngine for MockEngine {
        fn is_alive(&self) -> bool {
            self.0 != "exited"
        }
        fn id(&self) -> &str {
            self.0
        }
        fn execute(
            &self,
            _: &types::InferenceTaskRequest,
            _: Option<&mut dyn FnMut(&str) -> bool>,
        ) -> Result<types::InferenceOutput, Box<dyn std::error::Error>> {
            Err("not used in mock".into())
        }
    }

    #[test]
    fn manual_model_controls_require_local_ids_and_refuse_busy_unloads() {
        use crate::config::{EngineKind, ModelConfig, ModelRegistry, ProviderType};
        let entry: crate::schema::ModelEntry = serde_json::from_value(serde_json::json!({
            "id":"manual-fixture", "name":"fixture", "tasks":["text-to-text"],
            "aliases":["alias"], "engine":["llama-server"],
            "local":{"path":"missing-manual-model.gguf"}
        }))
        .unwrap();
        let mut local = ModelConfig::try_from(entry).unwrap();
        local.model_path = std::env::temp_dir()
            .join(format!("missing-{}.gguf", crate::setup::generate_api_key()))
            .to_string_lossy()
            .into_owned();
        let mut cloud = local.clone();
        cloud.id = "cloud".into();
        cloud.provider = ProviderType::OpenAi;
        let config = ModelRegistry {
            models: vec![local.clone(), cloud],
            ..Default::default()
        };
        let state = Arc::new(AppState::new(&config));
        for id in ["alias", "cloud", "unknown"] {
            assert!(state.load_model(id).is_err());
            assert!(state.unload_model(id).is_err());
        }
        assert!(!state.unload_model(&local.id).unwrap());
        assert!(
            state
                .load_model(&local.id)
                .unwrap_err()
                .contains("file not found")
        );
        assert!(state.registry.lock().unwrap().loading.is_empty());

        struct DropProbe {
            state: std::sync::Weak<AppState>,
            dropped_outside_lock: Arc<std::sync::atomic::AtomicBool>,
        }
        impl InferenceEngine for DropProbe {
            fn id(&self) -> &str {
                "manual-fixture"
            }
            fn execute(
                &self,
                _: &InferenceTaskRequest,
                _: Option<&mut dyn FnMut(&str) -> bool>,
            ) -> Result<types::InferenceOutput, Box<dyn std::error::Error>> {
                panic!("manual load must not run inference")
            }
        }
        impl Drop for DropProbe {
            fn drop(&mut self) {
                self.dropped_outside_lock.store(
                    self.state.upgrade().unwrap().registry.try_lock().is_ok(),
                    std::sync::atomic::Ordering::SeqCst,
                );
            }
        }
        let dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let engine: Arc<dyn InferenceEngine> = Arc::new(DropProbe {
            state: Arc::downgrade(&state),
            dropped_outside_lock: dropped.clone(),
        });
        state.registry.lock().unwrap().finish_load(
            &local,
            engine.clone(),
            EngineKind::LlamaServer,
            std::time::Instant::now(),
            None,
        );
        state.load_model(&local.id).unwrap();
        assert!(
            state
                .unload_model(&local.id)
                .unwrap_err()
                .contains("in use")
        );
        drop(engine);
        state
            .registry
            .lock()
            .unwrap()
            .loading
            .insert(local.id.clone(), Arc::new(registry::LoadBarrier::new()));
        assert!(
            state
                .unload_model(&local.id)
                .unwrap_err()
                .contains("still loading")
        );
        state.registry.lock().unwrap().loading.clear();
        assert!(state.unload_model(&local.id).unwrap());
        assert!(dropped.load(std::sync::atomic::Ordering::SeqCst));
        assert!(!state.unload_model(&local.id).unwrap());
        let registry = state.registry.lock().unwrap();
        assert!(
            registry.engines.is_empty()
                && registry.engine_configs.is_empty()
                && registry.lru_keys.is_empty()
                && registry.last_used.is_empty()
                && registry.load_durations.is_empty()
                && registry.load_evictions.is_empty()
        );
    }

    #[test]
    fn update_reservation_waits_for_live_leases_and_loads() {
        use crate::config::EngineKind;
        let state = Arc::new(AppState::new(&crate::config::ModelRegistry::default()));
        let engine: Arc<dyn traits::InferenceEngine> = Arc::new(MockEngine("loaded"));
        {
            let mut registry = state.registry.lock().unwrap();
            registry
                .engine_leases
                .push((EngineKind::AudioCpp, Arc::downgrade(&engine)));
        }
        assert!(
            state
                .try_reserve_engine_update(EngineKind::AudioCpp)
                .is_none()
        );
        assert!(
            state
                .try_reserve_engine_update(EngineKind::LlamaServer)
                .is_some()
        );
        drop(engine);
        {
            let mut registry = state.registry.lock().unwrap();
            registry
                .loading
                .insert("pending".into(), Arc::new(registry::LoadBarrier::new()));
        }
        assert!(
            state
                .try_reserve_engine_update(EngineKind::AudioCpp)
                .is_none()
        );
        state.registry.lock().unwrap().loading.clear();
        let guard = state
            .try_reserve_engine_update(EngineKind::AudioCpp)
            .unwrap();
        assert!(
            state
                .try_reserve_engine_update(EngineKind::AudioCpp)
                .is_none()
        );
        drop(guard);
        assert!(
            state
                .try_reserve_engine_update(EngineKind::AudioCpp)
                .is_some()
        );
    }

    #[test]
    fn model_load_waits_until_update_reservation_is_released() {
        let entry: crate::schema::ModelEntry = serde_json::from_value(serde_json::json!({
            "id":"update-fixture","name":"fixture","modality":"TextToSpeech",
            "engine":{"supported":["audio-cpp"]},"local":{"path":"Cargo.toml"},"extra":{}
        }))
        .unwrap();
        let mut config = crate::config::ModelRegistry::default();
        config
            .models
            .push(crate::config::ModelConfig::try_from(entry).unwrap());
        let state = Arc::new(AppState::new(&config));
        let guard = state
            .try_reserve_engine_update(crate::config::EngineKind::AudioCpp)
            .unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let worker_state = state.clone();
        let worker = std::thread::spawn(move || {
            let _ = tx.send(
                worker_state
                    .get_engine("update-fixture")
                    .map(|engine| engine.id().to_owned()),
            );
        });
        assert!(rx.recv_timeout(Duration::from_millis(100)).is_err());
        {
            let mut registry = state.registry.lock().unwrap();
            registry
                .engines
                .insert("update-fixture".into(), Arc::new(MockEngine("fixture")));
        }
        drop(guard);
        assert_eq!(
            rx.recv_timeout(Duration::from_secs(2)).unwrap().unwrap(),
            "fixture"
        );
        worker.join().unwrap();
    }

    #[test]
    fn dead_backend_is_evicted_before_reuse() {
        let state = AppState::new(&crate::config::ModelRegistry::default());
        let mut reg = state.registry.lock().unwrap();
        reg.engines
            .insert("gone".into(), Arc::new(MockEngine("exited")));
        assert!(reg.get_loaded("gone").is_none());
        assert!(!reg.is_model_loaded("gone"));
    }

    #[test]
    fn test_get_loaded_fast_path() {
        let state = AppState::new(&crate::config::ModelRegistry::default());
        {
            let mut reg = state.registry.lock().unwrap();
            reg.engines
                .insert("m1".to_string(), Arc::new(MockEngine("m1")));
        }

        let engine = state.get_engine("m1").expect("should return loaded model");
        assert_eq!(engine.id(), "m1");
    }

    fn wait_for_load_waiters(barrier: &Arc<registry::LoadBarrier>, count: usize) {
        // The test and registry own one reference each. Every waiting caller holds a clone.
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while Arc::strong_count(barrier) < count + 2 {
            assert!(
                std::time::Instant::now() < deadline,
                "load waiters did not arrive"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn test_concurrent_waiting_on_loading_barrier() {
        let state = Arc::new(AppState::new(&crate::config::ModelRegistry::default()));

        let barrier = Arc::new(registry::LoadBarrier::new());
        {
            let mut reg = state.registry.lock().unwrap();
            reg.loading.insert("m2".to_string(), barrier.clone());
        }

        let handles: Vec<_> = (0..5)
            .map(|_| {
                let state_clone = state.clone();
                std::thread::spawn(move || state_clone.get_engine("m2"))
            })
            .collect();

        wait_for_load_waiters(&barrier, handles.len());

        let loaded_engine: Arc<dyn traits::InferenceEngine> = Arc::new(MockEngine("m2"));
        {
            let mut reg = state.registry.lock().unwrap();
            reg.engines.insert("m2".to_string(), loaded_engine.clone());
            reg.loading.remove("m2");
            let mut st = barrier.mutex.lock().unwrap();
            *st = registry::LoadState::Ready(Ok(loaded_engine.clone()));
            barrier.condvar.notify_all();
        }

        for h in handles {
            let res = h.join().unwrap();
            assert!(res.is_ok());
            assert_eq!(res.unwrap().id(), "m2");
        }
    }

    #[test]
    fn test_concurrent_waiting_on_loading_barrier_failure() {
        let state = Arc::new(AppState::new(&crate::config::ModelRegistry::default()));

        let barrier = Arc::new(registry::LoadBarrier::new());
        {
            let mut reg = state.registry.lock().unwrap();
            reg.loading.insert("m3".to_string(), barrier.clone());
        }

        let handles: Vec<_> = (0..3)
            .map(|_| {
                let state_clone = state.clone();
                std::thread::spawn(move || state_clone.get_engine("m3"))
            })
            .collect();

        wait_for_load_waiters(&barrier, handles.len());

        {
            let mut reg = state.registry.lock().unwrap();
            reg.loading.remove("m3");
            let mut st = barrier.mutex.lock().unwrap();
            *st = registry::LoadState::Ready(Err("Simulated VRAM OOM error".to_string()));
            barrier.condvar.notify_all();
        }

        for h in handles {
            let res = h.join().unwrap();
            match res {
                Err(err) => assert!(err.contains("Simulated VRAM OOM error")),
                Ok(_) => panic!("Expected error from failed loading barrier"),
            }
        }
    }

    #[test]
    fn test_smart_lru_eviction_prefers_idle_models() {
        let mut reg = registry::ModelRegistry::new(crate::config::ModelRegistry::default());
        let e1: Arc<dyn traits::InferenceEngine> = Arc::new(MockEngine("e1"));
        let e2: Arc<dyn traits::InferenceEngine> = Arc::new(MockEngine("e2"));

        reg.engines.insert("e1".to_string(), e1.clone());
        reg.lru_keys.push("e1".to_string());

        reg.engines.insert("e2".to_string(), e2);
        reg.lru_keys.push("e2".to_string());

        assert_eq!(Arc::strong_count(&e1), 2);
        assert_eq!(Arc::strong_count(reg.engines.get("e2").unwrap()), 1);

        let evicted = reg.evict_lru();
        assert_eq!(evicted, Some("e2".to_string()));
        assert!(reg.engines.contains_key("e1"));
        assert!(!reg.engines.contains_key("e2"));
    }
}
