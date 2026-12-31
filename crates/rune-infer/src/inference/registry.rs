use crate::config::{EngineKind, ModelConfig, ModelRegistry as ConfigRegistry, ServerConfig};
use crate::inference::traits::InferenceEngine;
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

#[derive(Clone)]
pub enum LoadState {
    Loading,
    Ready(Result<Arc<dyn InferenceEngine>, String>),
}

pub struct LoadBarrier {
    pub mutex: Mutex<LoadState>,
    pub condvar: Condvar,
}

impl LoadBarrier {
    pub fn new() -> Self {
        Self {
            mutex: Mutex::new(LoadState::Loading),
            condvar: Condvar::new(),
        }
    }
}

impl Default for LoadBarrier {
    fn default() -> Self {
        Self::new()
    }
}

pub struct ModelRegistry {
    pub(crate) config: ConfigRegistry,
    pub(crate) engines: HashMap<String, Arc<dyn InferenceEngine>>,
    pub(crate) engine_configs: HashMap<String, ModelConfig>,
    pub(crate) lru_keys: Vec<String>,
    pub(crate) last_used: HashMap<String, Instant>,
    pub(crate) loading: HashMap<String, Arc<LoadBarrier>>,
    pub(crate) load_durations: HashMap<String, u64>,
    pub(crate) last_evicted: Option<String>,
    pub(crate) load_evictions: HashMap<String, Option<String>>,
    pub(crate) engine_leases: Vec<(EngineKind, std::sync::Weak<dyn InferenceEngine>)>,
    pub(crate) updating_engines: std::collections::HashSet<EngineKind>,
    /// Requests waiting for a model in use to finish, in arrival order.
    pub(crate) line: VecDeque<u64>,
    next_ticket: u64,
}

impl ModelRegistry {
    pub(crate) fn selected_engine_kind(&self, id: &str) -> Option<EngineKind> {
        let selected = self.engines.get(id)?;
        self.engine_leases.iter().find_map(|(kind, lease)| {
            lease
                .upgrade()
                .filter(|engine| Arc::ptr_eq(engine, selected))
                .map(|_| *kind)
        })
    }

    pub fn new(config: ConfigRegistry) -> Self {
        tracing::info!(
            "[ModelRegistry] Initialized model catalog with {} models configured.",
            config.models.len()
        );
        tracing::info!(
            "[ModelRegistry] Lazy loading enabled: No models are preloaded into VRAM/RAM."
        );
        Self {
            config,
            engines: HashMap::new(),
            engine_configs: HashMap::new(),
            lru_keys: Vec::new(),
            last_used: HashMap::new(),
            loading: HashMap::new(),
            load_durations: HashMap::new(),
            last_evicted: None,
            load_evictions: HashMap::new(),
            engine_leases: Vec::new(),
            updating_engines: std::collections::HashSet::new(),
            line: VecDeque::new(),
            next_ticket: 0,
        }
    }

    pub fn evict_idle(&mut self, idle: Duration) -> Vec<String> {
        let now = Instant::now();
        let mut victims = Vec::new();
        for (id, engine) in &self.engines {
            if Arc::strong_count(engine) > 1 {
                self.last_used.insert(id.clone(), now);
                continue;
            }
            let since = self
                .last_used
                .get(id)
                .map_or(Duration::MAX, |t| now.duration_since(*t));
            if since >= idle {
                victims.push(id.clone());
            }
        }
        for id in &victims {
            self.engines.remove(id);
            self.engine_configs.remove(id);
            self.last_used.remove(id);
            self.lru_keys.retain(|k| k != id);
            crate::telemetry::model_evicted(id, &format!("idle for {}s", idle.as_secs()));
        }
        victims
    }

    pub fn loaded_models(&self) -> Vec<String> {
        self.engines.keys().cloned().collect()
    }

    pub fn loading_models(&self) -> Vec<String> {
        self.loading.keys().cloned().collect()
    }

    pub fn reload_catalog(&mut self, new_config: ConfigRegistry) {
        self.config = new_config;
    }

    pub fn get_loaded(&mut self, id: &str) -> Option<Arc<dyn InferenceEngine>> {
        let key = if self.engines.contains_key(id) {
            id.to_owned()
        } else {
            self.config.find(id)?.id.clone()
        };
        let engine = self.engines.get(&key)?;
        if !engine.is_alive() {
            self.engines.remove(&key);
            self.engine_configs.remove(&key);
            self.last_used.remove(&key);
            self.lru_keys.retain(|k| k != &key);
            crate::telemetry::model_evicted(&key, "backend exited");
            return None;
        }
        let engine = Arc::clone(engine);
        self.touch_lru(&key);
        self.last_used.insert(key, Instant::now());
        Some(engine)
    }

    pub fn get_loading(&self, id: &str) -> Option<Arc<LoadBarrier>> {
        if let Some(barrier) = self.loading.get(id).cloned() {
            return Some(barrier);
        }
        if let Some(canonical) = self.config.find(id).map(|m| &m.id) {
            return self.loading.get(canonical).cloned();
        }
        None
    }

    pub fn prepare_load(
        &mut self,
        id: &str,
    ) -> Result<(ModelConfig, ServerConfig, Option<u64>, Arc<LoadBarrier>), String> {
        let model_config = self
            .config
            .find(id)
            .ok_or_else(|| format!("Model '{}' not found in the model catalog", id))?
            .clone();
        tracing::info!(
            "[ModelRegistry] Lazy-loading model '{}' ({}) on demand...",
            model_config.id,
            model_config.name
        );

        let vram_before = Self::detect_used_gpu_vram();
        crate::telemetry::model_loading(&model_config.id);

        let barrier = Arc::new(LoadBarrier::new());
        self.loading
            .insert(model_config.id.clone(), barrier.clone());

        Ok((
            model_config,
            self.config.server.clone(),
            vram_before,
            barrier,
        ))
    }

    pub fn finish_load(
        &mut self,
        model: &ModelConfig,
        engine: Arc<dyn InferenceEngine>,
        engine_kind: EngineKind,
        load_started: Instant,
        vram_before: Option<u64>,
    ) {
        let canonical_id = model.id.clone();
        let engine_name = engine
            .inventory_name()
            .unwrap_or_else(|| engine_kind.as_str());

        let vram_detail = match (vram_before, Self::detect_used_gpu_vram()) {
            (Some(before), Some(after)) => format!(
                "{engine_name} · +{} VRAM",
                Self::format_bytes(after.saturating_sub(before))
            ),
            _ => engine_name.to_string(),
        };
        let elapsed_ms = load_started.elapsed().as_millis() as u64;
        self.load_durations.insert(canonical_id.clone(), elapsed_ms);
        self.load_evictions
            .insert(canonical_id.clone(), self.last_evicted.clone());
        crate::telemetry::model_loaded(&canonical_id, elapsed_ms as u128, &vram_detail);

        self.engine_leases
            .push((engine_kind, Arc::downgrade(&engine)));
        self.engines.insert(canonical_id.clone(), engine);
        self.engine_configs
            .insert(canonical_id.clone(), model.clone());
        self.touch_lru(&canonical_id);
        self.last_used.insert(canonical_id.clone(), Instant::now());
        self.loading.remove(&canonical_id);
    }

    pub fn get_load_duration_ms(&self, id: &str) -> Option<u64> {
        self.load_durations.get(id).copied()
    }

    pub fn last_evicted(&self) -> Option<String> {
        self.last_evicted.clone()
    }

    pub fn get_load_eviction(&self, id: &str) -> Option<String> {
        self.load_evictions.get(id).cloned().flatten()
    }

    pub fn is_model_loaded(&self, id: &str) -> bool {
        self.engines.contains_key(id)
    }

    pub fn fail_load(&mut self, id: &str, err_msg: &str) {
        let canonical_id = self
            .config
            .find(id)
            .map(|m| m.id.clone())
            .unwrap_or_else(|| id.to_string());
        crate::telemetry::model_failed(&canonical_id, err_msg);
        self.loading.remove(&canonical_id);
    }

    pub fn touch_lru(&mut self, id: &str) {
        if let Some(pos) = self.lru_keys.iter().position(|k| k == id) {
            let key = self.lru_keys.remove(pos);
            self.lru_keys.push(key);
        } else {
            self.lru_keys.push(id.to_string());
        }
    }

    pub(crate) fn join_line(&mut self) -> u64 {
        self.next_ticket += 1;
        self.line.push_back(self.next_ticket);
        self.next_ticket
    }

    /// Whether nobody is ahead of this request.
    pub(crate) fn is_next(&self, ticket: Option<u64>) -> bool {
        self.line.front().is_none_or(|first| ticket == Some(*first))
    }

    pub(crate) fn all_in_use(&self) -> bool {
        self.engines
            .values()
            .all(|engine| Arc::strong_count(engine) > 1)
    }

    /// Unloads idle models until `id` has a slot and enough GPU memory. `false` means the
    /// models left are in use, so the caller has to wait. `gpu` measures total and used bytes.
    pub(crate) fn make_room(&mut self, id: &str, gpu: impl Fn() -> Option<(u64, u64)>) -> bool {
        let server = self.config.server.clone();
        let Some(model) = self.config.find(id) else {
            return true;
        };
        let need = crate::inference::budget::required_vram(model, &server);
        self.last_evicted = None;
        while !self.engines.is_empty() {
            let slot =
                server.max_loaded_models == 0 || self.engines.len() < server.max_loaded_models;
            if slot && (need == 0 || self.fits(need, &server, gpu())) {
                break;
            }
            if self.evict_lru().is_none() {
                return false;
            }
        }
        true
    }

    fn fits(&self, need: u64, server: &ServerConfig, gpu: Option<(u64, u64)>) -> bool {
        let Some((total, used)) = gpu else {
            return true;
        };
        // Some engines take most of their memory at the first request, not when they load.
        let promised: u64 = self
            .engine_configs
            .values()
            .map(|model| crate::inference::budget::required_vram(model, server))
            .sum();
        let usable = (total as f64 * server.vram_budget_ratio.clamp(0.0, 1.0)) as u64;
        need <= usable.saturating_sub(used.max(promised))
    }

    /// Unloads the model that has been idle longest. A model in use is never unloaded: its
    /// process would keep its GPU memory while the next model loads.
    pub fn evict_lru(&mut self) -> Option<String> {
        let victim_id = self
            .engines
            .iter()
            .filter(|(_, engine)| Arc::strong_count(engine) <= 1)
            .map(|(id, _)| id)
            .min_by_key(|id| self.lru_keys.iter().position(|key| key == *id))
            .cloned()?;
        self.engines.remove(&victim_id);
        self.engine_configs.remove(&victim_id);
        self.last_used.remove(&victim_id);
        self.lru_keys.retain(|key| key != &victim_id);
        self.last_evicted = Some(victim_id.clone());
        crate::telemetry::model_evicted(&victim_id, "least recently used");
        tracing::info!("[ModelRegistry] Evicted '{victim_id}' to make room for another model");
        Some(victim_id)
    }

    #[inline]
    pub fn format_bytes(bytes: u64) -> String {
        crate::inference::budget::format_bytes(bytes)
    }

    #[inline]
    pub fn format_params(params: u64) -> String {
        crate::inference::budget::format_params(params)
    }

    #[inline]
    pub fn format_tokens(tokens: u32) -> String {
        crate::inference::budget::format_tokens(tokens)
    }

    #[inline]
    pub fn detect_total_gpu_vram() -> Option<u64> {
        crate::inference::budget::detect_total_gpu_vram()
    }

    #[inline]
    pub fn detect_used_gpu_vram() -> Option<u64> {
        crate::inference::budget::detect_used_gpu_vram()
    }

    pub fn create_engine(
        model: &ModelConfig,
        server: &ServerConfig,
        vram_before: Option<u64>,
    ) -> Result<(Arc<dyn InferenceEngine>, EngineKind), Box<dyn std::error::Error>> {
        if !std::path::Path::new(&model.model_path).exists() {
            return Err(format!(
                "Model '{}' file not found at path: {}",
                model.id, model.model_path
            )
            .into());
        }

        crate::inference::integrity::verify(model)?;

        Self::start_first_working(model, |kind| {
            Self::build_engine(kind, model, server, vram_before)
        })
    }

    fn start_first_working(
        model: &ModelConfig,
        mut build: impl FnMut(
            EngineKind,
        ) -> Result<Arc<dyn InferenceEngine>, Box<dyn std::error::Error>>,
    ) -> Result<(Arc<dyn InferenceEngine>, EngineKind), Box<dyn std::error::Error>> {
        let plan = model.engine_plan();
        let mut failures: Vec<String> = Vec::new();
        for (attempt, kind) in plan.iter().copied().enumerate() {
            if kind == EngineKind::Encoder {
                failures.push(
                    "encoder: synthetic output is unavailable for inference; configure a real inference engine"
                        .to_string(),
                );
                continue;
            }
            match build(kind) {
                Ok(engine) => {
                    if attempt > 0 {
                        tracing::warn!(
                            "[ModelRegistry] '{}' fell back to engine '{}' ({})",
                            model.id,
                            kind,
                            failures.join("; ")
                        );
                    }
                    return Ok((engine, kind));
                }
                Err(e) => {
                    tracing::warn!(
                        "[ModelRegistry] engine '{}' failed for '{}': {}",
                        kind,
                        model.id,
                        e
                    );
                    failures.push(format!("{kind}: {e}"));
                }
            }
        }
        Err(failures.join("; ").into())
    }

    fn build_engine(
        kind: EngineKind,
        model: &ModelConfig,
        server: &ServerConfig,
        vram_before: Option<u64>,
    ) -> Result<Arc<dyn InferenceEngine>, Box<dyn std::error::Error>> {
        let model_path = std::path::Path::new(&model.model_path);

        let model_vram =
            crate::inference::budget::model_weights_bytes(&model.model_path).unwrap_or(0);

        let param_info = if let Some(p) = model.total_params {
            format!("{} params", Self::format_params(p))
        } else {
            "Weights".to_string()
        };

        let capabilities_str = model.resolved_capabilities().join(", ");
        if kind == EngineKind::SpeechCpp {
            return Err(crate::inference::engines::speech::LIVE_ONLY.into());
        }
        if kind == EngineKind::TrellisCpp {
            return Ok(Arc::new(
                crate::inference::engines::trellis::TrellisEngine::new(model, server)?,
            ));
        }
        if kind == EngineKind::Keyhole {
            return Ok(Arc::new(
                crate::inference::engines::llama_server::LlamaServerEngine::keyhole(model)?,
            ));
        }
        if kind == EngineKind::Woof {
            return Ok(Arc::new(crate::inference::engines::woof::WoofEngine::new(
                model,
            )?));
        }
        if kind == EngineKind::Basalt {
            return Ok(Arc::new(
                crate::inference::engines::basalt::BasaltEngine::new(model)?,
            ));
        }
        if kind == EngineKind::Onnx {
            return Ok(Arc::new(crate::inference::engines::onnx::OnnxEngine::new(
                model,
            )?));
        }
        if kind == EngineKind::Gnm {
            return Ok(Arc::new(crate::inference::engines::gnm::GnmEngine::new(
                model.id.clone(),
                model_path,
                crate::inference::budget::calculate_ram_budget(server),
            )?));
        }
        if kind == EngineKind::Litert {
            return Ok(Arc::new(
                crate::inference::engines::litert::LiteRtEngine::new(model)?,
            ));
        }

        if kind == EngineKind::SdServer {
            if model.modality == crate::config::Modality::ImageUpscale {
                return Ok(Arc::new(
                    crate::inference::engines::sd_server::upscale::Upscaler::new(model)?,
                ));
            }
            let engine = crate::inference::engines::sd_server::SdServerEngine::new(model)?;
            let text_encoder_vram = model
                .text_encoder_path
                .as_ref()
                .and_then(|p| std::fs::metadata(p).ok())
                .map(|m| m.len())
                .unwrap_or(0);

            let vae_vram = model
                .vae_path
                .as_ref()
                .and_then(|p| std::fs::metadata(p).ok())
                .map(|m| m.len())
                .unwrap_or(0);

            let overhead = 1536 * 1024 * 1024;
            let total_est = model_vram + text_encoder_vram + vae_vram + overhead;
            let real_str =
                if let (Some(before), Some(after)) = (vram_before, Self::detect_used_gpu_vram()) {
                    let actual_used = after.saturating_sub(before);
                    format!("Real: {}", Self::format_bytes(actual_used))
                } else {
                    "Real: N/A".to_string()
                };

            let res_str = model
                .max_resolution
                .as_deref()
                .unwrap_or("1024×1024 (Native DiT)");
            let steps = model.default_steps.unwrap_or(30);
            let cfg = model.default_cfg_scale.unwrap_or(4.0);
            let sampler = model.default_sample_method.as_deref().unwrap_or("euler");

            tracing::info!(
                "[ModelRegistry] ✓ Successfully loaded engine: \"{}\" ({})",
                model.id,
                model.name
            );
            tracing::info!("[ModelRegistry]   • Capabilities: {}", capabilities_str);
            tracing::info!(
                "[ModelRegistry]   • Model:        {} | {}",
                param_info,
                Self::format_bytes(model_vram)
            );
            if text_encoder_vram > 0 {
                tracing::info!(
                    "[ModelRegistry]   • Text Encoder: {}",
                    Self::format_bytes(text_encoder_vram)
                );
            }
            if vae_vram > 0 {
                tracing::info!(
                    "[ModelRegistry]   • VAE:          {}",
                    Self::format_bytes(vae_vram)
                );
            }
            tracing::info!("[ModelRegistry]   • Resolution:   {}", res_str);
            tracing::info!(
                "[ModelRegistry]   • Sampling:     {} steps | {:.1} CFG | {}",
                steps,
                cfg,
                sampler
            );
            tracing::info!(
                "[ModelRegistry]   • Total VRAM:   Est: {} | {}",
                Self::format_bytes(total_est),
                real_str
            );

            return Ok(Arc::new(engine));
        }

        if kind == EngineKind::AudioCpp {
            if let Some(engine) = crate::inference::engines::audio::unsloth::try_start(model) {
                return Ok(Arc::new(engine));
            }
            let engine = crate::inference::engines::audio::AudioEngine::new(model)?;
            tracing::info!(
                "[ModelRegistry] ✓ Successfully loaded Audio engine (audio.cpp): \"{}\"",
                model.id
            );
            return Ok(Arc::new(engine));
        }

        if kind == EngineKind::NemoSpeech {
            let engine = crate::inference::engines::nemo_speech::NemoSpeechEngine::new(model)?;
            let real_str =
                if let (Some(before), Some(after)) = (vram_before, Self::detect_used_gpu_vram()) {
                    let actual_used = after.saturating_sub(before);
                    format!("Real: {}", Self::format_bytes(actual_used))
                } else {
                    "Real: N/A".to_string()
                };

            tracing::info!(
                "[ModelRegistry] ✓ Successfully loaded NeMo-Speech engine: \"{}\" ({})",
                model.id,
                model.name
            );
            tracing::info!("[ModelRegistry]   • Capabilities: {}", capabilities_str);
            tracing::info!(
                "[ModelRegistry]   • Model:        {} | {}",
                param_info,
                Self::format_bytes(model_vram)
            );
            tracing::info!(
                "[ModelRegistry]   • Total VRAM:   Est: {} | {}",
                Self::format_bytes(model_vram + 1024 * 1024 * 1024),
                real_str
            );
            return Ok(Arc::new(engine));
        }

        if kind == EngineKind::Crispasr {
            let engine = crate::inference::engines::crispasr::CrispAsrEngine::new(model)?;
            let real_str =
                if let (Some(before), Some(after)) = (vram_before, Self::detect_used_gpu_vram()) {
                    let actual_used = after.saturating_sub(before);
                    format!("Real: {}", Self::format_bytes(actual_used))
                } else {
                    "Real: N/A".to_string()
                };

            tracing::info!(
                "[ModelRegistry] ✓ Successfully loaded engine: \"{}\" ({})",
                model.id,
                model.name
            );
            tracing::info!("[ModelRegistry]   • Capabilities: {}", capabilities_str);
            tracing::info!(
                "[ModelRegistry]   • Model:        {} | {}",
                param_info,
                Self::format_bytes(model_vram)
            );
            tracing::info!(
                "[ModelRegistry]   • Total VRAM:   Est: {} | {}",
                Self::format_bytes(model_vram + 1024 * 1024 * 1024),
                real_str
            );
            return Ok(Arc::new(engine));
        }

        if kind == EngineKind::SherpaOnnx {
            return Ok(Arc::new(
                crate::inference::engines::sherpa_onnx::SherpaOnnxEngine::new(model)?,
            ));
        }

        if kind == EngineKind::WhisperCpp {
            return Ok(Arc::new(
                crate::inference::engines::whisper::WhisperCppEngine::new(model)?,
            ));
        }

        if kind == EngineKind::Encoder {
            return Err("encoder: synthetic output is unavailable for inference".into());
        }

        let budget_plan = crate::inference::budget::calculate_budget_for_load(
            model,
            Self::detect_total_gpu_vram(),
        );
        let n_ctx = budget_plan.n_ctx;
        let model_vram_on_gpu = budget_plan.model_vram_on_gpu_bytes;
        let projector_vram = budget_plan.projector_vram_bytes;
        let mtp_vram = budget_plan.mtp_vram_bytes;
        let gpu_layers = model.runtime.as_ref().map(|r| r.gpu_layers);
        let mtp_path = model.mtp_path.as_deref().map(std::path::Path::new);
        let mtp_heads = model.mtp_heads();
        let mut extra_args = model.runtime.as_ref().and_then(|r| r.extra_args.clone());
        if model.modality == crate::config::Modality::Embedding {
            let mut args = extra_args.unwrap_or_default();
            if !args.contains("--embedding") && !args.contains("-embd") {
                args = format!("--embedding {args}").trim().to_string();
            }
            extra_args = Some(args);
        }

        let engine: Arc<dyn InferenceEngine> = if kind == EngineKind::Needle {
            Arc::new(crate::inference::engines::needle::NeedleEngine::new(
                model.id.clone(),
                model_path,
            )?)
        } else {
            use crate::inference::engines::llama_server::{LlamaServerEngine, RuntimeFlavor};
            let flavor = if kind == EngineKind::LlamaServerPrism {
                RuntimeFlavor::Prism
            } else if model.is_decision() {
                RuntimeFlavor::Decision
            } else {
                match model.llama_backend {
                    Some(crate::config::LlamaBackend::Vulkan) => RuntimeFlavor::Vulkan,
                    None => RuntimeFlavor::Upstream,
                }
            };
            let mmproj_path = model.mmproj_path.as_deref().map(std::path::Path::new);
            Arc::new(LlamaServerEngine::new(
                model.id.clone(),
                model_path,
                mmproj_path,
                mtp_path,
                model.configured_context_length(),
                gpu_layers,
                mtp_heads,
                extra_args,
                flavor,
            )?)
        };

        let context_vram = budget_plan.context_vram_bytes;
        let total_est = budget_plan.total_estimated_vram_bytes();
        let real_str =
            if let (Some(before), Some(after)) = (vram_before, Self::detect_used_gpu_vram()) {
                let actual_used = after.saturating_sub(before);
                format!("Real: {}", Self::format_bytes(actual_used))
            } else {
                "Real: N/A".to_string()
            };

        let model_mem_str = if model_vram_on_gpu < model_vram {
            format!(
                "{} | {} (GPU: {})",
                param_info,
                Self::format_bytes(model_vram),
                Self::format_bytes(model_vram_on_gpu)
            )
        } else {
            format!("{} | {}", param_info, Self::format_bytes(model_vram))
        };

        tracing::info!(
            "[ModelRegistry] ✓ Successfully loaded engine: \"{}\" ({})",
            model.id,
            model.name
        );
        tracing::info!("[ModelRegistry]   • Capabilities: {}", capabilities_str);
        tracing::info!("[ModelRegistry]   • Model:        {}", model_mem_str);

        if projector_vram > 0 || model.is_vision() {
            let res_str = model
                .max_resolution
                .as_deref()
                .unwrap_or("4096×4096 (Dynamic 4K)");
            tracing::info!(
                "[ModelRegistry]   • Projector:    {} | {}",
                res_str,
                Self::format_bytes(projector_vram)
            );
        }

        if mtp_vram > 0 || model.has_mtp() {
            let heads_desc = mtp_heads
                .map(|h| format!("{} heads", h))
                .unwrap_or_else(|| "auto".to_string());
            tracing::info!(
                "[ModelRegistry]   • MTP Draft:    {} | {}",
                heads_desc,
                Self::format_bytes(mtp_vram)
            );
        }

        tracing::info!(
            "[ModelRegistry]   • Context:      {} | {}",
            Self::format_tokens(n_ctx),
            Self::format_bytes(context_vram)
        );
        tracing::info!(
            "[ModelRegistry]   • Total VRAM:   Est: {} | {}",
            Self::format_bytes(total_est),
            real_str
        );

        Ok(engine)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::types::{InferenceOutput, InferenceTaskRequest};
    use std::error::Error;

    struct Dummy(&'static str);
    impl InferenceEngine for Dummy {
        fn id(&self) -> &str {
            self.0
        }
        fn execute(
            &self,
            _: &InferenceTaskRequest,
            _: Option<&mut dyn FnMut(&str) -> bool>,
        ) -> Result<InferenceOutput, Box<dyn Error>> {
            Err("not used".into())
        }
    }

    fn registry_with(ids: &[&'static str]) -> ModelRegistry {
        let mut r = ModelRegistry::new(ConfigRegistry::default());
        for id in ids {
            r.engines.insert(id.to_string(), Arc::new(Dummy(id)));
            r.lru_keys.push(id.to_string());
            r.last_used.insert(id.to_string(), Instant::now());
        }
        r
    }

    #[test]
    fn idle_engines_are_unloaded_and_fresh_ones_kept() {
        let mut r = registry_with(&["old", "fresh"]);
        r.last_used
            .insert("old".into(), Instant::now() - Duration::from_secs(600));

        let gone = r.evict_idle(Duration::from_secs(300));
        assert_eq!(gone, vec!["old".to_string()]);
        assert_eq!(r.loaded_models(), vec!["fresh".to_string()]);
        assert_eq!(r.lru_keys, vec!["fresh".to_string()]);
        assert!(!r.last_used.contains_key("old"));
    }

    #[test]
    fn engine_in_use_is_never_evicted_and_its_clock_restarts() {
        let mut r = registry_with(&["busy"]);
        r.last_used
            .insert("busy".into(), Instant::now() - Duration::from_secs(600));
        let in_flight = r.engines.get("busy").cloned().unwrap();

        assert!(r.evict_idle(Duration::from_secs(300)).is_empty());
        assert!(r.last_used["busy"].elapsed() < Duration::from_secs(5));

        drop(in_flight);
        assert!(
            r.evict_idle(Duration::from_secs(300)).is_empty(),
            "clock restarted"
        );
        assert!(
            !r.evict_idle(Duration::ZERO).is_empty(),
            "idle once released"
        );
    }

    fn model_json(path: &str, engine: &str) -> ModelConfig {
        let entry: crate::schema::ModelEntry = serde_json::from_str(&format!(
            r#"{{"id":"m","name":"M","modality":"Embedding","local":{{"path":{path:?}}}{engine}}}"#
        ))
        .unwrap();
        ModelConfig::try_from(entry).unwrap()
    }

    #[test]
    fn missing_model_file_fails_fast_before_any_engine() {
        let m = model_json(
            "Z:/definitely/missing.safetensors",
            r#","engine":{"supported":["encoder"]}"#,
        );
        let err = ModelRegistry::create_engine(&m, &Default::default(), None)
            .err()
            .expect("must fail")
            .to_string();
        assert!(err.contains("file not found"), "{err}");
    }

    fn two_engine_model() -> ModelConfig {
        model_json(
            "x",
            r#","engine":{"supported":["crispasr","nemo-speech"],"preferred":"nemo-speech"}"#,
        )
    }

    #[test]
    fn synthetic_encoder_is_skipped_in_direct_and_fallback_plans() {
        for (plan, real_succeeds) in [
            (r#", "engine":["encoder"]"#, false),
            (r#", "engine":["llama-server","encoder"]"#, false),
            (r#", "engine":["encoder","llama-server"]"#, true),
        ] {
            let model = model_json("Cargo.toml", plan);
            let mut tried = Vec::new();
            let result = ModelRegistry::start_first_working(&model, |kind| {
                tried.push(kind);
                if real_succeeds {
                    Ok(Arc::new(Dummy("real")) as Arc<dyn InferenceEngine>)
                } else {
                    Err("real engine failed".into())
                }
            });
            assert!(!tried.contains(&EngineKind::Encoder), "{plan}");
            if real_succeeds {
                assert_eq!(result.unwrap().1, EngineKind::LlamaServer);
            } else {
                let error = result
                    .err()
                    .expect("synthetic output must be refused")
                    .to_string();
                assert!(
                    error.contains("encoder: synthetic output is unavailable"),
                    "{error}"
                );
                if !tried.is_empty() {
                    assert!(error.contains("real engine failed"), "{error}");
                } else {
                    assert!(
                        ModelRegistry::create_engine(&model, &Default::default(), None).is_err()
                    );
                }
            }
            assert_eq!(tried.len(), usize::from(plan.contains("llama-server")));
        }
    }
    #[test]
    fn falls_back_to_the_next_supported_engine_when_preferred_fails() {
        let mut tried = Vec::new();
        let (engine, kind) = ModelRegistry::start_first_working(&two_engine_model(), |k| {
            tried.push(k);
            if k == EngineKind::NemoSpeech {
                Err("binary missing".into())
            } else {
                Ok(Arc::new(Dummy("ok")) as Arc<dyn InferenceEngine>)
            }
        })
        .unwrap();
        assert_eq!(tried, vec![EngineKind::NemoSpeech, EngineKind::Crispasr]);
        assert_eq!(kind, EngineKind::Crispasr);
        assert_eq!(engine.id(), "ok");
    }

    #[test]
    fn preferred_engine_that_works_is_the_only_one_started() {
        let mut tried = Vec::new();
        let (_, kind) = ModelRegistry::start_first_working(&two_engine_model(), |k| {
            tried.push(k);
            Ok(Arc::new(Dummy("ok")) as Arc<dyn InferenceEngine>)
        })
        .unwrap();
        assert_eq!((kind, tried.len()), (EngineKind::NemoSpeech, 1));
    }

    #[test]
    fn when_every_engine_fails_the_error_names_each_one() {
        let err = ModelRegistry::start_first_working(&two_engine_model(), |k| {
            Err(format!("{k} broke").into())
        })
        .err()
        .expect("all failed")
        .to_string();
        assert_eq!(
            err,
            "nemo-speech: nemo-speech broke; crispasr: crispasr broke"
        );
    }
}
