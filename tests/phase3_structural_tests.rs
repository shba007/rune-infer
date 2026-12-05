use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use rune_infer::api::AppState;
use rune_infer::config::{
    EngineConfig, EngineKind, Modality, ModelConfig, ModelRegistry, SamplingConfig, ServerConfig,
};
use rune_infer::inference::AppState as InferenceAppState;
use rune_infer::proxy::ProxyService;
use rune_infer::schema::ModelEntry;

#[tokio::test]
async fn test_runtime_catalog_hot_reloading() {
    let mut initial_config = ModelRegistry {
        server: ServerConfig {
            host: "127.0.0.1".to_string(),
            port: 8080,
            api_key: None,
            max_loaded_models: 1,
            idle_unload_seconds: 300,
            vram_budget_ratio: 0.95,
            ..Default::default()
        },
        ..Default::default()
    };

    let sample_entry = ModelEntry {
        id: "initial-model".to_string(),
        name: "Initial Model".to_string(),
        description: "Initial".to_string(),
        release_date: None,
        modality: Modality::Text,
        capabilities: vec!["Chat".to_string()],
        tasks: Vec::new(),
        audio_operations: Default::default(),
        tool_call_support: None,
        structured_output_support: None,
        image_reference_checks: Vec::new(),
        roles: Vec::new(),
        aliases: Vec::new(),
        engine: Some(EngineConfig {
            supported: vec![EngineKind::LlamaServer],
            preferred: Some(EngineKind::LlamaServer),
        }),
        max_context_length: Some(4096),
        sampling: SamplingConfig::default(),
        local: Some(rune_infer::schema::LocalBlock {
            path: "initial.gguf".to_string(),
            params: None,
            bits_per_weight: None,
            context_length: -1,
            gpu_layers: 99,
            args: "".to_string(),
        }),
        remote: None,
        extra: serde_json::Map::new(),
        benchmarks: None,
    };
    initial_config
        .models
        .push(ModelConfig::try_from(sample_entry).expect("valid model"));

    let inference = Arc::new(InferenceAppState::new(&initial_config));
    let proxy = Arc::new(ProxyService::new(&initial_config));
    let state = AppState::new(inference, proxy, initial_config);

    assert_eq!(state.config().models.len(), 1);
    assert!(state.config().find("initial-model").is_some());
    assert!(state.config().find("hot-reloaded-model").is_none());

    let mut updated_config = state.config().clone();
    let new_entry = ModelEntry {
        id: "hot-reloaded-model".to_string(),
        name: "Hot Reloaded Model".to_string(),
        description: "Added dynamically at runtime".to_string(),
        release_date: None,
        modality: Modality::Text,
        capabilities: vec!["Chat".to_string()],
        tasks: Vec::new(),
        audio_operations: Default::default(),
        tool_call_support: None,
        structured_output_support: None,
        image_reference_checks: Vec::new(),
        roles: Vec::new(),
        aliases: Vec::new(),
        engine: Some(EngineConfig {
            supported: vec![EngineKind::LlamaServer],
            preferred: Some(EngineKind::LlamaServer),
        }),
        max_context_length: Some(8192),
        sampling: SamplingConfig::default(),
        local: Some(rune_infer::schema::LocalBlock {
            path: "reloaded.gguf".to_string(),
            params: None,
            bits_per_weight: None,
            context_length: -1,
            gpu_layers: 99,
            args: "".to_string(),
        }),
        remote: None,
        extra: serde_json::Map::new(),
        benchmarks: None,
    };
    updated_config
        .models
        .push(ModelConfig::try_from(new_entry).expect("valid model"));

    state.reload_catalog(updated_config);

    assert_eq!(state.config().models.len(), 2);
    assert!(state.config().find("initial-model").is_some());
    let reloaded = state.config().find("hot-reloaded-model").cloned();
    assert!(reloaded.is_some());
    assert_eq!(reloaded.unwrap().name, "Hot Reloaded Model");
}

#[test]
fn test_cancellation_propagation_guard() {
    let cancelled = Arc::new(AtomicBool::new(false));

    struct TestCancelGuard(Arc<AtomicBool>);
    impl Drop for TestCancelGuard {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    assert!(!cancelled.load(Ordering::SeqCst));

    {
        let _guard = TestCancelGuard(cancelled.clone());
        assert!(
            !cancelled.load(Ordering::SeqCst),
            "Flag should be false while guard is alive"
        );
    }

    assert!(
        cancelled.load(Ordering::SeqCst),
        "Flag must be true after guard is dropped"
    );

    let cancelled_for_closure = cancelled.clone();
    let on_token = move |_: &str| -> bool { !cancelled_for_closure.load(Ordering::Relaxed) };

    assert!(
        !on_token("token_output"),
        "Callback should return false when cancelled flag is set"
    );
}
