pub mod audio;
pub mod chat;
pub mod decisions;
pub(crate) mod discovery;
pub mod embeddings;
pub mod gate;
pub(crate) mod icons;
pub mod images;
pub(crate) mod live;
mod local_execution;
pub(crate) mod management;
pub mod moderation;
pub mod nlu;
pub mod ocr;
pub(crate) mod provenance;
mod rerank;
mod specialists;
mod task;
pub mod videos;

pub use gate::ModelExecutionGate;

#[cfg(test)]
mod contract_tests;

use axum::extract::{DefaultBodyLimit, Path, Query, Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::middleware::{Next, from_fn_with_state};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use std::sync::Arc;

use crate::config::ModelRegistry;
use crate::inference::types::{InferenceOutput, InferenceTaskRequest, InferenceTaskResponse};
use crate::types::{
    ApiError, ErrorResponse, HealthResponse, LivezResponse, ModelInfo, ModelsResponse,
};

#[derive(Default)]
pub struct RequestConcurrencyState {
    pub active_foreground: std::sync::atomic::AtomicUsize,
    pub active_background: std::sync::atomic::AtomicUsize,
    pub yield_notify: tokio::sync::Notify,
    pub foreground_epoch: std::sync::atomic::AtomicU64,
}

impl RequestConcurrencyState {
    pub async fn wait_for_foreground(&self, epoch: u64) {
        let notified = self.yield_notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if self
            .foreground_epoch
            .load(std::sync::atomic::Ordering::SeqCst)
            != epoch
            || self
                .active_foreground
                .load(std::sync::atomic::Ordering::SeqCst)
                > 0
        {
            return;
        }
        notified.await;
    }
}

#[derive(Clone)]
pub struct AppState {
    pub inference: Arc<crate::inference::AppState>,
    config: Arc<std::sync::RwLock<ModelRegistry>>,
    pub concurrency: Arc<RequestConcurrencyState>,
    pub(crate) management: Option<Arc<management::CatalogStore>>,
    pub(crate) engine_installation: Arc<std::sync::Mutex<Option<management::EngineInstallation>>>,
    pub(crate) checked_engine_versions:
        Arc<std::sync::Mutex<std::collections::HashMap<String, String>>>,
    pub(crate) model_downloads: Arc<crate::model_management::Downloads>,
    pub(crate) management_operation: Arc<std::sync::Mutex<()>>,
    /// Set only for calls the desktop app makes to itself, which no network caller can reach.
    pub(crate) own_pages: bool,
}

impl AppState {
    pub fn new(inference: Arc<crate::inference::AppState>, config: ModelRegistry) -> Self {
        Self {
            inference,
            config: Arc::new(std::sync::RwLock::new(config.into_worker())),
            concurrency: Arc::new(RequestConcurrencyState::default()),
            management: None,
            engine_installation: Arc::new(std::sync::Mutex::new(None)),
            checked_engine_versions: Arc::default(),
            model_downloads: Arc::new(crate::model_management::Downloads::default()),
            management_operation: Arc::new(std::sync::Mutex::new(())),
            own_pages: false,
        }
    }

    pub fn config(&self) -> std::sync::RwLockReadGuard<'_, ModelRegistry> {
        self.config.read().unwrap_or_else(|p| p.into_inner())
    }

    pub fn reload_catalog(&self, new_config: ModelRegistry) {
        let new_config = new_config.into_worker();
        crate::engine_inventory::set_saved_engines_dir(new_config.server.engines_dir.as_deref());
        if let Ok(mut reg) = self.inference.registry.lock() {
            reg.reload_catalog(new_config.clone());
        }
        if let Ok(mut cfg) = self.config.write() {
            *cfg = new_config;
        }
        self.inference.notify_residency_changed();
    }
}

/// The model list and what manages this worker.
pub(crate) fn management_routes() -> Router<Arc<AppState>> {
    Router::new()
        .route("/models", get(models_handler))
        .route(
            "/management/catalog",
            get(management::read)
                .put(management::write)
                .layer(DefaultBodyLimit::max(1_100_000)),
        )
        .route("/management/roles", get(management::roles))
        .route(
            "/management/folders",
            get(management::folders).post(management::set_folders),
        )
        .route("/management/folders/scan", post(management::scan_folder))
        .route(
            "/management/storage",
            get(management::storage).delete(management::remove_storage),
        )
        .route("/management/resources", get(management::resources))
        .route(
            "/management/model-candidates",
            get(management::model_candidates),
        )
        .route(
            "/management/model-scan",
            post(management::scan_models).layer(DefaultBodyLimit::max(16_384)),
        )
        .route(
            "/management/model-download",
            get(management::model_download_status)
                .post(management::start_model_download)
                .delete(management::cancel_model_download)
                .layer(DefaultBodyLimit::max(1_100_000)),
        )
        .route(
            "/management/logs",
            get(crate::web::read_log).delete(management::clear_logs),
        )
        .route("/management/transfers", get(management::transfers))
        .route(
            "/management/transfers/{id}",
            axum::routing::delete(management::cancel_transfer),
        )
        .route("/management/engines", get(management::engines))
        .route(
            "/management/engines/{name}",
            axum::routing::delete(management::remove_engine),
        )
        .route(
            "/management/engines/{name}/installation",
            get(management::engine_installation)
                .post(management::start_engine_installation)
                .delete(management::cancel_engine_installation),
        )
        .route(
            "/management/engines/{name}/update",
            get(management::engine_update)
                .post(management::start_engine_update)
                .delete(management::cancel_engine_update),
        )
        .route(
            "/management/engines/{name}/release-check",
            axum::routing::post(management::check_engine_release),
        )
        .route(
            "/management/models/{id}",
            axum::routing::delete(management::remove_model),
        )
        .route("/management/models/{id}/load", post(management::load_model))
        .route(
            "/management/models/{id}/unload",
            post(management::unload_model),
        )
        .route("/management/model-icon/{model}", get(icons::model_icon))
}

/// What the worker's own pages may call, whether over HTTP or inside the desktop app.
pub(crate) fn interface_routes(state: AppState) -> Router {
    management_routes()
        .route("/health", get(health_handler))
        .with_state(Arc::new(state))
}

pub fn create_router(state: AppState) -> Router {
    let shared_state = Arc::new(state);

    let v1_routes = Router::new()
        .route("/chat/completions", post(chat::chat_completions_handler))
        .route(
            "/images/generations",
            post(images::image_generation_handler),
        )
        .route("/images/edits", post(images::image_edit_handler))
        .route(
            "/videos/generations",
            post(videos::video_generation_handler),
        )
        .route("/images/detections", post(images::detect_objects_handler))
        .route("/meshes/generations", post(mesh_generation_handler))
        .route(
            "/images/segmentations",
            post(images::image_segmentation_handler),
        )
        .route(
            "/images/classifications",
            post(images::image_classification_handler),
        )
        .route(
            "/images/portrait-mattings",
            post(images::portrait_matting_handler),
        )
        .route("/images/embeddings", post(images::image_embeddings_handler))
        .route("/images/recognize", post(images::recognize_objects_handler))
        .route("/images/upscales", post(images::image_upscale_handler))
        .route(
            "/images/restorations",
            post(images::image_restoration_handler),
        )
        .route(
            "/images/style-transfers",
            post(images::image_style_transfer_handler),
        )
        .route("/images/grounding", post(images::image_grounding_handler))
        .route(
            "/audio/transcriptions",
            post(audio::audio_transcriptions_handler),
        )
        .route(
            "/audio/translations",
            post(audio::audio_translations_handler),
        )
        .route("/audio/speech", post(audio::audio_speech_handler))
        .route("/live/sessions", get(live::upgrade))
        .route(
            "/audio/speech-to-speech",
            post(audio::speech_to_speech_handler),
        )
        .route("/inference", post(inference_handler))
        .merge(management_routes())
        .route("/capabilities", get(discovery::capabilities))
        .route("/models/{model}", get(retrieve_model_handler))
        .route("/embeddings", post(embeddings::embeddings_handler))
        .route("/rerank", post(rerank::handler))
        .route("/moderations", post(moderation::moderations_handler))
        .route("/nlu/intents", post(nlu::nlu_intents_handler))
        .route("/ocr", post(ocr::document_ocr_handler))
        .route("/decisions", post(decisions::decisions_handler))
        .layer(from_fn_with_state(shared_state.clone(), auth_middleware))
        .layer(axum::middleware::from_fn(
            crate::telemetry::request_lifecycle,
        ));

    Router::new()
        .nest("/v1", v1_routes)
        .route("/health", get(health_handler))
        .layer(axum::middleware::from_fn(local_execution::enforce))
        .layer(axum::middleware::from_fn(
            crate::telemetry::payload::middleware,
        ))
        .layer(DefaultBodyLimit::max(128 * 1024 * 1024))
        .with_state(shared_state)
}

pub(crate) fn constant_time_eq(provided: &str, expected: &str) -> bool {
    use sha2::{Digest, Sha256};
    let h1 = Sha256::digest(provided.as_bytes());
    let h2 = Sha256::digest(expected.as_bytes());
    let mut diff = 0u8;
    for (b1, b2) in h1.iter().zip(h2.iter()) {
        diff |= b1 ^ b2;
    }
    diff == 0 && provided.len() == expected.len()
}

async fn auth_middleware(State(state): State<Arc<AppState>>, req: Request, next: Next) -> Response {
    let configured_key = state.config().server.effective_api_key();
    let valid = configured_key.is_none_or(|expected| {
        let auth_header = req.headers().get(header::AUTHORIZATION);
        let key = match auth_header.and_then(|value| value.to_str().ok()) {
            Some(value) => Some(value.strip_prefix("Bearer ").unwrap_or(value)),
            None => req
                .headers()
                .get("x-api-key")
                .and_then(|value| value.to_str().ok()),
        };
        key.is_some_and(|key| constant_time_eq(key.trim(), expected.trim()))
    });

    if valid {
        next.run(req).await
    } else {
        (
            StatusCode::UNAUTHORIZED,
            Json(ErrorResponse {
                error: ApiError::new(
                    "Incorrect API key provided or authorization header is missing.",
                )
                .with_type("authentication_error")
                .with_code("invalid_api_key"),
            }),
        )
            .into_response()
    }
}

#[derive(Deserialize, Default)]
struct HealthProbeQuery {
    probe: Option<String>,
    #[serde(rename = "type")]
    probe_type: Option<String>,
    check: Option<String>,
}

#[axum::debug_handler]
async fn health_handler(
    State(state): State<Arc<AppState>>,
    Query(query): Query<HealthProbeQuery>,
) -> Response {
    let mode = query
        .probe
        .as_deref()
        .or(query.probe_type.as_deref())
        .or(query.check.as_deref())
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    if matches!(mode.as_str(), "live" | "livez" | "liveness") {
        return Json(LivezResponse::new()).into_response();
    }

    use std::sync::{TryLockError, atomic::Ordering};
    let active_requests = state.concurrency.active_foreground.load(Ordering::Relaxed)
        + state.concurrency.active_background.load(Ordering::Relaxed);
    let (configured, loaded, loading) = match state.inference.registry.try_lock() {
        Ok(registry) => (
            registry.config.models.len(),
            registry.loaded_models(),
            registry.loading_models(),
        ),
        Err(TryLockError::WouldBlock) => (state.config().models.len(), Vec::new(), Vec::new()),
        Err(TryLockError::Poisoned(_)) => {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(ErrorResponse {
                    error: ApiError::new(
                        "Model execution runtime is currently unready or poisoned.",
                    )
                    .with_type("server_error")
                    .with_code("runtime_unhealthy"),
                }),
            )
                .into_response();
        }
    };
    let mut response = HealthResponse::new()
        .with_concurrency(active_requests > 0, active_requests)
        .with_loaded_models(loaded);
    response.models_configured = configured;
    response.models_loading = loading;
    Json(response).into_response()
}

/// Why this node cannot load a local model right now, or `None` when it can be served.
/// It only reads file metadata, so listings, heartbeats and requests can all call it.
/// A resident model is already loaded and stays available.
pub(crate) fn unavailable_reason(
    model: &crate::config::ModelConfig,
    resident: bool,
) -> Option<String> {
    use crate::config::{EngineKind, Modality};
    if !model.is_local() || resident {
        return None;
    }
    if let Some(part) = missing_component(model) {
        return Some(format!("Missing or empty {part}"));
    }
    if let Some(issue) = crate::inference::integrity::known_failure(model) {
        return Some(issue.into());
    }
    let plan = model.engine_plan();
    if plan == [EngineKind::Encoder] {
        return Some("Synthetic encoder disabled. Configure a real inference engine.".into());
    }
    if model.modality == Modality::ImageUpscale
        && plan.contains(&EngineKind::SdServer)
        && let Err(error) = crate::inference::engines::sd_server::upscale::Upscaler::binary()
    {
        return Some(error.to_string());
    }
    None
}

pub(crate) fn model_unavailable(model: &str, reason: &str) -> Response {
    (
        StatusCode::SERVICE_UNAVAILABLE,
        Json(ErrorResponse {
            error: ApiError::new(format!("Model '{model}' is unavailable: {reason}"))
                .with_type("server_error")
                .with_param("model")
                .with_code("model_unavailable"),
        }),
    )
        .into_response()
}

fn missing_component(m: &crate::config::ModelConfig) -> Option<&'static str> {
    let Ok(meta) = std::fs::metadata(&m.model_path) else {
        return Some("weights");
    };
    if meta.is_dir() {
        if !std::fs::read_dir(&m.model_path)
            .is_ok_and(|mut entries| matches!(entries.next(), Some(Ok(_))))
        {
            return Some("model directory");
        }
    } else if !meta.is_file() || meta.len() == 0 {
        return Some("weights");
    }
    let missing = |path: &str| !std::fs::metadata(path).is_ok_and(|f| f.is_file() && f.len() > 0);
    // llama.cpp is given the first shard and maps the rest from the same folder.
    let weights = std::path::Path::new(&m.model_path);
    if let Some((stem, 1, total)) = weights
        .file_name()
        .and_then(|name| name.to_str())
        .and_then(crate::inference::budget::split_gguf_name)
        && (2..=total).any(|index| {
            let shard = weights.with_file_name(format!("{stem}-{index:05}-of-{total:05}.gguf"));
            missing(&shard.to_string_lossy())
        })
    {
        return Some("weight shard");
    }
    for (name, path) in [
        ("vision projector", &m.mmproj_path),
        ("MTP", &m.mtp_path),
        ("VAE", &m.vae_path),
        ("text encoder", &m.text_encoder_path),
        ("tokenizer", &m.tokenizer_path),
        ("vision encoder", &m.llm_vision_path),
        ("embedding connectors", &m.embeddings_connectors_path),
        ("audio VAE", &m.audio_vae_path),
    ] {
        if path.as_deref().is_some_and(missing) {
            return Some(name);
        }
    }
    m.lora.iter().any(|l| missing(&l.path)).then_some("LoRA")
}

pub(crate) fn model_config_to_info(
    m: &crate::config::ModelConfig,
    loaded_models: &[String],
    loading_models: &[String],
    load_duration_ms: Option<u64>,
    selected_engine: Option<crate::config::EngineKind>,
) -> ModelInfo {
    let heads = m.mtp_heads();
    let is_resident = loaded_models.iter().any(|id| id == &m.id);
    let is_loading = loading_models.iter().any(|id| id == &m.id);
    let status = if !m.is_local() {
        "remote"
    } else if is_resident {
        "loaded"
    } else if is_loading {
        "loading"
    } else {
        "available"
    };

    let (max_w, max_h) = m.max_dimensions();
    let mut max_edge = if max_w > 0 || max_h > 0 {
        max_w.max(max_h)
    } else {
        4096
    };

    let engine = selected_engine.or_else(|| {
        m.engine
            .as_ref()
            .and_then(|e| e.preferred)
            .or_else(|| m.engine.as_ref().and_then(|e| e.supported.first().cloned()))
    });

    let mut info = ModelInfo::new(&m.id);
    info.tasks = m.tasks.clone();
    if let Some(profile) = m.reasoning_profile(engine) {
        profile.advertise(
            &mut info,
            m.sampling
                .as_ref()
                .and_then(|s| s.reasoning_effort.as_deref()),
        );
    } else {
        info.thinking_control = Some(m.thinking_control().into());
    }
    info.blocker = unavailable_reason(m, is_resident);
    info.installed = m.is_local().then_some(info.blocker.is_none());
    info.live_speech_to_speech = live::supports_model(m).then_some(true);
    if m.id == "birefnet-matting"
        && engine == Some(crate::config::EngineKind::Onnx)
        && m.tasks.iter().any(|task| task == "image-to-matting")
        && m.capabilities
            .as_ref()
            .is_some_and(|caps| caps.iter().any(|cap| cap == "Portrait Matting"))
    {
        max_edge = crate::inference::engines::onnx::MATTING_MAX_EDGE;
        info.portrait_matting = Some(crate::types::PortraitMattingInfo {
            status: "verified".into(),
            input_width: crate::inference::engines::onnx::MATTING_SIDE,
            input_height: crate::inference::engines::onnx::MATTING_SIDE,
            max_source_edge: crate::inference::engines::onnx::MATTING_MAX_EDGE,
            max_source_pixels: crate::inference::engines::onnx::MATTING_MAX_PIXELS,
            device: "cuda".into(),
            platforms: vec!["windows-x86_64".into()],
            min_available_ram_bytes: 12 * 1024 * 1024 * 1024,
            min_free_vram_bytes: 12 * 1024 * 1024 * 1024,
            output: "grayscale-alpha-png".into(),
        });
    }
    info.audio_operations = m.resolved_audio_operations(engine);
    if m.tasks.iter().any(|task| task == "text-image-to-image")
        && engine == Some(crate::config::EngineKind::SdServer)
    {
        info.max_image_references = Some(m.image_reference_limit(engine, false));
        info.max_masked_image_references = Some(m.image_reference_limit(engine, true));
    }
    info.with_mtp_heads(heads)
        .with_capabilities(m.resolved_capabilities_with_engine(engine))
        .with_locality(m.locality())
        .with_modalities_in(m.modalities_in())
        .with_modalities_out(m.modalities_out())
        .with_tool_calls(m.supports_tool_calls_with_engine(engine))
        .with_max_image_edge_px(max_edge)
        .with_context_tokens(m.effective_context_limit() as usize)
        .with_max_output_tokens(m.sampling.as_ref().and_then(|s| s.max_tokens))
        .with_engine(engine.map(|e| e.to_string()))
        .with_quantization(m.quantization())
        .with_vram_mb_estimate(m.vram_mb_estimate())
        .with_load_ms_estimate(load_duration_ms)
        .with_resident(m.is_local() && is_resident)
        .with_status(status)
        .with_roles(m.roles.clone())
        .with_aliases(m.aliases.clone())
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct ModelFilters {
    censorship: Option<String>,
    modality: Option<String>,
    min_params: Option<u64>,
    max_params: Option<u64>,
    quantization: Option<String>,
}

impl ModelFilters {
    fn matches(&self, model: &crate::config::ModelConfig) -> bool {
        let caps = model.capabilities.as_deref().unwrap_or(&[]);
        let uncensored = caps
            .iter()
            .any(|cap| cap.eq_ignore_ascii_case("uncensored"));
        if let Some(value) = &self.censorship {
            if (value == "uncensored") != uncensored {
                return false;
            }
        }
        if let Some(value) = &self.modality {
            let normalize = |text: &str| text.to_ascii_lowercase().replace([' ', '_'], "-");
            if !model
                .tasks
                .iter()
                .any(|task| normalize(task) == normalize(value))
            {
                return false;
            }
        }
        if self.min_params.is_some() || self.max_params.is_some() {
            let Some(params) = model.total_params else {
                return false;
            };
            if self.min_params.is_some_and(|min| params < min)
                || self.max_params.is_some_and(|max| params > max)
            {
                return false;
            }
        }
        if let Some(value) = &self.quantization {
            if !model
                .quantization()
                .is_some_and(|q| q.eq_ignore_ascii_case(value))
            {
                return false;
            }
        }
        true
    }
}

#[axum::debug_handler]
async fn models_handler(
    State(state): State<Arc<AppState>>,
    Query(filters): Query<ModelFilters>,
) -> Response {
    if filters.modality.as_deref().is_some_and(|task| {
        !crate::schema::valid_task(&task.to_ascii_lowercase().replace([' ', '_'], "-"))
    }) {
        return (StatusCode::BAD_REQUEST, Json(ErrorResponse {
            error: ApiError::new("modality must be an explicit input-to-output task, for example text-image-to-text".to_owned()).with_type("invalid_request_error"),
        })).into_response();
    }
    if filters
        .censorship
        .as_deref()
        .is_some_and(|v| v != "censored" && v != "uncensored")
        || filters
            .min_params
            .zip(filters.max_params)
            .is_some_and(|(min, max)| min > max)
    {
        return (StatusCode::BAD_REQUEST, Json(ErrorResponse {
            error: ApiError::new("Invalid model filters: use censorship=censored or uncensored and min_params <= max_params".to_string()).with_type("invalid_request_error"),
        })).into_response();
    }
    let gpu_memory = tokio::task::spawn_blocking(|| {
        let total = crate::inference::budget::detect_total_gpu_vram();
        (
            total,
            total.and_then(|_| crate::inference::budget::detect_used_gpu_vram()),
        )
    });
    let (vram_total_bytes, vram_used_bytes, vram_free_bytes) = match gpu_memory
        .await
        .unwrap_or_default()
    {
        (Some(total), Some(used)) => (Some(total), Some(used), Some(total.saturating_sub(used))),
        (Some(total), None) => (Some(total), None, None),
        _ => (None, None, None),
    };

    let (loaded_models, loading_models) = state
        .inference
        .registry
        .lock()
        .map(|r| (r.loaded_models(), r.loading_models()))
        .unwrap_or_default();

    let mut mtp_models = Vec::new();
    let data = state
        .config()
        .models
        .iter()
        .filter(|m| {
            filters.matches(m) && unavailable_reason(m, loaded_models.contains(&m.id)).is_none()
        })
        .map(|m| {
            if m.has_mtp() {
                mtp_models.push(m.id.clone());
            }
            let load_ms = state
                .inference
                .registry
                .lock()
                .ok()
                .and_then(|r| r.get_load_duration_ms(&m.id));
            let selected_engine = state
                .inference
                .registry
                .lock()
                .ok()
                .and_then(|r| r.selected_engine_kind(&m.id));
            model_config_to_info(m, &loaded_models, &loading_models, load_ms, selected_engine)
        })
        .collect();

    let mut headers = HeaderMap::new();
    if !mtp_models.is_empty() {
        headers.insert(
            "x-mtp-available",
            axum::http::HeaderValue::from_static("true"),
        );
        if let Ok(val) = axum::http::HeaderValue::from_str(&mtp_models.join(", ")) {
            headers.insert("x-mtp-models", val);
        }
    }

    (
        headers,
        Json(ModelsResponse {
            object: "list".to_string(),
            data,
            vram_total_bytes,
            vram_free_bytes,
            vram_used_bytes,
        }),
    )
        .into_response()
}

#[axum::debug_handler]
async fn retrieve_model_handler(
    State(state): State<Arc<AppState>>,
    Path(model_id): Path<String>,
) -> Response {
    if let Some(m) = state.config().find(&model_id) {
        let (loaded_models, loading_models) = state
            .inference
            .registry
            .lock()
            .map(|r| (r.loaded_models(), r.loading_models()))
            .unwrap_or_default();
        let load_ms = state
            .inference
            .registry
            .lock()
            .ok()
            .and_then(|r| r.get_load_duration_ms(&m.id));
        let selected_engine = state
            .inference
            .registry
            .lock()
            .ok()
            .and_then(|r| r.selected_engine_kind(&m.id));
        let model_info =
            model_config_to_info(m, &loaded_models, &loading_models, load_ms, selected_engine);
        if let Some(reason) = &model_info.blocker {
            return model_unavailable(&m.id, reason);
        }
        Json(model_info).into_response()
    } else {
        (
            StatusCode::NOT_FOUND,
            Json(ErrorResponse {
                error: ApiError::new(format!(
                    "The model '{}' does not exist or you do not have access to it.",
                    model_id
                ))
                .with_type("invalid_request_error")
                .with_param("model")
                .with_code("model_not_found"),
            }),
        )
            .into_response()
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct InferenceQuery {
    #[serde(rename = "type")]
    multipart_task: Option<specialists::MultipartTask>,
}

#[axum::debug_handler]
async fn mesh_generation_handler(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(request): Json<MeshRequest>,
) -> Response {
    use base64::Engine as _;
    let (model, task) = match request {
        MeshRequest::Parameters(request) => (
            request.model,
            InferenceTaskRequest::MeshGeneration {
                parameters: request.parameters,
            },
        ),
        MeshRequest::Image(request) => {
            let invalid = || {
                local_execution::error(
                    StatusCode::BAD_REQUEST,
                    "invalid_image",
                    "Provide a PNG, JPEG, or WebP image as a base64 data URL within the image size limit.",
                )
            };
            let Some((header, data)) = request.image.split_once(',') else {
                return invalid();
            };
            let max_encoded = crate::config::defaults()
                .trellis
                .max_input_image_bytes
                .div_ceil(3)
                * 4;
            if !matches!(
                header,
                "data:image/png;base64" | "data:image/jpeg;base64" | "data:image/webp;base64"
            ) || data.len() > max_encoded
            {
                return invalid();
            }
            let Ok(image_bytes) = base64::engine::general_purpose::STANDARD.decode(data) else {
                return invalid();
            };
            if crate::inference::engines::trellis::validate_image(&image_bytes).is_err() {
                return invalid();
            }
            (
                request.model,
                InferenceTaskRequest::ImageMeshGeneration { image_bytes },
            )
        }
    };
    let gate = match ModelExecutionGate::enter(&state, &headers, &model) {
        Ok(gate) => gate,
        Err(response) => return response,
    };
    match gate.run_task(&state, task).await {
        Ok(InferenceOutput {
            response: InferenceTaskResponse::Mesh(mesh),
            ..
        }) => gate.attach_headers(
            &state,
            ([(axum::http::header::CONTENT_TYPE, "model/obj")], mesh.obj).into_response(),
        ),
        Ok(InferenceOutput {
            response: InferenceTaskResponse::MeshGlb { glb },
            ..
        }) => gate.attach_headers(
            &state,
            ([(header::CONTENT_TYPE, "model/gltf-binary")], glb).into_response(),
        ),
        Ok(_) => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
        Err(response) => response,
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum MeshRequest {
    Image(ImageMeshRequest),
    Parameters(crate::types::MeshGenerationRequest),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ImageMeshRequest {
    model: String,
    image: String,
}

#[axum::debug_handler]
async fn inference_handler(
    State(state): State<Arc<AppState>>,
    Query(q): Query<InferenceQuery>,
    request: Request,
) -> Response {
    match q.multipart_task {
        Some(task) => specialists::multipart(task, state, request).await,
        None => specialists::json(state, request).await,
    }
}
