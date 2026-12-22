use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, Method, StatusCode, header};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use reqwest::Url;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tracing::field::{Field, Visit};
use tracing::{Event, Level, Subscriber};
use tracing_subscriber::Layer;
use tracing_subscriber::layer::Context;

use super::{
    Master, api_error, available_models, has_key, locality_label, locality_rank, remove_expired,
    unauthorized,
};
use crate::config::ModelConfig;
use crate::model_management::Candidate;
use crate::schema::BenchmarkMetrics;
use crate::types::ModelInfo;

const DASHBOARD_HTML: &str = include_str!(concat!(env!("RUNE_DASHBOARD_DIST"), "/index.html"));
const MAX_LOGS: usize = 2000;
fn management_timeout(method: &Method, path: &str) -> Duration {
    let limits = crate::config::defaults();
    if method == Method::POST
        && path.starts_with("/v1/management/models/")
        && (path.ends_with("/load") || path.ends_with("/unload"))
    {
        Duration::from_secs(limits.dashboard_lifecycle_timeout_seconds.get())
    } else {
        Duration::from_secs(limits.dashboard_fetch_timeout_seconds.get())
    }
}
const MODELS_CANDIDATES_PATH: &str = "/v1/management/model-candidates";
const MODEL_DOWNLOAD_PATH: &str = "/v1/management/model-download";
const ENGINES_PATH: &str = "/v1/management/engines";

#[derive(Clone, Debug, Serialize)]
pub(crate) struct MasterLogEntry {
    pub(crate) ts: String,
    pub(crate) level: String,
    pub(crate) target: String,
    pub(crate) message: String,
}

#[derive(Clone, Default)]
pub(crate) struct LogHistory(Arc<Mutex<VecDeque<MasterLogEntry>>>);

type LogSink = Weak<Mutex<VecDeque<MasterLogEntry>>>;

static LOG_SINKS: OnceLock<Mutex<Vec<LogSink>>> = OnceLock::new();

impl LogHistory {
    pub(crate) fn register_global(&self) {
        let sinks = LOG_SINKS.get_or_init(|| Mutex::new(Vec::new()));
        let mut list = sinks.lock().unwrap_or_else(|e| e.into_inner());
        list.retain(|weak| weak.strong_count() > 0);
        list.push(Arc::downgrade(&self.0));
    }

    pub(crate) fn push(&self, level: &str, target: &str, message: impl Into<String>) {
        let entry = MasterLogEntry {
            ts: chrono::Local::now().format("%H:%M:%S").to_string(),
            level: level.to_string(),
            target: target.to_string(),
            message: message.into(),
        };
        Self::push_entry(&self.0, entry);
    }

    fn push_entry(inner: &Mutex<VecDeque<MasterLogEntry>>, entry: MasterLogEntry) {
        let mut guard = inner.lock().unwrap_or_else(|e| e.into_inner());
        if guard.len() >= MAX_LOGS {
            guard.pop_front();
        }
        guard.push_back(entry);
    }

    pub(crate) fn snapshot(&self) -> Vec<MasterLogEntry> {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .cloned()
            .collect()
    }

    pub(crate) fn clear(&self) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
}

#[derive(Default)]
struct LogVisitor {
    message: String,
    model: Option<String>,
    error: Option<String>,
}

impl Visit for LogVisitor {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        let formatted = format!("{value:?}");
        self.record(field.name(), formatted.trim_matches('"'));
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        self.record(field.name(), value);
    }
}

impl LogVisitor {
    fn record(&mut self, name: &str, value: &str) {
        match name {
            "message" => self.message = value.to_string(),
            "model" => self.model = Some(value.to_string()),
            "error" if !value.is_empty() => self.error = Some(value.to_string()),
            _ => {}
        }
    }
}

pub struct DashboardLogLayer;

impl<S: Subscriber> Layer<S> for DashboardLogLayer {
    fn on_event(&self, event: &Event<'_>, _ctx: Context<'_, S>) {
        let Some(sinks) = LOG_SINKS.get() else {
            return;
        };
        let meta = event.metadata();
        let mut visitor = LogVisitor::default();
        event.record(&mut visitor);
        let mut message = visitor.message;
        if let Some(err) = visitor.error {
            message.push_str(&format!(" — {err}"));
        }
        if let Some(model) = visitor.model
            && meta.target() == crate::telemetry::AUDIT_TARGET
            && !model.is_empty()
        {
            message = format!("[{model}] {message}");
        }
        let level_str = match *meta.level() {
            Level::ERROR => "ERROR",
            Level::WARN => "WARN",
            Level::INFO => "INFO",
            Level::DEBUG => "DEBUG",
            Level::TRACE => "TRACE",
        };
        let entry = MasterLogEntry {
            ts: chrono::Local::now().format("%H:%M:%S").to_string(),
            level: level_str.to_string(),
            target: meta.target().to_string(),
            message,
        };
        let mut list = sinks.lock().unwrap_or_else(|e| e.into_inner());
        list.retain(|weak| {
            if let Some(arc) = weak.upgrade() {
                LogHistory::push_entry(&arc, entry.clone());
                true
            } else {
                false
            }
        });
    }
}

pub(super) fn router(state: Arc<Master>) -> Router<Arc<Master>> {
    Router::new()
        .route("/", get(index))
        .route("/dashboard/activity.css", get(activity_styles))
        .route("/dashboard/activity.js", get(activity_script))
        .route("/dashboard", get(index))
        .route("/dashboard/", get(index))
        .merge(management())
        .with_state(state)
}

pub(super) fn management() -> Router<Arc<Master>> {
    Router::new()
        .route("/v1/dashboard/state", get(dashboard_state))
        .route("/v1/dashboard/logs", get(dashboard_logs))
        .route("/v1/dashboard/logs/clear", post(clear_logs))
        .route("/v1/dashboard/worker/engines", get(worker_engines))
        .route("/v1/dashboard/worker/storage", get(worker_storage))
        .route("/v1/dashboard/worker/transfers", get(worker_transfers))
        .route(
            "/v1/dashboard/worker/transfers/{id}",
            delete(cancel_transfer),
        )
        .route(
            "/v1/dashboard/worker/transfer",
            get(worker_transfer_status).delete(worker_transfer_cancel),
        )
        .route(
            "/v1/dashboard/worker/models/install",
            post(worker_install_model),
        )
        .route(
            "/v1/dashboard/worker/models/{id}/load",
            post(worker_load_model),
        )
        .route(
            "/v1/dashboard/worker/models/{id}/unload",
            post(worker_unload_model),
        )
        .route(
            "/v1/dashboard/worker/models/{id}",
            delete(worker_remove_model),
        )
        .route(
            "/v1/dashboard/worker/engines/{name}/{action}",
            post(worker_engine_action),
        )
        .route(
            "/v1/dashboard/worker/engines/{name}",
            delete(worker_remove_engine),
        )
}

async fn activity_styles() -> impl IntoResponse {
    (
        [(header::CONTENT_TYPE, "text/css; charset=utf-8")],
        include_str!(concat!(env!("RUNE_DASHBOARD_DIST"), "/activity.css")),
    )
}

async fn activity_script() -> impl IntoResponse {
    (
        [(header::CONTENT_TYPE, "text/javascript; charset=utf-8")],
        include_str!(concat!(env!("RUNE_DASHBOARD_DIST"), "/activity.js")),
    )
}

async fn index() -> impl IntoResponse {
    ([(header::CACHE_CONTROL, "no-store")], Html(DASHBOARD_HTML))
}

#[derive(Deserialize, Default)]
struct WorkerQuery {
    worker: Option<String>,
    #[serde(default)]
    refresh: bool,
}

#[derive(Deserialize)]
struct TransferQuery {
    worker: Option<String>,
    path: String,
}

#[derive(Deserialize)]
struct InstallModelBody {
    id: String,
    revision: String,
    manifest: String,
}

#[derive(Deserialize)]
struct WorkerCatalogResponse {
    #[serde(default)]
    blockers: BTreeMap<String, String>,
    #[serde(default)]
    unsupported: Vec<(String, String)>,
    catalog: String,
}

fn infer_parameter_count(id: &str, name: &str, explicit_params: Option<u64>) -> Option<u64> {
    if let Some(p) = explicit_params.filter(|&p| p > 0) {
        return Some(p);
    }
    let lower = format!("{} {}", id.to_lowercase(), name.to_lowercase());
    if lower.contains("gemini-4") {
        return Some(200_000_000_000);
    }
    if lower.contains("gemini-3.8") || lower.contains("flash") {
        return Some(35_000_000_000);
    }
    if lower.contains("nemotron-3.5-super-vl") {
        return Some(120_000_000_000);
    }
    if lower.contains("minicpm-o-4") || lower.contains("minicpm-o-4_5") {
        return Some(4_500_000_000);
    }
    if lower.contains("space-bunny") || lower.contains("dots-3") || lower.contains("apodex") {
        return Some(8_000_000_000);
    }
    for token in lower.split(|c: char| !c.is_alphanumeric() && c != '.') {
        if let Some(num_str) = token.strip_suffix('b')
            && let Ok(val) = num_str.parse::<f64>()
        {
            return Some((val * 1_000_000_000.0) as u64);
        }
        if let Some(num_str) = token.strip_suffix('m')
            && let Ok(val) = num_str.parse::<f64>()
        {
            return Some((val * 1_000_000.0) as u64);
        }
    }
    if lower.contains("yolo")
        || lower.contains("depth")
        || lower.contains("sam2")
        || lower.contains("dino")
        || lower.contains("matting")
        || lower.contains("bert")
    {
        return Some(250_000_000);
    }
    None
}

fn size_tier(
    id: &str,
    name: &str,
    explicit_params: Option<u64>,
) -> (&'static str, &'static str, u8, Option<u64>) {
    let p = infer_parameter_count(id, name, explicit_params);
    match p {
        Some(v) if v <= 4_000_000_000 => ("TINY", "Tiny (≤4B)", 1, p),
        Some(v) if v <= 40_000_000_000 => ("SMALL", "Small (4B–40B)", 2, p),
        Some(v) if v <= 150_000_000_000 => ("MEDIUM", "Medium (40B–150B)", 3, p),
        Some(_) => ("LARGE", "Large (>150B)", 4, p),
        None => ("-", "Unknown", 0, None),
    }
}

fn classify_real_life_tasks(
    id: &str,
    tasks: &[String],
    capabilities: &[String],
) -> Vec<(&'static str, &'static str, usize)> {
    let lower = format!("{} {} {}", id, tasks.join(" "), capabilities.join(" ")).to_lowercase();
    let mut list = Vec::new();
    if tasks
        .iter()
        .any(|t| t == "text-image-to-image" || t == "image-to-image")
        || lower.contains("image-edit")
    {
        list.push(("Image Edit", "Image Editing", 1));
    }
    if tasks.iter().any(|t| t == "text-video-to-text")
        || lower.contains("video tracking")
        || lower.contains("video")
    {
        list.push(("Video", "Video & Motion", 2));
    }
    if lower.contains("3d")
        || lower.contains("scad")
        || tasks.iter().any(|t| t == "image-to-depth")
        || capabilities
            .iter()
            .any(|c| c.eq_ignore_ascii_case("depth estimation"))
    {
        list.push(("3D & Depth", "3D Modeling & Depth", 3));
    }
    if lower.contains("code") || lower.contains("coding") || lower.contains("coder") {
        list.push(("Code", "Code & CAD", 4));
    }
    if lower.contains("agent")
        || lower.contains("terminal")
        || lower.contains("computer use")
        || lower.contains("needle")
        || (capabilities
            .iter()
            .any(|c| c.to_lowercase().contains("tool"))
            && lower.contains("reasoning"))
    {
        list.push(("Agent/Tools", "Computer Use & Tools", 5));
    }
    if tasks.iter().any(|t| t.contains("audio"))
        || capabilities.iter().any(|c| {
            let cl = c.to_lowercase();
            cl.contains("audio")
                || cl.contains("voice")
                || cl.contains("speech")
                || cl.contains("diarization")
        })
    {
        list.push(("Audio", "Audio & Voice", 6));
    }
    if tasks.iter().any(|t| t == "text-to-image")
        || capabilities
            .iter()
            .any(|c| c.contains("Photorealism") || c.contains("Turbo Generation"))
    {
        list.push(("Image Gen", "Image Generation", 7));
    }
    if tasks.iter().any(|t| t == "text-image-to-text")
        || capabilities
            .iter()
            .any(|c| c.eq_ignore_ascii_case("vision"))
    {
        list.push(("Vision", "Vision & Multimodal", 8));
    }
    if tasks
        .iter()
        .any(|t| t.contains("detection") || t.contains("segmentation") || t.contains("matting"))
        || capabilities.iter().any(|c| {
            let cl = c.to_lowercase();
            cl.contains("segmentation") || cl.contains("detection") || cl.contains("matting")
        })
    {
        list.push(("Detection", "Detection & Seg", 9));
    }
    if tasks.iter().any(|t| t == "text-to-embedding")
        || capabilities.iter().any(|c| {
            let cl = c.to_lowercase();
            cl.contains("search") || cl.contains("retrieval") || cl.contains("embedding")
        })
    {
        list.push(("Embedding", "Embeddings & Search", 10));
    }
    if list.is_empty() {
        list.push(("Reasoning", "Text & Reasoning", 11));
    }
    list
}

fn resolve_worker(master: &Master, requested: Option<&str>) -> Option<(Url, String)> {
    let mut workers = master
        .workers
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    remove_expired(&mut workers);
    let worker = match requested {
        Some(target) => workers.get(Url::parse(target).ok()?.as_str()),
        None => workers.values().min_by_key(|worker| worker.url.as_str()),
    }?;
    Some((worker.url.clone(), worker.api_key.clone()))
}

// Read-only inventory may default to the first worker. Writes must never do so.
fn action_target(master: &Master, requested: Option<&str>) -> Option<(Url, String)> {
    resolve_worker(master, Some(requested?))
}

async fn send_worker_request(
    master: &Master,
    target: &Url,
    api_key: &str,
    method: Method,
    path: &str,
    body: Option<&Value>,
) -> std::result::Result<reqwest::Response, Box<Response>> {
    let Ok(url) = target.join(path) else {
        return Err(Box::new(api_error(
            StatusCode::BAD_REQUEST,
            "invalid_worker_path",
            "Invalid management path",
        )));
    };
    let method_is_read = method == Method::GET;
    let timeout = management_timeout(&method, path);
    let mut req = master
        .client
        .request(method, url)
        .bearer_auth(api_key)
        .timeout(timeout);
    if let Some(body) = body {
        req = req.json(body);
    }
    let response = match req.send().await {
        Ok(resp) => resp,
        Err(error) if error.is_timeout() && !error.is_connect() => {
            return Err(Box::new(api_error(
                StatusCode::GATEWAY_TIMEOUT,
                "worker_response_timeout",
                if method_is_read {
                    "Worker inventory response timed out"
                } else {
                    "Worker response timed out. The operation may still be running. Refresh before retrying."
                },
            )));
        }
        Err(error) => {
            return Err(Box::new(api_error(
                StatusCode::BAD_GATEWAY,
                "worker_unreachable",
                &format!("Could not reach worker {}: {error}", target),
            )));
        }
    };
    if !response.status().is_success() {
        let status = response.status();
        let text = response.text().await.unwrap_or_default();
        let message = serde_json::from_str::<Value>(&text)
            .ok()
            .and_then(|v| {
                v.get("error")
                    .and_then(|e| e.get("message").or(Some(e)))
                    .and_then(Value::as_str)
                    .map(str::to_owned)
            })
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| {
                if text.is_empty() {
                    format!("Worker returned HTTP {status}")
                } else {
                    text
                }
            });
        return Err(Box::new(api_error(
            StatusCode::from_u16(status.as_u16()).unwrap_or(StatusCode::BAD_GATEWAY),
            "worker_management_error",
            &message,
        )));
    }
    Ok(response)
}

fn model_mgmt_path(id: &str, action: Option<&str>) -> Option<String> {
    if matches!(id, "" | "." | "..") {
        return None;
    }
    let mut url = Url::parse("http://localhost/v1/management/models/").ok()?;
    {
        let mut segments = url.path_segments_mut().ok()?;
        segments.pop_if_empty().push(id);
        if let Some(action) = action {
            segments.push(action);
        }
    }
    Some(url.path().to_owned())
}

fn engine_mgmt_path(name: &str, action: Option<&str>) -> Option<String> {
    if name.is_empty()
        || !name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_')
    {
        return None;
    }
    match action {
        None => Some(format!("{ENGINES_PATH}/{name}")),
        Some(a @ ("installation" | "update" | "release-check")) => {
            Some(format!("{ENGINES_PATH}/{name}/{a}"))
        }
        Some(_) => None,
    }
}

fn allowed_transfer_path(path: &str) -> Option<&str> {
    if path == MODEL_DOWNLOAD_PATH {
        return Some(path);
    }
    let rest = path.strip_prefix("/v1/management/engines/")?;
    let (name, action) = rest.split_once('/')?;
    if !name.is_empty()
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_')
        && matches!(action, "installation" | "update")
    {
        Some(path)
    } else {
        None
    }
}

#[derive(Serialize)]
struct WorkerSummary {
    url: String,
    locality: &'static str,
    active_requests: usize,
    model_ids: Vec<String>,
    warm_model_ids: Vec<String>,
    loading_model_ids: Vec<String>,
    capacity: Option<crate::routing::WorkerCapacity>,
    expires_in_ms: u64,
}

#[derive(Default, Clone)]
pub(super) struct InventoryCache(Arc<tokio::sync::Mutex<Option<CachedInventory>>>);

struct CachedInventory {
    fetched: Instant,
    inventory: Arc<Inventory>,
}

#[derive(Default)]
struct Inventory {
    blockers: BTreeMap<String, String>,
    unsupported: Vec<(String, String)>,
    catalog: Vec<ModelConfig>,
    candidates: BTreeMap<String, Candidate>,
    error: Option<String>,
}

impl InventoryCache {
    async fn read(
        &self,
        master: &Master,
        target: &Url,
        api_key: &str,
        refresh: bool,
    ) -> Arc<Inventory> {
        // Only serialize reads of this worker's static inventory. Registration and
        // live GPU metrics never wait on this lock.
        let started = Instant::now();
        let mut slot = self.0.lock().await;
        let ttl = Duration::from_secs(crate::config::defaults().dashboard_inventory_seconds.get());
        if let Some(CachedInventory {
            fetched: at,
            inventory: value,
        }) = slot.as_ref()
            && ((!refresh && at.elapsed() < ttl) || *at >= started)
        {
            return value.clone();
        }
        let (catalog, candidates) = tokio::join!(
            send_worker_request(
                master,
                target,
                api_key,
                Method::GET,
                "/v1/management/catalog",
                None
            ),
            send_worker_request(
                master,
                target,
                api_key,
                Method::GET,
                MODELS_CANDIDATES_PATH,
                None
            )
        );
        let mut inventory = Inventory::default();
        if let Ok(resp) = catalog
            && let Ok(doc) = resp.json::<WorkerCatalogResponse>().await
            && let Ok(parsed) = serde_json::from_str::<crate::schema::CatalogFile>(&doc.catalog)
        {
            inventory.blockers = doc.blockers;
            inventory.unsupported = doc.unsupported;
            inventory.catalog = parsed
                .models
                .into_iter()
                .filter_map(|entry| entry.try_into().ok())
                .collect();
        } else {
            inventory.error = Some(format!("Could not verify catalog on {target}"));
        }
        if let Ok(resp) = candidates
            && let Ok(list) = resp.json::<Vec<Candidate>>().await
        {
            inventory.candidates = list
                .into_iter()
                .map(|item| (item.id.clone(), item))
                .collect();
        } else {
            inventory.error = Some(format!("Could not verify install candidates on {target}"));
        }
        let inventory = Arc::new(inventory);
        *slot = inventory.error.is_none().then(|| CachedInventory {
            fetched: Instant::now(),
            inventory: inventory.clone(),
        });
        inventory
    }
}

async fn dashboard_state(
    State(master): State<Arc<Master>>,
    headers: HeaderMap,
    Query(query): Query<WorkerQuery>,
) -> Response {
    if !has_key(&headers, &master.api_key) {
        return unauthorized();
    }

    let now = Instant::now();
    let mut workers_snapshot = Vec::new();
    let mut model_warm_on: HashMap<String, Vec<String>> = HashMap::new();
    let mut model_available_on: HashMap<String, Vec<String>> = HashMap::new();
    let focused_target: Option<(Url, String, InventoryCache)>;

    {
        let mut pool = master
            .workers
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        remove_expired(&mut pool);
        for worker in pool.values() {
            let url_str = worker.url.as_str().to_string();
            let mut model_ids = Vec::with_capacity(worker.models.len());
            let mut warm_model_ids = Vec::new();
            let mut loading_model_ids = Vec::new();
            for m in &worker.models {
                model_ids.push(m.id.clone());
                model_available_on
                    .entry(m.id.clone())
                    .or_default()
                    .push(url_str.clone());
                if m.resident == Some(true) {
                    warm_model_ids.push(m.id.clone());
                    model_warm_on
                        .entry(m.id.clone())
                        .or_default()
                        .push(url_str.clone());
                }
                if m.status.as_deref() == Some("loading") {
                    loading_model_ids.push(m.id.clone());
                }
            }
            workers_snapshot.push(WorkerSummary {
                url: url_str,
                locality: locality_label(locality_rank(worker)),
                active_requests: worker.active.load(std::sync::atomic::Ordering::Relaxed),
                model_ids,
                warm_model_ids,
                loading_model_ids,
                capacity: worker.capacity.clone(),
                expires_in_ms: worker.expires.saturating_duration_since(now).as_millis() as u64,
            });
        }
        workers_snapshot.sort_by(|a, b| a.url.cmp(&b.url));
        // Only the initial snapshot may choose a default. An explicit empty or
        // expired selection leaves the dashboard in fleet-only mode.
        focused_target = match query.worker.as_deref() {
            None => workers_snapshot
                .first()
                .and_then(|first| pool.get(&first.url)),
            Some(requested) => Url::parse(requested)
                .ok()
                .and_then(|url| pool.get(url.as_str())),
        }
        .map(|worker| {
            (
                worker.url.clone(),
                worker.api_key.clone(),
                worker.inventory.clone(),
            )
        });
    }

    let mut remote_models = Vec::new();
    let mut inventory = Arc::new(Inventory::default());
    let mut vram_used_bytes = None;
    let mut vram_total_bytes = None;
    let mut vram_free_bytes = None;
    let mut worker_error = None;

    if let Some((target, api_key, cache)) = &focused_target {
        let models_fut =
            send_worker_request(&master, target, api_key, Method::GET, "/v1/models", None);
        let (models_res, snapshot) = tokio::join!(
            models_fut,
            cache.read(&master, target, api_key, query.refresh)
        );
        inventory = snapshot;
        worker_error = inventory.error.clone();
        match models_res {
            Ok(resp) => {
                if let Ok(parsed) = resp.json::<crate::types::ModelsResponse>().await {
                    vram_used_bytes = parsed.vram_used_bytes;
                    vram_total_bytes = parsed.vram_total_bytes;
                    vram_free_bytes = parsed.vram_free_bytes;
                    remote_models = parsed.data;
                } else {
                    worker_error = Some(format!("Invalid model inventory from {target}"));
                }
            }
            Err(_) => {
                worker_error = Some(format!("Could not query models on worker {target}"));
            }
        }
    }

    let metrics = master.request_history.metrics();
    let recent_requests: Vec<_> = master
        .request_history
        .snapshot()
        .into_iter()
        .take(100)
        .map(|record| {
            let phase = if record.status == 499 {
                "cancelled"
            } else {
                match record.phase {
                    crate::telemetry::RequestPhase::Incoming => "incoming",
                    crate::telemetry::RequestPhase::Processing => "processing",
                    crate::telemetry::RequestPhase::Succeeded => "completed",
                    crate::telemetry::RequestPhase::Failed => "failed",
                }
            };
            json!({
                "id": record.id,
                "endpoint": record.endpoint,
                "model": record.model,
                "phase": phase,
                "ts": record.ts,
                "status": record.status,
                "latency_ms": record.latency_ms,
                "prompt_tokens": record.prompt_tokens,
                "completion_tokens": record.completion_tokens,
                "generation_ms": record.generation_ms,
                "tokens_per_second": record.tokens_per_second(),
                "error": record.error,
            })
        })
        .collect();

    let mut models_json = build_model_rows(
        &master,
        &remote_models,
        &inventory,
        &metrics.per_model,
        &model_warm_on,
        &model_available_on,
    );

    for row in &mut models_json {
        let Some(id) = row["id"].as_str() else {
            continue;
        };
        let configured = inventory.catalog.iter().any(|m| m.id == id);
        let issue = inventory
            .blockers
            .get(id)
            .filter(|_| configured && row["resident"] != true && row["loading"] != true);
        let unsupported = inventory.unsupported.iter().find(|(key, _)| key == id);
        if let Some(reason) = issue {
            row["blocker"] = json!(reason);
        } else if !configured
            && row["installed"] != true
            && row["candidate"].is_null()
            && let Some((_, reason)) = unsupported
        {
            row["blocker"] = json!(reason);
        }
        row["configured"] = json!(configured);
    }

    let avg_latency_ms = if metrics.latency_history.is_empty() {
        0.0
    } else {
        metrics.latency_history.iter().sum::<u64>() as f64 / metrics.latency_history.len() as f64
    };
    let latest_tps = metrics.tps_history.last().copied();

    (
        [(header::CACHE_CONTROL, "no-store")],
        Json(json!({
            "server": {
                "version": env!("CARGO_PKG_VERSION"),
                "mode": "master",
                "worker_count": workers_snapshot.len(),
                "focused_worker": focused_target.as_ref().map(|(u, ..)| u.as_str()),
                "worker_error": worker_error,
            },
            "performance": {
                "vram_used_bytes": vram_used_bytes,
                "vram_total_bytes": vram_total_bytes,
                "vram_free_bytes": vram_free_bytes,
                "total_requests": metrics.total_requests,
                "total_errors": metrics.total_errors,
                "avg_latency_ms": avg_latency_ms,
                "latest_tps": latest_tps,
                "tps_history": metrics.tps_history,
                "latency_history": metrics.latency_history,
            },
            "workers": workers_snapshot,
            "models": models_json,
            "requests": recent_requests,
            "logs": master.logs.snapshot(),
        })),
    )
        .into_response()
}

fn build_model_rows(
    master: &Master,
    remote: &[ModelInfo],
    inventory: &Inventory,
    per_model: &HashMap<String, crate::telemetry::ModelTelemetryStats>,
    warm_on: &HashMap<String, Vec<String>>,
    available_on: &HashMap<String, Vec<String>>,
) -> Vec<Value> {
    let Inventory {
        catalog,
        unsupported,
        candidates,
        ..
    } = inventory;
    let mut available = available_models(master);
    for m in remote {
        available.insert(m.id.clone(), m.clone());
    }

    let mut rows = Vec::new();
    let mut seen = BTreeSet::new();
    for m in catalog {
        available.entry(m.id.clone()).or_insert_with(|| {
            let mut info = crate::types::ModelInfo::new(&m.id);
            info.tasks = m.tasks.clone();
            info.engine = m.engine_plan().first().map(ToString::to_string);
            info
        });
    }
    for (id, _) in unsupported {
        if !candidates.contains_key(id) {
            available
                .entry(id.clone())
                .or_insert_with(|| crate::types::ModelInfo::new(id));
        }
    }

    for model in available.into_values() {
        seen.insert(model.id.clone());
        let local = remote.iter().find(|entry| entry.id == model.id);
        let config = master
            .cloud
            .models
            .iter()
            .chain(catalog)
            .find(|entry| entry.id == model.id);
        let info = local.unwrap_or(&model);
        let name = config.map_or_else(|| model.id.clone(), |m| m.name.clone());
        let modality = config
            .map(|m| m.modality.as_str().to_owned())
            .unwrap_or_else(|| {
                let input = info.modalities_in.as_deref().unwrap_or_default().join("+");
                let output = info.modalities_out.as_deref().unwrap_or_default().join("+");
                if input.is_empty() || output.is_empty() {
                    "—".into()
                } else {
                    format!("{input} → {output}")
                }
            });
        let locality = model
            .locality
            .as_deref()
            .unwrap_or("worker")
            .to_ascii_uppercase();
        let provider = (model.locality.as_deref() == Some("cloud"))
            .then(|| model.owned_by.clone())
            .flatten();
        let engine = info.engine.clone();
        let engine_display = engine
            .as_deref()
            .map(crate::engine_inventory::display_name)
            .map(str::to_owned);
        let capabilities = info.capabilities.clone().unwrap_or_default();
        let tasks = info.tasks.clone();
        let total_params = config.and_then(|m| m.total_params);
        let benchmarks = config.and_then(|m| m.benchmarks.clone());
        let resident = local.and_then(|m| m.resident);
        let loading = local.and_then(|m| m.status.as_deref()) == Some("loading");
        let load_ms = local.and_then(|m| m.load_ms_estimate);
        let installed = local.is_some_and(|m| m.installed != Some(false)) || locality == "CLOUD";
        let download_bytes = candidates.get(&model.id).map(|item| item.bytes);
        let requires_live_session = provider.is_none()
            && engine.as_deref() == Some(crate::inference::engines::speech::NAME);

        rows.push(format_model_json(ModelRowArgs {
            id: &model.id,
            name: &name,
            modality: &modality,
            provider: provider.as_deref(),
            engine: engine.as_deref(),
            engine_display: engine_display.as_deref(),
            locality: &locality,
            capabilities: &capabilities,
            tasks: &tasks,
            total_params,
            benchmarks: benchmarks.as_ref(),
            resident,
            loading,
            load_ms,
            vram_mb_estimate: info.vram_mb_estimate,
            installed,
            download_bytes,
            requires_live_session,
            candidate: candidates.get(&model.id),
            stats: per_model.get(&model.id),
            warm_on: warm_on.get(&model.id),
            available_on: available_on.get(&model.id),
        }));
    }

    for item in candidates.values() {
        if seen.contains(&item.id) {
            continue;
        }
        let modality = item.tasks.first().cloned().unwrap_or_default();
        let engine_opt = (!item.engine.is_empty()).then_some(item.engine.as_str());
        let engine_display = engine_opt.map(crate::engine_inventory::display_name);
        rows.push(format_model_json(ModelRowArgs {
            id: &item.id,
            name: &item.name,
            modality: &modality,
            provider: None,
            engine: engine_opt,
            engine_display,
            locality: "LOCAL",
            capabilities: &item.capabilities,
            tasks: &item.tasks,
            total_params: item.params,
            benchmarks: None,
            resident: None,
            loading: false,
            load_ms: None,
            vram_mb_estimate: None,
            installed: false,
            download_bytes: Some(item.bytes),
            requires_live_session: engine_opt == Some(crate::inference::engines::speech::NAME),
            candidate: Some(item),
            stats: per_model.get(&item.id),
            warm_on: warm_on.get(&item.id),
            available_on: available_on.get(&item.id),
        }));
    }

    rows
}

struct ModelRowArgs<'a> {
    id: &'a str,
    name: &'a str,
    modality: &'a str,
    provider: Option<&'a str>,
    engine: Option<&'a str>,
    engine_display: Option<&'a str>,
    locality: &'a str,
    capabilities: &'a [String],
    tasks: &'a [String],
    total_params: Option<u64>,
    benchmarks: Option<&'a BenchmarkMetrics>,
    resident: Option<bool>,
    loading: bool,
    load_ms: Option<u64>,
    vram_mb_estimate: Option<u64>,
    installed: bool,
    download_bytes: Option<u64>,
    requires_live_session: bool,
    candidate: Option<&'a Candidate>,
    stats: Option<&'a crate::telemetry::ModelTelemetryStats>,
    warm_on: Option<&'a Vec<String>>,
    available_on: Option<&'a Vec<String>>,
}

fn format_model_json(args: ModelRowArgs<'_>) -> Value {
    let (size_badge, size_display, size_rank, inferred_params) =
        size_tier(args.id, args.name, args.total_params);
    let real_tasks = classify_real_life_tasks(args.id, args.tasks, args.capabilities);
    let (primary_task_short, primary_task_display, primary_task_prio) = real_tasks[0];
    let avg_tps = args
        .stats
        .filter(|s| s.tps_n > 0)
        .map(|s| s.tps_sum / s.tps_n as f64);

    json!({
        "id": args.id,
        "name": args.name,
        "modality": args.modality,
        "provider": args.provider,
        "engine": args.engine,
        "engine_display": args.engine_display,
        "locality": args.locality,
        "capabilities": args.capabilities,
        "tasks": args.tasks,
        "real_life_tasks": real_tasks.iter().map(|t| t.1).collect::<Vec<_>>(),
        "primary_task": {
            "short": primary_task_short,
            "display": primary_task_display,
            "priority": primary_task_prio,
        },
        "size": {
            "badge": size_badge,
            "display": size_display,
            "rank": size_rank,
            "params": inferred_params,
        },
        "benchmarks": args.benchmarks,
        "resident": args.resident,
        "loading": args.loading,
        "load_ms": args.load_ms,
        "vram_mb_estimate": args.vram_mb_estimate,
        "installed": args.installed,
        "download_bytes": args.download_bytes,
        "requires_live_session": args.requires_live_session,
        "candidate": args.candidate.map(|c| json!({
            "id": c.id,
            "name": c.name,
            "revision": c.revision,
            "manifest": c.manifest,
            "local_files": c.local_files,
            "bytes": c.bytes,
        })),
        "requests": args.stats.map_or(0, |s| s.requests),
        "errors": args.stats.map_or(0, |s| s.errors),
        "avg_tps": avg_tps,
        "warm_on": args.warm_on.cloned().unwrap_or_default(),
        "available_on": args.available_on.cloned().unwrap_or_default(),
    })
}

async fn dashboard_logs(State(master): State<Arc<Master>>, headers: HeaderMap) -> Response {
    if !has_key(&headers, &master.api_key) {
        return unauthorized();
    }
    (
        [(header::CACHE_CONTROL, "no-store")],
        Json(json!({ "logs": master.logs.snapshot() })),
    )
        .into_response()
}

async fn clear_logs(State(master): State<Arc<Master>>, headers: HeaderMap) -> Response {
    if !has_key(&headers, &master.api_key) {
        return unauthorized();
    }
    master.logs.clear();
    StatusCode::NO_CONTENT.into_response()
}

async fn worker_engines(
    State(master): State<Arc<Master>>,
    headers: HeaderMap,
    Query(query): Query<WorkerQuery>,
) -> Response {
    if !has_key(&headers, &master.api_key) {
        return unauthorized();
    }
    let Some((target, api_key)) = resolve_worker(&master, query.worker.as_deref()) else {
        return api_error(
            StatusCode::NOT_FOUND,
            "worker_not_found",
            "No worker registered",
        );
    };
    let resp = match send_worker_request(
        &master,
        &target,
        &api_key,
        Method::GET,
        ENGINES_PATH,
        None,
    )
    .await
    {
        Ok(r) => r,
        Err(e) => return *e,
    };
    let Ok(data) = resp.json::<Value>().await else {
        return api_error(
            StatusCode::BAD_GATEWAY,
            "invalid_worker_response",
            "Worker returned invalid engine inventory",
        );
    };
    let rows: Vec<Value> = data["engines"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|item| {
            let id = item.get("name")?.as_str()?;
            let action = if item["installation_available"] == true {
                Some("installation")
            } else if item["update_available"] == true {
                Some("update")
            } else {
                None
            };
            let name = item["display_name"].as_str().unwrap_or(id);
            let version = item["installed_display_version"]
                .as_str()
                .or_else(|| item["version"].as_str())
                .filter(|s| !s.is_empty())
                .unwrap_or("unavailable");
            Some(json!({
                "id": id,
                "label": name,
                "installed": item["installed"] == true,
                "managed": item["managed"] == true,
                "version": if item["installed"] == false { "Not installed" } else { version },
                "available": item["available_display_version"].as_str(),
                "action": action,
                "operation": action.and_then(|a| engine_mgmt_path(id, Some(a))),
                "release": (item["release_check_available"] == true).then(|| engine_mgmt_path(id, Some("release-check"))).flatten(),
                "remove": (item["installed"] == true && item["managed"] == true).then(|| engine_mgmt_path(id, None)).flatten(),
            }))
        })
        .collect();
    Json(json!({ "worker": target.as_str(), "engines": rows })).into_response()
}

async fn worker_storage(
    State(master): State<Arc<Master>>,
    headers: HeaderMap,
    Query(query): Query<WorkerQuery>,
) -> Response {
    if !has_key(&headers, &master.api_key) {
        return unauthorized();
    }
    let Some((target, api_key)) = resolve_worker(&master, query.worker.as_deref()) else {
        return api_error(
            StatusCode::NOT_FOUND,
            "worker_not_found",
            "No worker registered",
        );
    };
    let resp = match send_worker_request(
        &master,
        &target,
        &api_key,
        Method::GET,
        "/v1/management/storage",
        None,
    )
    .await
    {
        Ok(r) => r,
        Err(e) => return *e,
    };
    let Ok((entries, skipped)) = resp
        .json::<(Vec<crate::model_storage::Entry>, usize)>()
        .await
    else {
        return api_error(
            StatusCode::BAD_GATEWAY,
            "invalid_worker_response",
            "Worker returned invalid storage inventory",
        );
    };
    Json(json!({ "worker": target.as_str(), "entries": entries, "skipped": skipped }))
        .into_response()
}

async fn worker_install_model(
    State(master): State<Arc<Master>>,
    headers: HeaderMap,
    Query(query): Query<WorkerQuery>,
    Json(body): Json<InstallModelBody>,
) -> Response {
    if !has_key(&headers, &master.api_key) {
        return unauthorized();
    }
    let Some((target, api_key)) = action_target(&master, query.worker.as_deref()) else {
        return api_error(
            StatusCode::NOT_FOUND,
            "worker_not_found",
            "Select a registered worker for this action",
        );
    };
    let payload = json!({
        "id": body.id,
        "revision": body.revision,
        "manifest": body.manifest,
    });
    master.logs.push(
        "INFO",
        "dashboard",
        format!("Installing model {} on {}", body.id, target),
    );
    let resp = match send_worker_request(
        &master,
        &target,
        &api_key,
        Method::POST,
        MODEL_DOWNLOAD_PATH,
        Some(&payload),
    )
    .await
    {
        Ok(r) => r,
        Err(e) => return *e,
    };
    let status = resp.json::<Value>().await.unwrap_or_else(|_| json!({}));
    Json(json!({ "path": MODEL_DOWNLOAD_PATH, "status": status })).into_response()
}

async fn worker_load_model(
    State(master): State<Arc<Master>>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Query(query): Query<WorkerQuery>,
) -> Response {
    worker_residency_action(master, headers, id, query, true).await
}

async fn worker_unload_model(
    State(master): State<Arc<Master>>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Query(query): Query<WorkerQuery>,
) -> Response {
    worker_residency_action(master, headers, id, query, false).await
}

async fn worker_residency_action(
    master: Arc<Master>,
    headers: HeaderMap,
    id: String,
    query: WorkerQuery,
    load: bool,
) -> Response {
    if !has_key(&headers, &master.api_key) {
        return unauthorized();
    }
    let Some(path) = model_mgmt_path(&id, Some(if load { "load" } else { "unload" })) else {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_model_id",
            "Invalid model ID",
        );
    };
    let Some((target, api_key)) = action_target(&master, query.worker.as_deref()) else {
        return api_error(
            StatusCode::NOT_FOUND,
            "worker_not_found",
            "Select a registered worker for this action",
        );
    };
    let action_word = if load { "loaded" } else { "unloaded" };
    match send_worker_request(&master, &target, &api_key, Method::POST, &path, None).await {
        Ok(_) => {
            let note = format!("{id} {action_word}");
            master
                .logs
                .push("INFO", "dashboard", format!("{note} on {target}"));
            Json(json!({ "note": note })).into_response()
        }
        Err(e) => {
            master.logs.push(
                "WARN",
                "dashboard",
                format!("Failed to {action_word} {id} on {target}"),
            );
            *e
        }
    }
}

async fn worker_remove_model(
    State(master): State<Arc<Master>>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Query(query): Query<WorkerQuery>,
) -> Response {
    if !has_key(&headers, &master.api_key) {
        return unauthorized();
    }
    let Some(path) = model_mgmt_path(&id, None) else {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_model_id",
            "Invalid model ID",
        );
    };
    let Some((target, api_key)) = action_target(&master, query.worker.as_deref()) else {
        return api_error(
            StatusCode::NOT_FOUND,
            "worker_not_found",
            "Select a registered worker for this action",
        );
    };
    let resp =
        match send_worker_request(&master, &target, &api_key, Method::DELETE, &path, None).await {
            Ok(r) => r,
            Err(e) => return *e,
        };
    let note = if resp.status() != StatusCode::NO_CONTENT {
        let result = resp.json::<Value>().await.unwrap_or_default();
        if let Some(failed) = result["failed"].as_array().filter(|f| !f.is_empty()) {
            format!(
                "{id} removed from catalog · {} files could not be deleted",
                failed.len()
            )
        } else {
            format!("Uninstalled {id}")
        }
    } else {
        format!("Uninstalled {id}")
    };
    master
        .logs
        .push("INFO", "dashboard", format!("{note} ({target})"));
    Json(json!({ "note": note })).into_response()
}

async fn worker_engine_action(
    State(master): State<Arc<Master>>,
    headers: HeaderMap,
    Path((name, action)): Path<(String, String)>,
    Query(query): Query<WorkerQuery>,
) -> Response {
    if !has_key(&headers, &master.api_key) {
        return unauthorized();
    }
    let Some(path) = engine_mgmt_path(&name, Some(&action)) else {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_engine_action",
            "Invalid engine name or action",
        );
    };
    let Some((target, api_key)) = action_target(&master, query.worker.as_deref()) else {
        return api_error(
            StatusCode::NOT_FOUND,
            "worker_not_found",
            "Select a registered worker for this action",
        );
    };
    let resp =
        match send_worker_request(&master, &target, &api_key, Method::POST, &path, None).await {
            Ok(r) => r,
            Err(e) => return *e,
        };
    let body = resp.json::<Value>().await.unwrap_or_default();
    if action == "release-check" {
        let available = body["display_version"]
            .as_str()
            .or_else(|| body["latest"].as_str())
            .map(str::to_owned);
        let detail = body["detail"].as_str().unwrap_or("");
        let note = format!(
            "Available {} · {detail}",
            available.as_deref().unwrap_or("unknown")
        );
        master.logs.push("INFO", "dashboard", note.clone());
        Json(json!({ "available": available, "detail": detail, "note": note })).into_response()
    } else {
        master.logs.push(
            "INFO",
            "dashboard",
            format!("Engine {name} {action} started on {target}"),
        );
        Json(json!({ "path": path, "status": body })).into_response()
    }
}

async fn worker_remove_engine(
    State(master): State<Arc<Master>>,
    headers: HeaderMap,
    Path(name): Path<String>,
    Query(query): Query<WorkerQuery>,
) -> Response {
    if !has_key(&headers, &master.api_key) {
        return unauthorized();
    }
    let Some(path) = engine_mgmt_path(&name, None) else {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_engine_name",
            "Invalid engine name",
        );
    };
    let Some((target, api_key)) = action_target(&master, query.worker.as_deref()) else {
        return api_error(
            StatusCode::NOT_FOUND,
            "worker_not_found",
            "Select a registered worker for this action",
        );
    };
    if let Err(e) =
        send_worker_request(&master, &target, &api_key, Method::DELETE, &path, None).await
    {
        return *e;
    }
    let note = format!("Uninstalled {name}");
    master
        .logs
        .push("INFO", "dashboard", format!("{note} ({target})"));
    Json(json!({ "note": note })).into_response()
}

const TRANSFERS_PATH: &str = "/v1/management/transfers";

async fn worker_transfers(
    State(master): State<Arc<Master>>,
    headers: HeaderMap,
    Query(query): Query<WorkerQuery>,
) -> Response {
    if !has_key(&headers, &master.api_key) {
        return unauthorized();
    }
    let Some((target, key)) = action_target(&master, query.worker.as_deref()) else {
        return api_error(
            StatusCode::NOT_FOUND,
            "worker_not_found",
            "Select a registered worker",
        );
    };
    match send_worker_request(&master, &target, &key, Method::GET, TRANSFERS_PATH, None).await {
        Ok(resp) => match resp.json::<Value>().await {
            Ok(body) => Json(body).into_response(),
            Err(_) => api_error(
                StatusCode::BAD_GATEWAY,
                "invalid_transfer_status",
                "Worker returned invalid transfer status",
            ),
        },
        Err(error) => *error,
    }
}

async fn cancel_transfer(
    State(master): State<Arc<Master>>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Query(query): Query<WorkerQuery>,
) -> Response {
    if !has_key(&headers, &master.api_key) {
        return unauthorized();
    }
    if id.is_empty() || !id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-') {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_transfer_id",
            "Invalid transfer ID",
        );
    }
    let Some((target, key)) = action_target(&master, query.worker.as_deref()) else {
        return api_error(
            StatusCode::NOT_FOUND,
            "worker_not_found",
            "Select a registered worker",
        );
    };
    match send_worker_request(
        &master,
        &target,
        &key,
        Method::DELETE,
        &format!("{TRANSFERS_PATH}/{id}"),
        None,
    )
    .await
    {
        Ok(_) => StatusCode::ACCEPTED.into_response(),
        Err(error) => *error,
    }
}

async fn worker_transfer_status(
    State(master): State<Arc<Master>>,
    headers: HeaderMap,
    Query(query): Query<TransferQuery>,
) -> Response {
    if !has_key(&headers, &master.api_key) {
        return unauthorized();
    }
    let Some(path) = allowed_transfer_path(&query.path) else {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_transfer_path",
            "Invalid transfer path",
        );
    };
    let Some((target, api_key)) = resolve_worker(&master, query.worker.as_deref()) else {
        return api_error(
            StatusCode::NOT_FOUND,
            "worker_not_found",
            "No worker registered",
        );
    };
    let resp = match send_worker_request(&master, &target, &api_key, Method::GET, path, None).await
    {
        Ok(r) => r,
        Err(e) => return *e,
    };
    let status = resp.json::<Value>().await.unwrap_or_default();
    Json(json!({ "path": path, "status": status })).into_response()
}

async fn worker_transfer_cancel(
    State(master): State<Arc<Master>>,
    headers: HeaderMap,
    Query(query): Query<TransferQuery>,
) -> Response {
    if !has_key(&headers, &master.api_key) {
        return unauthorized();
    }
    let Some(path) = allowed_transfer_path(&query.path) else {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_transfer_path",
            "Invalid transfer path",
        );
    };
    let Some((target, api_key)) = action_target(&master, query.worker.as_deref()) else {
        return api_error(
            StatusCode::NOT_FOUND,
            "worker_not_found",
            "Select a registered worker for this action",
        );
    };
    let resp =
        match send_worker_request(&master, &target, &api_key, Method::DELETE, path, None).await {
            Ok(r) => r,
            Err(e) => return *e,
        };
    let status = resp.json::<Value>().await.unwrap_or_default();
    Json(json!({ "path": path, "status": status })).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proxy::ProxyService;
    use crate::telemetry::{RequestHistory, TraceHistory};
    use axum::body::{Body, to_bytes};
    use axum::extract::Request as AxumRequest;
    use axum::routing::any;
    use std::sync::atomic::AtomicUsize;
    use tower::ServiceExt;

    fn test_master() -> Arc<Master> {
        let cloud = crate::ModelRegistry::default();
        Arc::new(Master {
            api_key: "master-key".into(),
            registration_key: Some("reg-key".into()),
            proxy: ProxyService::new(&cloud),
            cloud,
            client: reqwest::Client::new(),
            workers: Mutex::new(HashMap::new()),
            next: AtomicUsize::new(0),
            request_history: RequestHistory::default(),
            traces: Some(("trace-key".into(), TraceHistory::default())),
            logs: LogHistory::default(),
        })
    }

    #[tokio::test]
    async fn web_dashboard_serves_spa_and_enforces_auth() {
        let state = test_master();
        let app = crate::master::router(state);
        for (path, mime) in [
            ("/dashboard/activity.js", "text/javascript"),
            ("/dashboard/activity.css", "text/css"),
        ] {
            let res = app
                .clone()
                .oneshot(AxumRequest::get(path).body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(res.status(), StatusCode::OK);
            assert!(
                res.headers()[header::CONTENT_TYPE]
                    .to_str()
                    .unwrap()
                    .starts_with(mime)
            );
        }
        let bundle = include_str!(concat!(env!("RUNE_DASHBOARD_DIST"), "/activity.js"));
        for feature in [
            "Models Catalog",
            "Disk Usage",
            "API activity",
            "Request trace",
        ] {
            assert!(
                bundle.contains(feature),
                "missing dashboard feature {feature}"
            );
        }
        for path in ["/", "/dashboard", "/dashboard/"] {
            let res = app
                .clone()
                .oneshot(AxumRequest::get(path).body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(res.status(), StatusCode::OK);
            let html = String::from_utf8(
                to_bytes(res.into_body(), 256 * 1024)
                    .await
                    .unwrap()
                    .to_vec(),
            )
            .unwrap();
            assert!(html.contains("Rune Infer"));
            assert!(html.contains("id=\"dashboard\""));
            assert!(html.contains("/dashboard/activity.css"));
            assert!(html.contains("/dashboard/activity.js"));
        }
        let unauth = app
            .oneshot(
                AxumRequest::get("/v1/dashboard/state")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);
    }

    #[test]
    fn residency_actions_have_a_separate_deadline() {
        let inventory = management_timeout(&Method::GET, ENGINES_PATH);
        for action in ["load", "unload"] {
            let path = model_mgmt_path("test", Some(action)).unwrap();
            assert!(management_timeout(&Method::POST, &path) > inventory);
            assert_eq!(management_timeout(&Method::GET, &path), inventory);
        }
        assert_eq!(
            management_timeout(&Method::POST, MODEL_DOWNLOAD_PATH),
            inventory
        );
    }

    #[tokio::test]
    async fn web_dashboard_state_and_worker_controls_work_end_to_end() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin = Url::parse(&format!("http://{}/", listener.local_addr().unwrap())).unwrap();
        use std::sync::atomic::{AtomicUsize, Ordering};
        static LIVE: AtomicUsize = AtomicUsize::new(0);
        static STATIC: AtomicUsize = AtomicUsize::new(0);
        let stub = Router::new().fallback(any(|req: AxumRequest| async move {
            match req.uri().path() {
                "/v1/models" => {
                    LIVE.fetch_add(1, Ordering::Relaxed);
                }
                "/v1/management/catalog" | MODELS_CANDIDATES_PATH => {
                    STATIC.fetch_add(1, Ordering::Relaxed);
                }
                _ => {}
            }
            assert_eq!(req.headers()[header::AUTHORIZATION], "Bearer worker-key");
            match (req.method().clone(), req.uri().path()) {
                (Method::GET, "/v1/models") => Json(json!({
                    "object": "list",
                    "data": [{
                        "id": "qwen4-unbound-35b-a3b-nvfp4",
                        "object": "model",
                        "created": 1727827200,
                        "permission": [],
                        "root": "qwen4-unbound-35b-a3b-nvfp4",
                        "parent": null,
                        "installed": true,
                        "resident": true,
                        "engine": "llama-server",
                        "tasks": ["text-to-text"],
                        "capabilities": ["Chat", "Tool Call"],
                        "load_ms_estimate": 1200
                    }],
                    "vram_total_bytes": 24_000_000_000u64,
                    "vram_used_bytes": 12_000_000_000u64,
                    "vram_free_bytes": 12_000_000_000u64
                })),
                (Method::GET, "/v1/management/catalog") => Json(json!({
                    "revision": "rev1",
                    "catalog": r#"{"schema_version":3,"models":[]}"#
                })),
                (Method::GET, MODELS_CANDIDATES_PATH) => Json(json!([{
                    "id": "cand-model",
                    "name": "Candidate Model",
                    "bytes": 2048,
                    "revision": "r1",
                    "manifest": "m1",
                    "engine": "llama-server",
                    "tasks": ["text-to-text"],
                    "capabilities": ["Chat"],
                    "params": 4_000_000_000u64,
                    "license": "MIT",
                    "sourceUrl": "https://example.com/cand",
                    "recommended": false
                }])),
                (Method::GET, ENGINES_PATH) => Json(json!({
                    "engines": [{
                        "name": "llama-cpp",
                        "display_name": "llama.cpp",
                        "installed": true,
                        "managed": true,
                        "installed_display_version": "b13000",
                        "available_display_version": "b13100",
                        "update_available": true,
                        "release_check_available": true
                    }]
                })),
                (Method::GET, "/v1/management/storage") => Json(json!([
                    [{"label": "qwen/unbound", "bytes": 4096, "children": []}],
                    0
                ])),
                (Method::POST, "/v1/management/models/qwen4-unbound-35b-a3b-nvfp4/load") => {
                    Json(json!({"changed": true}))
                }
                (Method::POST, "/v1/management/engines/llama-cpp/release-check") => {
                    Json(json!({"display_version": "b13200", "detail": "Update found"}))
                }
                (Method::GET, "/v1/management/engines/llama-cpp/update") => {
                    Json(json!({"phase": "downloading", "downloaded": 50, "total": 100}))
                }
                _ => panic!(
                    "unexpected worker call: {} {}",
                    req.method(),
                    req.uri().path()
                ),
            }
        }));
        let task = tokio::spawn(async move { axum::serve(listener, stub).await.unwrap() });

        let master = test_master();
        master.logs.push("INFO", "test", "Dashboard test log line");
        let mut model_info = ModelInfo::new("qwen4-unbound-35b-a3b-nvfp4");
        model_info.installed = Some(true);
        model_info.resident = Some(true);
        master.workers.lock().unwrap().insert(
            origin.to_string(),
            crate::master::Worker {
                instance: None,
                inventory: Default::default(),
                url: origin.clone(),
                api_key: "worker-key".into(),
                models: vec![model_info],
                capacity: Some(crate::routing::WorkerCapacity {
                    max_loaded_models: 1,
                    loaded_count: 1,
                    ..Default::default()
                }),
                active: Arc::default(),
                dispatched: HashMap::new(),
                expires: Instant::now() + Duration::from_secs(60),
            },
        );
        let app = crate::master::router(master.clone());

        let state_res = app
            .clone()
            .oneshot(
                AxumRequest::get("/v1/dashboard/state")
                    .header(header::AUTHORIZATION, "Bearer master-key")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(state_res.status(), StatusCode::OK);
        let body: Value =
            serde_json::from_slice(&to_bytes(state_res.into_body(), 128 * 1024).await.unwrap())
                .unwrap();
        assert_eq!(body["server"]["worker_count"], 1);
        assert_eq!(body["performance"]["vram_total_bytes"], 24_000_000_000u64);
        assert!(
            body["models"]
                .as_array()
                .unwrap()
                .iter()
                .any(|m| m["id"] == "qwen4-unbound-35b-a3b-nvfp4" && m["resident"] == true)
        );
        assert!(
            body["models"]
                .as_array()
                .unwrap()
                .iter()
                .any(|m| m["id"] == "cand-model" && m["installed"] == false)
        );
        assert_eq!(body["logs"][0]["message"], "Dashboard test log line");

        for (suffix, expected) in [("", 2), ("?refresh=true", 4)] {
            let res = app
                .clone()
                .oneshot(
                    AxumRequest::get(format!("/v1/dashboard/state{suffix}"))
                        .header(header::AUTHORIZATION, "Bearer master-key")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(res.status(), StatusCode::OK);
            assert_eq!(STATIC.load(Ordering::Relaxed), expected);
        }
        assert_eq!(LIVE.load(Ordering::Relaxed), 3);
        let eng_res = app
            .clone()
            .oneshot(
                AxumRequest::get("/v1/dashboard/worker/engines")
                    .header(header::AUTHORIZATION, "Bearer master-key")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(eng_res.status(), StatusCode::OK);
        let eng_json: Value =
            serde_json::from_slice(&to_bytes(eng_res.into_body(), 16 * 1024).await.unwrap())
                .unwrap();
        assert_eq!(eng_json["engines"][0]["action"], "update");

        let sto_res = app
            .clone()
            .oneshot(
                AxumRequest::get("/v1/dashboard/worker/storage")
                    .header(header::AUTHORIZATION, "Bearer master-key")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(sto_res.status(), StatusCode::OK);

        for suffix in ["", "?worker=", "?worker=http://offline.invalid/"] {
            let result = app
                .clone()
                .oneshot(
                    AxumRequest::post(format!(
                        "/v1/dashboard/worker/models/qwen4-unbound-35b-a3b-nvfp4/load{suffix}"
                    ))
                    .header(header::AUTHORIZATION, "Bearer master-key")
                    .body(Body::empty())
                    .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(result.status(), StatusCode::NOT_FOUND);
        }
        for worker in ["", "http://offline.invalid/"] {
            let result = app
                .clone()
                .oneshot(
                    AxumRequest::get(format!("/v1/dashboard/state?worker={worker}"))
                        .header(header::AUTHORIZATION, "Bearer master-key")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            let body: Value =
                serde_json::from_slice(&to_bytes(result.into_body(), 128 * 1024).await.unwrap())
                    .unwrap();
            assert_eq!(body["server"]["worker_count"], 1);
            assert_eq!(body["server"]["focused_worker"], Value::Null);
        }
        let load_res = app
            .clone()
            .oneshot(
                AxumRequest::post(format!(
                    "/v1/dashboard/worker/models/qwen4-unbound-35b-a3b-nvfp4/load?worker={origin}"
                ))
                .header(header::AUTHORIZATION, "Bearer master-key")
                .body(Body::empty())
                .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(load_res.status(), StatusCode::OK);

        // SSRF / path traversal on transfer path must be rejected cleanly
        let bad_transfer = app
            .clone()
            .oneshot(
                AxumRequest::get("/v1/dashboard/worker/transfer?path=/etc/passwd")
                    .header(header::AUTHORIZATION, "Bearer master-key")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bad_transfer.status(), StatusCode::BAD_REQUEST);

        // Unknown worker must be rejected cleanly
        let bad_worker = app
            .oneshot(
                AxumRequest::get("/v1/dashboard/worker/engines?worker=http://169.254.169.254/")
                    .header(header::AUTHORIZATION, "Bearer master-key")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bad_worker.status(), StatusCode::NOT_FOUND);

        task.abort();
    }
}
