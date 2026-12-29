use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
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
use crate::schema::{BenchmarkMetrics, BenchmarkResult};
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
const STORAGE_PATH: &str = "/v1/management/storage";
const LOGS_PATH: &str = "/v1/management/logs";

#[derive(Clone, Debug, Serialize)]
pub(crate) struct MasterLogEntry {
    /// Tells lines apart, so that a page can keep the ones it shows.
    pub(crate) id: u64,
    /// Unix time in milliseconds, for the reader's own clock.
    pub(crate) at: i64,
    pub(crate) level: String,
    pub(crate) target: String,
    pub(crate) message: String,
    /// The request this line is about.
    pub(crate) request_id: Option<u64>,
}

impl MasterLogEntry {
    fn new(level: &str, target: &str, message: String, request_id: Option<u64>) -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        Self {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            at: chrono::Utc::now().timestamp_millis(),
            level: level.to_owned(),
            target: target.to_owned(),
            message,
            request_id,
        }
    }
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
        let request = crate::telemetry::current_request_id();
        Self::push_entry(
            &self.0,
            MasterLogEntry::new(level, target, message.into(), request),
        );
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

/// The text of an event's fields.
#[derive(Default)]
struct LogVisitor(HashMap<&'static str, String>);

impl Visit for LogVisitor {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        let text = format!("{value:?}");
        self.0
            .insert(field.name(), text.trim_matches('"').to_owned());
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        self.0.insert(field.name(), value.to_owned());
    }
}

impl LogVisitor {
    fn text(&self, name: &str) -> &str {
        self.0.get(name).map_or("", String::as_str)
    }

    fn number(&self, name: &str) -> u64 {
        self.text(name).parse().unwrap_or(0)
    }

    /// What became of a request, once it has ended.
    fn outcome(&self) -> Option<(&'static str, String)> {
        let (model, endpoint) = (self.text("model"), self.text("endpoint"));
        // Until the model is known, a request carries its endpoint in that place.
        let named = !model.is_empty() && model != endpoint;
        let took = match self.number("latency_ms") {
            ms if ms < 1000 => format!("{ms} ms"),
            ms => format!("{:.1} s", ms as f64 / 1000.0),
        };
        match (self.text("phase"), self.number("status")) {
            ("succeeded", _) => {
                let who = if named { model } else { "The master" };
                let (read, wrote) = (
                    self.number("prompt_tokens"),
                    self.number("completion_tokens"),
                );
                let tokens = match (read, wrote) {
                    (0, 0) => String::new(),
                    (read, 0) => format!(", {read} tokens in"),
                    (0, wrote) => format!(", {wrote} tokens out"),
                    (read, wrote) => format!(", {read} tokens in and {wrote} out"),
                };
                Some((
                    "INFO",
                    format!("{who} answered {endpoint} in {took}{tokens}"),
                ))
            }
            ("failed", 499) => {
                let what = if named { model } else { "it" };
                Some((
                    "INFO",
                    format!("The client cancelled {endpoint} after {took}, before {what} finished"),
                ))
            }
            ("failed", status) => {
                let code = self.text("error_code");
                let why = if code.is_empty() {
                    self.text("error").to_owned()
                } else {
                    code.replace('_', " ")
                };
                let whom = if named {
                    format!(" for {model}")
                } else {
                    String::new()
                };
                let level = if status >= 500 { "ERROR" } else { "WARN" };
                Some((
                    level,
                    format!("{endpoint} failed{whom} after {took}: {why} (HTTP {status})"),
                ))
            }
            _ => None,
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
        let request = Some(visitor.number("request_id"))
            .filter(|&id| id > 0)
            .or_else(crate::telemetry::current_request_id);
        let level = match *meta.level() {
            Level::ERROR => "ERROR",
            Level::WARN => "WARN",
            Level::INFO => "INFO",
            Level::DEBUG => "DEBUG",
            Level::TRACE => "TRACE",
        };
        let (level, message) = if visitor.text("event") == "request_state" {
            // The activity page follows a running request; the log says how it ended.
            let Some(outcome) = visitor.outcome() else {
                return;
            };
            outcome
        } else if meta.target() == crate::telemetry::AUDIT_TARGET
            && visitor.number("request_id") > 0
        {
            // The end of the request says the same and more.
            return;
        } else {
            let mut message = visitor.text("message").to_owned();
            for (name, before) in [("model", ": "), ("detail", " — "), ("error", " — ")] {
                let text = visitor.text(name);
                if !text.is_empty() {
                    message.push_str(before);
                    message.push_str(text);
                }
            }
            (level, message)
        };
        let entry = MasterLogEntry::new(level, meta.target(), message, request);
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
        .route("/dashboard/model-icon/{*model}", get(model_icon))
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
        .route(
            "/v1/dashboard/worker/storage",
            get(worker_storage).delete(remove_storage),
        )
        .route("/v1/dashboard/monitor", get(monitor))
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

/// The dashboard shapes these with a CSS mask, which cannot send the API key.
/// A model without a family logo gets a plain hexagon.
async fn model_icon(Path(model): Path<String>) -> impl IntoResponse {
    const PLAIN: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#000" stroke-width="2" stroke-linejoin="round"><path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z"/></svg>"##;
    (
        [
            (header::CONTENT_TYPE, "image/svg+xml"),
            (header::CACHE_CONTROL, "public, max-age=3600"),
        ],
        crate::api::icons::svg(&model).unwrap_or(PLAIN),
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
    #[serde(default)]
    update: bool,
}

#[derive(Deserialize)]
struct WorkerCatalogResponse {
    #[serde(default)]
    blockers: BTreeMap<String, String>,
    #[serde(default)]
    unsupported: Vec<(String, String)>,
    catalog: String,
}

/// The parameter count, or the size a model states in its own name. Never a guess.
fn parameter_count(id: &str, name: &str, known: Option<u64>) -> Option<u64> {
    known.filter(|&count| count > 0).or_else(|| {
        let lower = format!("{id} {name}").to_lowercase();
        lower
            .split(|c: char| !c.is_alphanumeric() && c != '.')
            .find_map(|word| {
                [('b', 1e9), ('m', 1e6)].iter().find_map(|(unit, scale)| {
                    let count: f64 = word.strip_suffix(*unit)?.parse().ok()?;
                    Some((count * scale) as u64)
                })
            })
    })
}

/// What a model can do, in the order that matters most. It follows the declared
/// tasks; capabilities only tell apart models that share a task.
fn abilities(tasks: &[String], capabilities: &[String]) -> Vec<String> {
    // Some catalogs repeat the tasks among the capabilities.
    let says = |word: &str| {
        capabilities.iter().any(|capability| {
            !tasks.contains(capability) && capability.to_lowercase().contains(word)
        })
    };
    let mut list: Vec<String> = Vec::new();
    let mut add = |label: &str| {
        if !list.iter().any(|known| known == label) {
            list.push(label.to_owned());
        }
    };
    let chats = tasks.iter().any(|task| {
        task.ends_with("-to-text") && !matches!(task.as_str(), "audio-to-text" | "speech-to-text")
    });
    for task in tasks {
        let Some((input, output)) = task.rsplit_once("-to-") else {
            add(task);
            continue;
        };
        let takes = |kind: &str| input.split('-').any(|part| part == kind);
        match output {
            "text" if matches!(input, "audio" | "speech") => add("Transcription"),
            "text" => {
                if takes("text") {
                    add("Chat");
                }
                if takes("image") {
                    add("Vision");
                }
                if takes("video") {
                    add("Video input");
                }
                if takes("audio") {
                    add("Audio input");
                }
            }
            "image" if says("upscale") => add("Upscaling"),
            "image" if takes("image") => add("Image editing"),
            "image" => add("Image generation"),
            // A matting model returns the same video with its background removed.
            "video" if says("matting") => add("Background removal"),
            "video" if takes("video") => add("Video editing"),
            "video" if takes("image") => add("Image to video"),
            "video" => add("Video generation"),
            "audio" | "speech" if takes("audio") || takes("speech") => add("Voice chat"),
            "audio" | "speech" if says("music") => add("Music"),
            "audio" | "speech" => add("Speech"),
            "matting" => add("Background removal"),
            "mesh" => add("3D models"),
            "depth" => add("Depth"),
            // Several image models answer in the detection format without finding objects.
            "detection" if says("segmentation") => add("Segmentation"),
            "detection" if says("pose") => add("Keypoints"),
            "detection" if says("detect") || says("box") => add("Detection"),
            "detection" => add("Image analysis"),
            "segmentation" => add("Segmentation"),
            // Some models answer in the class format with angles instead of classes.
            "classification" if says("gaze") => add("Gaze"),
            "classification" if says("head pose") => add("Head pose"),
            "classification" => add("Classification"),
            "embedding" => add("Embeddings"),
            "ranking" => add("Reranking"),
            "moderation" => add("Moderation"),
            "intent" => add("Intents"),
            "decision" => add("Decisions"),
            "wakeword" => add("Wake word"),
            "diarization" => add("Speaker labels"),
            "vad" => add("Voice detection"),
            other => add(other),
        }
    }
    if chats && says("tool") {
        add("Tools");
    }
    if chats && (says("coding") || says("coder")) {
        add("Code");
    }
    list
}

/// Scores that say where they come from: a published source, or a run of our own.
fn traceable_scores(benchmarks: Option<&BenchmarkMetrics>) -> Vec<&BenchmarkResult> {
    benchmarks
        .into_iter()
        .flat_map(|metrics| &metrics.results)
        .filter(|result| {
            let measured_here = result
                .measured_by
                .as_deref()
                .is_some_and(|by| by.starts_with("local"));
            result.score.is_some()
                && result.measured_on.is_some()
                && (result.source_url.is_some() || measured_here)
        })
        .collect()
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

/// Reads the whole reply at once. The timeout also covers the body, so a caller that waits
/// for something else before reading it can lose a reply that arrived in time.
async fn read_worker_json<T: serde::de::DeserializeOwned>(
    master: &Master,
    target: &Url,
    api_key: &str,
    path: &str,
) -> std::result::Result<reqwest::Result<T>, Box<Response>> {
    let response = send_worker_request(master, target, api_key, Method::GET, path, None).await?;
    Ok(response.json().await)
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
    /// Whether it answered lately. A worker that left stays listed as offline.
    online: bool,
    /// Time since it last registered or answered.
    silent_ms: u64,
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
            read_worker_json::<WorkerCatalogResponse>(
                master,
                target,
                api_key,
                "/v1/management/catalog"
            ),
            read_worker_json::<Vec<Candidate>>(master, target, api_key, MODELS_CANDIDATES_PATH)
        );
        let mut inventory = Inventory::default();
        if let Ok(Ok(doc)) = catalog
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
            inventory.error = Some("Could not read this worker's model catalog.".to_owned());
        }
        if let Ok(Ok(list)) = candidates {
            inventory.candidates = list
                .into_iter()
                .map(|item| (item.id.clone(), item))
                .collect();
        } else {
            inventory.error = Some("Could not read what this worker can install.".to_owned());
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
    let lease = Duration::from_secs(crate::config::defaults().worker_lease_seconds.get());
    // Two heartbeats may be late before a worker counts as offline.
    let missed =
        Duration::from_secs(crate::config::defaults().worker_heartbeat_seconds.get()) * 5 / 2;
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
            let silent = lease.saturating_sub(worker.expires.saturating_duration_since(now));
            workers_snapshot.push(WorkerSummary {
                url: url_str,
                locality: locality_label(locality_rank(worker)),
                active_requests: worker.active.load(std::sync::atomic::Ordering::Relaxed),
                model_ids,
                warm_model_ids,
                loading_model_ids,
                capacity: worker.capacity.clone(),
                online: silent < missed,
                silent_ms: silent.as_millis() as u64,
            });
        }
        let seen = master
            .seen
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        for (url, last) in seen.iter().filter(|(url, _)| !pool.contains_key(*url)) {
            workers_snapshot.push(WorkerSummary {
                url: url.clone(),
                locality: last.locality,
                active_requests: 0,
                model_ids: Vec::new(),
                warm_model_ids: Vec::new(),
                loading_model_ids: Vec::new(),
                capacity: None,
                online: false,
                silent_ms: now.saturating_duration_since(last.at).as_millis() as u64,
            });
        }
        workers_snapshot.sort_by(|a, b| a.url.cmp(&b.url));
        // Only the initial snapshot may choose a default. An explicit empty or
        // expired selection leaves the dashboard in fleet-only mode.
        focused_target = match query.worker.as_deref() {
            None => workers_snapshot
                .iter()
                .find_map(|summary| pool.get(&summary.url)),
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

    // The chosen worker, even while it is offline, so the page can wait for it.
    let focused = match (&focused_target, query.worker.as_deref()) {
        (Some((url, ..)), _) => Some(url.to_string()),
        (None, Some(requested)) => Url::parse(requested)
            .ok()
            .map(|url| url.to_string())
            .filter(|url| workers_snapshot.iter().any(|worker| worker.url == *url)),
        (None, None) => workers_snapshot.first().map(|worker| worker.url.clone()),
    };
    let mut remote_models = Vec::new();
    let mut inventory = Arc::new(Inventory::default());
    let mut vram_used_bytes = None;
    let mut vram_total_bytes = None;
    let mut vram_free_bytes = None;
    let mut worker_error = None;
    let mut answered = None;
    if focused_target.is_none() && focused.is_some() {
        worker_error = Some("This worker is offline.".to_owned());
    }

    if let Some((target, api_key, cache)) = &focused_target {
        let models_fut = read_worker_json::<crate::types::ModelsResponse>(
            &master,
            target,
            api_key,
            "/v1/models",
        );
        let (models_res, snapshot) = tokio::join!(
            models_fut,
            cache.read(&master, target, api_key, query.refresh)
        );
        inventory = snapshot;
        worker_error = inventory.error.clone();
        match models_res {
            Ok(Ok(parsed)) => {
                answered = Some(true);
                vram_used_bytes = parsed.vram_used_bytes;
                vram_total_bytes = parsed.vram_total_bytes;
                vram_free_bytes = parsed.vram_free_bytes;
                remote_models = parsed.data;
            }
            Ok(Err(error)) => {
                answered = Some(true);
                tracing::warn!("Could not read the model list of {target}: {error}");
                worker_error = Some(
                    if error.is_decode() {
                        "This worker sent an unreadable model list."
                    } else {
                        "This worker's model list did not arrive in full."
                    }
                    .to_owned(),
                );
            }
            Err(reply)
                if matches!(
                    reply.status(),
                    StatusCode::BAD_GATEWAY | StatusCode::GATEWAY_TIMEOUT
                ) =>
            {
                answered = Some(false);
                worker_error = Some("This worker is not answering.".to_owned());
            }
            Err(reply) => {
                worker_error = Some(format!(
                    "This worker refused to list its models (HTTP {}).",
                    reply.status().as_u16()
                ));
            }
        }
    }
    // A reply just now says more than the last heartbeat.
    if let Some(online) = answered
        && let Some(worker) = workers_snapshot
            .iter_mut()
            .find(|worker| Some(&worker.url) == focused.as_ref())
    {
        worker.online = online;
        if online {
            worker.silent_ms = 0;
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
                "started_ms": (record.started_ms > 0).then_some(record.started_ms),
                "first_token_ms": record.first_token_ms,
                "cached_tokens": record.cached_tokens,
                "finish_reason": record.finish_reason,
                "error_code": record.error_code,
                "prompt_ms": record.timings.map(|t| t.prompt_ms),
                "prompt_tokens_per_second": record.timings.and_then(|t| t.prompt_tokens_per_second()),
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
                "worker_count": workers_snapshot.iter().filter(|worker| worker.online).count(),
                "focused_worker": focused,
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
            context_tokens: info.context_tokens,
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
        let engine_opt = (!item.engine.is_empty()).then_some(item.engine.as_str());
        let engine_display = engine_opt.map(crate::engine_inventory::display_name);
        rows.push(format_model_json(ModelRowArgs {
            id: &item.id,
            name: &item.name,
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
            context_tokens: None,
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
    context_tokens: Option<usize>,
    installed: bool,
    download_bytes: Option<u64>,
    requires_live_session: bool,
    candidate: Option<&'a Candidate>,
    stats: Option<&'a crate::telemetry::ModelTelemetryStats>,
    warm_on: Option<&'a Vec<String>>,
    available_on: Option<&'a Vec<String>>,
}

fn format_model_json(args: ModelRowArgs<'_>) -> Value {
    let avg_tps = args
        .stats
        .filter(|s| s.tps_n > 0)
        .map(|s| s.tps_sum / s.tps_n as f64);

    json!({
        "id": args.id,
        "name": args.name,
        "provider": args.provider,
        "engine": args.engine,
        "engine_display": args.engine_display,
        "locality": args.locality,
        "capabilities": args.capabilities,
        "tasks": args.tasks,
        "abilities": abilities(args.tasks, args.capabilities),
        "params": parameter_count(args.id, args.name, args.total_params),
        "scores": traceable_scores(args.benchmarks),
        "resident": args.resident,
        "loading": args.loading,
        "load_ms": args.load_ms,
        "vram_mb_estimate": args.vram_mb_estimate,
        "context_tokens": args.context_tokens,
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
            "update": c.update,
            "locked": c.locked,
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
    let workers: Vec<_> = master
        .workers
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .values()
        .map(|worker| (worker.url.clone(), worker.api_key.clone()))
        .collect();
    let mut failed = Vec::new();
    for (target, api_key) in &workers {
        let reply = send_worker_request(&master, target, api_key, Method::DELETE, LOGS_PATH, None);
        if reply.await.is_err() {
            failed.push(host(target));
        }
    }
    master.logs.clear();
    if !failed.is_empty() {
        let message = format!(
            "The log files on {} could not be cleared. Update that worker or check that it answers.",
            failed.join(", ")
        );
        master.logs.push("WARN", "dashboard", message.clone());
        return api_error(StatusCode::BAD_GATEWAY, "worker_logs_kept", &message);
    }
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
                "reason": item["unavailable_reason"].as_str(),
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
        STORAGE_PATH,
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

#[derive(Deserialize)]
struct RemoveStorageBody {
    path: String,
    bytes: u64,
}

/// Deletes files that no model needs. The worker checks that itself.
async fn remove_storage(
    State(master): State<Arc<Master>>,
    headers: HeaderMap,
    Query(query): Query<WorkerQuery>,
    Json(body): Json<RemoveStorageBody>,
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
    let payload = json!({ "path": body.path, "bytes": body.bytes });
    let reply = send_worker_request(
        &master,
        &target,
        &api_key,
        Method::DELETE,
        STORAGE_PATH,
        Some(&payload),
    );
    match reply.await {
        Ok(_) => {
            master.logs.push(
                "INFO",
                "dashboard",
                format!("Deleted {} on {}", body.path, host(&target)),
            );
            Json(json!({ "note": "Deleted" })).into_response()
        }
        Err(error) => {
            let (response, reason) = explained(*error).await;
            master.logs.push(
                "WARN",
                "dashboard",
                format!(
                    "{} could not be deleted on {}: {reason}",
                    body.path,
                    host(&target)
                ),
            );
            response
        }
    }
}

#[derive(Deserialize)]
struct MonitorQuery {
    worker: Option<String>,
    #[serde(default)]
    after: i64,
}

/// Tokens written per second on this master, with the hardware readings of one worker.
async fn monitor(
    State(master): State<Arc<Master>>,
    headers: HeaderMap,
    Query(query): Query<MonitorQuery>,
) -> Response {
    if !has_key(&headers, &master.api_key) {
        return unauthorized();
    }
    let path = format!("/v1/management/resources?after={}", query.after);
    let (mut resources, mut error) = (None, None);
    if let Some((target, api_key)) = resolve_worker(&master, query.worker.as_deref()) {
        match send_worker_request(&master, &target, &api_key, Method::GET, &path, None).await {
            Ok(reply) => match reply.json::<crate::resources::Report>().await {
                Ok(report) => resources = Some(report),
                Err(_) => error = Some("The worker sent unreadable hardware data."),
            },
            Err(reply) if reply.status() == StatusCode::NOT_FOUND => {
                error = Some("Update this worker to see its hardware.");
            }
            Err(_) => error = Some("This worker is not answering."),
        }
    }
    (
        [(header::CACHE_CONTROL, "no-store")],
        Json(json!({
            "now": chrono::Utc::now().timestamp_millis(),
            "output": master.request_history.output(),
            "resources": resources,
            "error": error,
        })),
    )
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
    let mut payload = json!({
        "id": body.id,
        "revision": body.revision,
        "manifest": body.manifest,
    });
    // Workers from before updates refuse a field they do not know.
    if body.update {
        payload["update"] = json!(true);
    }
    let doing = if body.update {
        "Updating"
    } else {
        "Installing"
    };
    master.logs.push(
        "INFO",
        "dashboard",
        format!("{doing} {} on {}", body.id, host(&target)),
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

/// A worker's address without the parts every address has.
pub(super) fn host(url: &Url) -> &str {
    url.as_str()
        .trim_start_matches("http://")
        .trim_start_matches("https://")
        .trim_end_matches('/')
}

/// An error response, and the reason it gives.
async fn explained(response: Response) -> (Response, String) {
    let (parts, body) = response.into_parts();
    let body = axum::body::to_bytes(body, 64 * 1024)
        .await
        .unwrap_or_default();
    let reason = serde_json::from_slice::<Value>(&body)
        .ok()
        .and_then(|value| Some(value.pointer("/error/message")?.as_str()?.to_owned()))
        .unwrap_or_else(|| format!("HTTP {}", parts.status.as_u16()));
    (Response::from_parts(parts, body.into()), reason)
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
            // The next heartbeat says the same, but only seconds later.
            let mut pool = master
                .workers
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            let models = pool
                .values_mut()
                .filter(|worker| worker.url == target)
                .flat_map(|worker| &mut worker.models);
            for model in models.filter(|model| model.id == id) {
                model.resident = Some(load);
            }
            drop(pool);
            let note = format!("{id} {action_word}");
            master
                .logs
                .push("INFO", "dashboard", format!("{note} on {}", host(&target)));
            Json(json!({ "note": note })).into_response()
        }
        Err(e) => {
            let (response, reason) = explained(*e).await;
            master.logs.push(
                "WARN",
                "dashboard",
                format!(
                    "{id} could not be {action_word} on {}: {reason}",
                    host(&target)
                ),
            );
            response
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
        .push("INFO", "dashboard", format!("{note} on {}", host(&target)));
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
        master
            .logs
            .push("INFO", "dashboard", format!("{name}: {note}"));
        Json(json!({ "available": available, "detail": detail, "note": note })).into_response()
    } else {
        master.logs.push(
            "INFO",
            "dashboard",
            format!("Engine {name} {action} started on {}", host(&target)),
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
        .push("INFO", "dashboard", format!("{note} on {}", host(&target)));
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
            private_workers: Default::default(),
            proxy: ProxyService::new(&cloud),
            cloud,
            client: reqwest::Client::new(),
            workers: Mutex::new(HashMap::new()),
            seen: Mutex::default(),
            next: AtomicUsize::new(0),
            request_history: RequestHistory::default(),
            traces: TraceHistory::default(),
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
            "Speed and requests cover everything this master serves",
            "Everything this master can run",
            "Files the models use on disk",
            "API activity",
            "3D inspector",
        ] {
            assert!(
                bundle.contains(feature),
                "missing dashboard feature {feature}"
            );
        }
        for (model, mark) in [
            ("qwen3.5-4b", "<title>Qwen</title>"),
            ("unsloth%2FQwen3.8-27B", "<title>Qwen</title>"),
            ("apodex-1.1-mini", "M12 3l8 4.5"),
        ] {
            let path = format!("/dashboard/model-icon/{model}");
            let res = app
                .clone()
                .oneshot(AxumRequest::get(path).body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(res.status(), StatusCode::OK);
            assert_eq!(res.headers()[header::CONTENT_TYPE], "image/svg+xml");
            let body = axum::body::to_bytes(res.into_body(), 8192).await.unwrap();
            assert!(String::from_utf8_lossy(&body).contains(mark), "{model}");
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

    #[test]
    fn log_lines_say_what_happened_and_to_which_request() {
        use tracing_subscriber::layer::SubscriberExt;
        let logs = LogHistory::default();
        logs.register_global();
        let state = |id: u64, phase: &str, model: &str, status: u64, ms: u64, code: &str| {
            tracing::info!(target: "audit", event = "request_state", request_id = id, phase,
                endpoint = %"/v1/log-test", model = %model, status, latency_ms = ms,
                prompt_tokens = 12_u64, completion_tokens = 34_u64, error = "Not Found",
                error_code = code, "Request state changed");
        };
        tracing::subscriber::with_default(
            tracing_subscriber::registry().with(DashboardLogLayer),
            || {
                state(1, "incoming", "/v1/log-test", 0, 0, "");
                state(1, "processing", "small", 0, 0, "");
                tracing::warn!(target: "audit", event = "failed", request_id = 1_u64, "Request failed");
                state(1, "succeeded", "small", 200, 2140, "");
                state(2, "failed", "small", 404, 3, "model_not_found");
                state(3, "failed", "/v1/log-test", 502, 3, "");
                state(4, "failed", "small", 499, 900, "");
                tracing::info!(target: "log-test", model = %"small", detail = %"8 GB", "Loaded");
            },
        );
        let lines: Vec<_> = logs
            .snapshot()
            .into_iter()
            .filter(|line| line.message.contains("log-test") || line.target == "log-test")
            .collect();
        let shown: Vec<_> = lines
            .iter()
            .map(|line| (line.level.as_str(), line.request_id, line.message.as_str()))
            .collect();
        assert_eq!(
            shown,
            [
                (
                    "INFO",
                    Some(1),
                    "small answered /v1/log-test in 2.1 s, 12 tokens in and 34 out"
                ),
                (
                    "WARN",
                    Some(2),
                    "/v1/log-test failed for small after 3 ms: model not found (HTTP 404)"
                ),
                (
                    "ERROR",
                    Some(3),
                    "/v1/log-test failed after 3 ms: Not Found (HTTP 502)"
                ),
                (
                    "INFO",
                    Some(4),
                    "The client cancelled /v1/log-test after 900 ms, before small finished"
                ),
                ("INFO", None, "Loaded: small — 8 GB"),
            ]
        );
        assert!(lines.windows(2).all(|pair| pair[0].id < pair[1].id));
    }

    #[test]
    fn abilities_follow_the_declared_tasks() {
        let of = |tasks: &[&str], capabilities: &[&str]| {
            let owned = |list: &[&str]| list.iter().map(ToString::to_string).collect::<Vec<_>>();
            abilities(&owned(tasks), &owned(capabilities)).join(", ")
        };
        for (tasks, capabilities, expected) in [
            (&["text-to-text"][..], &["Chat"][..], "Chat"),
            (
                &["text-to-text", "text-image-to-text", "text-video-to-text"],
                &["Tool Call", "Agentic Coding"],
                "Chat, Vision, Video input, Tools, Code",
            ),
            // Its capability names code, but it only returns vectors.
            (&["text-to-embedding"], &["Code Retrieval"], "Embeddings"),
            (&["text-to-ranking"], &["Reranking"], "Reranking"),
            (&["text-to-audio"], &["Music Generation"], "Music"),
            (&["text-to-audio"], &["Speech Generation"], "Speech"),
            (&["audio-to-text"], &["Multilingual"], "Transcription"),
            (&["image-to-image"], &["Image Upscale"], "Upscaling"),
            (
                &["text-to-image", "text-image-to-image", "image-to-image"],
                &[],
                "Image generation, Image editing",
            ),
            (
                &["image-to-matting", "video-to-video"],
                &["Portrait Matting"],
                "Background removal",
            ),
            (
                &["text-to-video", "text-image-to-video"],
                &["Video Generation"],
                "Video generation, Image to video",
            ),
            (&["image-to-mesh"], &[], "3D models"),
            (&["image-to-classification"], &["Vision"], "Classification"),
            (
                &["image-to-classification"],
                &["Vision", "Gaze Estimation"],
                "Gaze",
            ),
            (
                &["image-to-classification"],
                &["Vision", "Head Pose Estimation"],
                "Head pose",
            ),
            (
                &["image-to-detection"],
                &["Object Detection", "image-to-detection"],
                "Detection",
            ),
            (
                &["image-to-detection"],
                &["Instance Segmentation"],
                "Segmentation",
            ),
            (&["image-to-detection"], &["Pose Estimation"], "Keypoints"),
            (
                &["image-to-detection"],
                &["Vision", "image-to-detection"],
                "Image analysis",
            ),
            (&[], &["Vision"], ""),
        ] {
            assert_eq!(of(tasks, capabilities), expected, "{tasks:?}");
        }
    }

    #[test]
    fn sizes_and_scores_are_never_made_up() {
        assert_eq!(parameter_count("a-7b", "", Some(9)), Some(9));
        assert_eq!(
            parameter_count("kokoro-82m-q8-0", "", None),
            Some(82_000_000)
        );
        assert_eq!(parameter_count("qwen3.5-0.8b", "", None), Some(800_000_000));
        for id in ["gemini-4-carbon", "dinov2-giant", "yolo26x"] {
            assert_eq!(parameter_count(id, "", None), None, "{id}");
        }
        let metrics: BenchmarkMetrics = serde_json::from_value(json!({
            "index_name": "Headline", "score": 99.0,
            "results": [
                {"domain": "a", "benchmark": "Published", "score": 1.0, "measured_by": "vendor",
                 "measured_on": "2026-11-21", "source_url": "https://example.com"},
                {"domain": "b", "benchmark": "Measured here", "score": 2.0,
                 "measured_by": "local-promptfoo", "measured_on": "2026-11-21"},
                {"domain": "c", "benchmark": "Unsourced", "score": 3.0},
                {"domain": "d", "benchmark": "Unscored", "score": null}
            ]
        }))
        .unwrap();
        let kept: Vec<_> = traceable_scores(Some(&metrics))
            .iter()
            .map(|result| result.benchmark.as_str())
            .collect();
        assert_eq!(kept, ["Published", "Measured here"]);
        assert!(traceable_scores(None).is_empty());
    }

    #[tokio::test]
    async fn stopped_workers_stay_listed_as_offline() {
        // A port that was just free, so nothing answers on it.
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let origin = format!("http://127.0.0.1:{port}/");
        let master = test_master();
        let app = crate::master::router(master.clone());
        let registered = app
            .clone()
            .oneshot(
                AxumRequest::post(crate::routing::REGISTRATION_PATH)
                    .header(header::AUTHORIZATION, "Bearer reg-key")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({"url": origin, "api_key": "worker-key", "models": [{
                            "id": "silent-model", "object": "model", "created": 0,
                            "owned_by": "test", "permission": [], "root": "silent-model"
                        }]})
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(registered.status(), StatusCode::NO_CONTENT);
        let state = |query: String| {
            let app = app.clone();
            async move {
                let reply = app
                    .oneshot(
                        AxumRequest::get(format!("/v1/dashboard/state{query}"))
                            .header(header::AUTHORIZATION, "Bearer master-key")
                            .body(Body::empty())
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                let body = to_bytes(reply.into_body(), 128 * 1024).await.unwrap();
                serde_json::from_slice::<Value>(&body).unwrap()
            }
        };

        // Still registered, but it does not answer.
        let body = state(String::new()).await;
        assert_eq!(body["server"]["focused_worker"], origin.as_str());
        assert_eq!(
            body["server"]["worker_error"],
            "This worker is not answering."
        );
        assert_eq!(body["workers"][0]["online"], false);
        assert_eq!(body["workers"][0]["model_ids"][0], "silent-model");

        // Dropped from routing. It stays listed and chosen until it returns.
        master.workers.lock().unwrap().clear();
        for query in [String::new(), format!("?worker={origin}")] {
            let body = state(query).await;
            assert_eq!(body["server"]["worker_count"], 0);
            assert_eq!(body["server"]["focused_worker"], origin.as_str());
            assert_eq!(body["server"]["worker_error"], "This worker is offline.");
            assert_eq!(body["workers"][0]["url"], origin.as_str());
            assert_eq!(body["workers"][0]["online"], false);
            assert_eq!(body["workers"][0]["locality"], "local");
        }
        let body = state("?worker=http://never.invalid/".into()).await;
        assert!(body["server"]["focused_worker"].is_null());
        assert!(body["server"]["worker_error"].is_null());
    }

    #[tokio::test]
    async fn a_slow_inventory_does_not_spoil_the_model_list() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin = Url::parse(&format!("http://{}/", listener.local_addr().unwrap())).unwrap();
        let stub = Router::new().fallback(any(|req: AxumRequest| async move {
            match req.uri().path() {
                "/v1/models" => Json(json!({
                    "object": "list",
                    "data": [crate::types::ModelInfo::new("ready-model")],
                    "vram_total_bytes": 24_000_000_000u64
                })),
                "/v1/management/catalog" => Json(json!({
                    "revision": "rev1",
                    "catalog": r#"{"schema_version":3,"models":[]}"#
                })),
                _ => Json(json!([])),
            }
        }));
        tokio::spawn(async move { axum::serve(listener, stub).await.unwrap() });
        let master = test_master();
        let inventory = InventoryCache::default();
        master.workers.lock().unwrap().insert(
            origin.to_string(),
            crate::master::Worker {
                instance: None,
                inventory: inventory.clone(),
                url: origin.clone(),
                api_key: "worker-key".into(),
                models: vec![crate::types::ModelInfo::new("ready-model")],
                blocked: Default::default(),
                capacity: None,
                active: Arc::default(),
                dispatched: HashMap::new(),
                expires: Instant::now() + Duration::from_secs(60),
            },
        );
        // Another reader holds the inventory for longer than a worker may take to answer.
        let held = inventory.0.clone().lock_owned().await;
        let limit = crate::config::defaults()
            .dashboard_fetch_timeout_seconds
            .get();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs(limit) + Duration::from_millis(500)).await;
            drop(held);
        });
        let response = crate::master::router(master)
            .oneshot(
                AxumRequest::get("/v1/dashboard/state")
                    .header(header::AUTHORIZATION, "Bearer master-key")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let body: Value =
            serde_json::from_slice(&to_bytes(response.into_body(), 1 << 20).await.unwrap())
                .unwrap();
        assert!(
            body["server"]["worker_error"].is_null(),
            "{}",
            body["server"]
        );
        assert!(body.to_string().contains("24000000000"));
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
                    }, {
                        "name": "trellis-cpp",
                        "installed": false,
                        "unavailable_reason": "Only for Windows on x64"
                    }]
                })),
                (Method::GET, "/v1/management/storage") => Json(json!([
                    [{"label": "qwen/unbound", "bytes": 4096, "children": []}],
                    0
                ])),
                (Method::DELETE, STORAGE_PATH) => {
                    let body = to_bytes(req.into_body(), 1024).await.unwrap();
                    let body: Value = serde_json::from_slice(&body).unwrap();
                    assert_eq!(body, json!({ "path": "/models/old", "bytes": 4096 }));
                    Json(Value::Null)
                }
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
                blocked: Default::default(),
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
        assert_eq!(body["workers"][0]["online"], true);
        assert_eq!(body["workers"][0]["silent_ms"], 0);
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
        assert!(eng_json["engines"][0]["reason"].is_null());
        assert_eq!(eng_json["engines"][1]["reason"], "Only for Windows on x64");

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
        // A worker from before files were judged offers nothing to delete.
        let sto_json: Value =
            serde_json::from_slice(&to_bytes(sto_res.into_body(), 16 * 1024).await.unwrap())
                .unwrap();
        assert_eq!(sto_json["entries"][0]["removable"], false);
        assert!(sto_json["entries"][0].get("usage").is_none());
        for (suffix, expected) in [
            (String::new(), StatusCode::NOT_FOUND),
            (format!("?worker={origin}"), StatusCode::OK),
        ] {
            let result = app
                .clone()
                .oneshot(
                    AxumRequest::delete(format!("/v1/dashboard/worker/storage{suffix}"))
                        .header(header::AUTHORIZATION, "Bearer master-key")
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(r#"{"path":"/models/old","bytes":4096}"#))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(result.status(), expected);
        }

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
