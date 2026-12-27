use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use axum::body::{Body, Bytes, to_bytes};
use axum::extract::{DefaultBodyLimit, FromRequest, Multipart, Path, Request, State};
use axum::http::{Extensions, HeaderMap, Method, StatusCode, Uri, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{any, get, post};
use axum::{Json, Router};
use reqwest::Url;
use serde_json::json;
use tokio_stream::StreamExt;

use crate::config::{ModelRegistry, defaults};
use crate::proxy::ProxyService;
use crate::routing::{REGISTRATION_KEY, REGISTRATION_PATH, Registration, WorkerCapacity, endpoint};
use crate::telemetry::{
    RELAY_HEADER, RELAY_METRICS_HEADER, RELAY_TIMINGS_HEADER, RequestHistory, TraceHistory,
};
use crate::types::{ApiError, ErrorResponse, ModelInfo};

mod live;
mod pool;
mod resolve;
mod route;
mod session;
pub mod web;

struct Worker {
    inventory: web::InventoryCache,
    instance: Option<String>,
    url: Url,
    api_key: String,
    models: Vec<ModelInfo>,
    /// Configured on the worker but not loadable there, with the reason.
    blocked: BTreeMap<String, String>,
    #[cfg_attr(not(feature = "master"), allow(dead_code))]
    capacity: Option<WorkerCapacity>,
    active: Arc<AtomicUsize>,
    dispatched: HashMap<String, Instant>,
    expires: Instant,
}

struct Master {
    api_key: String,
    registration_key: Option<String>,
    /// Origins of the workers the owner approved for sensitive requests.
    private_workers: HashSet<String>,
    cloud: ModelRegistry,
    proxy: ProxyService,
    client: reqwest::Client,
    workers: Mutex<HashMap<String, Worker>>,
    /// When each worker last registered, kept after it leaves so the dashboard can say so.
    seen: Mutex<BTreeMap<String, Seen>>,
    next: AtomicUsize,
    request_history: RequestHistory,
    traces: TraceHistory,
    pub(crate) logs: web::LogHistory,
}

#[derive(Clone, Copy)]
#[cfg_attr(not(feature = "master"), allow(dead_code))]
struct Seen {
    at: Instant,
    locality: &'static str,
}

/// A worker that left longer ago than this is no longer mentioned.
const FORGET_WORKER: Duration = Duration::from_secs(24 * 60 * 60);

struct Relay {
    url: Url,
    api_key: String,
    active: Arc<AtomicUsize>,
}

impl Drop for Relay {
    fn drop(&mut self) {
        self.active.fetch_sub(1, Ordering::Relaxed);
    }
}

pub async fn serve(
    cloud: ModelRegistry,
    listener: tokio::net::TcpListener,
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
) -> Result<()> {
    let registration_key = std::env::var(REGISTRATION_KEY)
        .ok()
        .filter(|key| !key.trim().is_empty());
    let state = create_master(cloud, registration_key)?;
    let app = pool::attach(router(state.clone()), &state.api_key)?;
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown)
        .await?;
    Ok(())
}

pub async fn serve_embedded(
    cloud: ModelRegistry,
    registration_key: Option<String>,
    listener: tokio::net::TcpListener,
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
) -> Result<()> {
    let state = create_master(cloud, registration_key)?;
    axum::serve(listener, router(state))
        .with_graceful_shutdown(shutdown)
        .await?;
    Ok(())
}

fn create_master(cloud: ModelRegistry, registration_key: Option<String>) -> Result<Arc<Master>> {
    ensure!(
        cloud.models.iter().all(|model| !model.is_local()),
        "Master accepts remote models only"
    );
    let api_key = cloud
        .server
        .effective_api_key()
        .ok_or_else(|| anyhow::anyhow!("Master requires RUNE_API_KEY or server.api_key"))?;
    ensure!(
        registration_key
            .as_ref()
            .is_none_or(|key| !key.trim().is_empty() && key != &api_key),
        "Use separate, non-empty master client and worker registration keys"
    );
    let private_workers = private_workers(&cloud)?;
    let logs = web::LogHistory::default();
    logs.register_global();
    Ok(Arc::new(Master {
        api_key,
        registration_key,
        private_workers,
        proxy: ProxyService::new(&cloud),
        cloud,
        client: reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .no_proxy()
            .connect_timeout(Duration::from_secs(
                defaults().registry.connect_timeout_seconds,
            ))
            .build()?,
        workers: Mutex::new(HashMap::new()),
        seen: Mutex::default(),
        next: AtomicUsize::new(0),
        request_history: RequestHistory::default(),
        traces: TraceHistory::default(),
        logs,
    }))
}

/// `server.private_workers`, or `RUNE_PRIVATE_WORKERS` (comma-separated) without it.
fn private_workers(config: &ModelRegistry) -> Result<HashSet<String>> {
    let mut listed = config.server.private_workers.clone();
    if listed.is_empty()
        && let Ok(value) = std::env::var("RUNE_PRIVATE_WORKERS")
    {
        listed = value.split(',').map(str::to_owned).collect();
    }
    listed
        .iter()
        .map(|entry| entry.trim())
        .filter(|entry| !entry.is_empty())
        .map(|entry| {
            Url::parse(entry)
                .ok()
                .filter(|url| matches!(url.scheme(), "http" | "https") && url.has_host())
                .map(|url| url.origin().ascii_serialization())
                .with_context(|| format!("Private worker '{entry}' must be an http(s) URL"))
        })
        .collect()
}

impl Master {
    fn is_private(&self, worker: &Url) -> bool {
        self.private_workers
            .contains(&worker.origin().ascii_serialization())
    }
}

fn router(state: Arc<Master>) -> Router {
    Router::new()
        .route(
            "/health",
            get(|| async { Json(json!({"status":"ok","mode":"master"})) }),
        )
        .route(REGISTRATION_PATH, post(register).delete(deregister))
        .route("/v1/workers", get(workers))
        .route("/v1/telemetry", get(telemetry))
        .route("/v1/telemetry/{id}/trace", get(request_trace))
        .route("/v1/capabilities", get(capabilities))
        .route("/v1/models", get(models))
        .route("/v1/models/{*id}", get(model))
        .route("/v1/routes/resolve", post(resolve::handler))
        .route("/v1/live/sessions", get(live::upgrade))
        .route("/v1/{*operation}", any(inference))
        .merge(web::router(state.clone()))
        .layer(axum::middleware::from_fn_with_state(
            state.clone(),
            track_requests,
        ))
        .layer(DefaultBodyLimit::max(defaults().relay_max_body_bytes.get()))
        .layer(tower_http::cors::CorsLayer::permissive())
        .nest("/dashboard/api", session::router(state.clone()))
        .with_state(state)
}

async fn track_requests(
    State(master): State<Arc<Master>>,
    mut request: Request,
    next: axum::middleware::Next,
) -> Response {
    if request
        .uri()
        .path()
        .strip_prefix("/v1/")
        .is_some_and(worker_operation)
        && has_key(request.headers(), &master.api_key)
    {
        request
            .extensions_mut()
            .insert(master.request_history.clone());
        request.extensions_mut().insert(master.traces.clone());
        return crate::telemetry::request_lifecycle(request, next).await;
    }
    next.run(request).await
}

async fn request_trace(
    State(master): State<Arc<Master>>,
    Path(id): Path<u64>,
    headers: HeaderMap,
) -> Response {
    if !has_key(&headers, &master.api_key) {
        return unauthorized();
    }
    match master.traces.view(id) {
        Some(trace) => ([(header::CACHE_CONTROL, "no-store")], Json(trace)).into_response(),
        None => api_error(
            StatusCode::NOT_FOUND,
            "trace_unavailable",
            "The prompt and reply of this request are no longer kept. Only the latest ones are.",
        ),
    }
}

async fn telemetry(State(master): State<Arc<Master>>, headers: HeaderMap) -> Response {
    if !has_key(&headers, &master.api_key) {
        return unauthorized();
    }
    let data: Vec<_> = master
        .request_history
        .snapshot()
        .into_iter()
        .map(|record| {
            let phase = if record.status == 499 {
                "cancelled"
            } else {
                match record.phase {
                    crate::telemetry::RequestPhase::Incoming
                    | crate::telemetry::RequestPhase::Processing => "in_flight",
                    crate::telemetry::RequestPhase::Succeeded => "completed",
                    crate::telemetry::RequestPhase::Failed => "failed",
                }
            };
            json!({
                "id": record.id,
                "endpoint": record.endpoint,
                "model": (record.model != record.endpoint).then_some(&record.model),
                "phase": phase,
                "started_at": record.ts,
                "started_ms": (record.started_ms > 0).then_some(record.started_ms),
                "first_token_ms": record.first_token_ms,
                "cached_tokens": record.cached_tokens,
                "status": (record.status != 0).then_some(record.status),
                "latency_ms": record.phase.is_finished().then_some(record.latency_ms),
                "prompt_tokens": (record.prompt_tokens > 0).then_some(record.prompt_tokens),
                "completion_tokens": (record.completion_tokens > 0).then_some(record.completion_tokens),
                "generation_ms": (record.decode_ms() > 0).then_some(record.decode_ms()),
                "tokens_per_second": record.tokens_per_second(),
                // Only POST requests are tracked.
                "method": "POST",
                "finish_reason": record.finish_reason,
                "error_code": record.error_code,
                "decode_measured": record.decode_measured(),
                "prompt_ms": record.timings.map(|t| t.prompt_ms).filter(|ms| *ms > 0),
                "prompt_tokens_per_second":
                    record.timings.and_then(|t| t.prompt_tokens_per_second()),
            })
        })
        .collect();
    (
        [(header::CACHE_CONTROL, "no-store")],
        Json(json!({"data": data, "limit": RequestHistory::LIMIT})),
    )
        .into_response()
}

fn api_error(status: StatusCode, code: &str, message: &str) -> Response {
    (
        status,
        Json(ErrorResponse {
            error: ApiError::new(message).with_code(code),
        }),
    )
        .into_response()
}

fn has_key(headers: &HeaderMap, expected: &str) -> bool {
    headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .is_some_and(|key| key == expected)
        || headers.get("x-api-key").and_then(|v| v.to_str().ok()) == Some(expected)
}

fn unauthorized() -> Response {
    api_error(
        StatusCode::UNAUTHORIZED,
        "invalid_api_key",
        "An authorized API key is required",
    )
}

fn remove_expired(workers: &mut HashMap<String, Worker>) {
    let now = Instant::now();
    workers.retain(|_, worker| worker.expires > now);
}

async fn deregister(
    State(master): State<Arc<Master>>,
    headers: HeaderMap,
    request: Request,
) -> Response {
    if !master
        .registration_key
        .as_ref()
        .is_some_and(|key| has_key(&headers, key))
    {
        return unauthorized();
    }
    let Some(instance) = headers
        .get(crate::routing::INSTANCE_HEADER)
        .and_then(|v| v.to_str().ok())
        .filter(|id| !id.is_empty())
    else {
        return api_error(
            StatusCode::BAD_REQUEST,
            "missing_instance",
            "Worker instance required",
        );
    };
    let Ok(Json(body)) = Json::<crate::routing::Departure>::from_request(request, &()).await else {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_departure",
            "Worker URL required",
        );
    };
    let Ok(url) = endpoint(&body.url) else {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_worker_url",
            "Invalid worker URL",
        );
    };
    let mut workers = master.workers.lock().unwrap_or_else(|e| e.into_inner());
    if workers
        .get(url.as_str())
        .is_some_and(|w| w.instance.as_deref() == Some(instance))
    {
        workers.remove(url.as_str());
        master.logs.push(
            "INFO",
            "master::workers",
            format!("Worker {} signed off", web::host(&url)),
        );
    }
    StatusCode::NO_CONTENT.into_response()
}

async fn register(
    State(master): State<Arc<Master>>,
    headers: HeaderMap,
    request: Request,
) -> Response {
    if !master
        .registration_key
        .as_ref()
        .is_some_and(|key| has_key(&headers, key))
    {
        return unauthorized();
    }
    let Ok(Json(mut registration)) = Json::<Registration>::from_request(request, &()).await else {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_registration",
            "Invalid worker registration",
        );
    };
    let Ok(url) = endpoint(&registration.url) else {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_worker_url",
            "Use an absolute worker HTTP(S) origin",
        );
    };
    if registration.api_key.trim().is_empty()
        || registration
            .models
            .iter()
            .any(|model| model.id.trim().is_empty())
    {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_registration",
            "Worker API key and model IDs must be nonempty",
        );
    }
    // Blocked models are remembered but never listed or scheduled.
    let (models, blocked): (Vec<_>, Vec<_>) = std::mem::take(&mut registration.models)
        .into_iter()
        .partition(|model| model.installed != Some(false));
    registration.models = models;
    let blocked: BTreeMap<_, _> = blocked
        .into_iter()
        .map(|model| {
            let reason = model.blocker.unwrap_or_else(|| "Not installed".into());
            (model.id, reason)
        })
        .collect();
    if registration
        .models
        .iter()
        .any(|model| master.cloud.models.iter().any(|cloud| cloud.id == model.id))
    {
        return api_error(
            StatusCode::CONFLICT,
            "model_id_collision",
            "A worker model ID conflicts with a configured cloud model",
        );
    }
    let mut workers = master
        .workers
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    remove_expired(&mut workers);
    let id = url.to_string();
    let now = Instant::now();
    let prev_summary = workers.get(&id).map(|w| {
        let warm: Vec<&str> = w
            .models
            .iter()
            .filter(|m| m.resident == Some(true))
            .map(|m| m.id.as_str())
            .collect();
        (w.models.len(), warm.join(","))
    });
    let next_warm: String = registration
        .models
        .iter()
        .filter(|m| m.resident == Some(true))
        .map(|m| m.id.as_str())
        .collect::<Vec<_>>()
        .join(",");
    let next_summary = (registration.models.len(), next_warm.clone());
    if prev_summary.as_ref() != Some(&next_summary) {
        let loaded = if next_warm.is_empty() {
            "none loaded".to_owned()
        } else {
            format!("loaded: {}", next_warm.replace(',', ", "))
        };
        let msg = format!(
            "Worker {} offers {} models, {loaded}",
            web::host(&url),
            registration.models.len()
        );
        master.logs.push("INFO", "master::workers", msg);
    }
    let instance = headers
        .get(crate::routing::INSTANCE_HEADER)
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let inventory = workers
        .get(&id)
        .filter(|w| {
            w.instance == instance
                && w.api_key == registration.api_key
                && w.models
                    .iter()
                    .map(|m| &m.id)
                    .eq(registration.models.iter().map(|m| &m.id))
        })
        .map(|w| w.inventory.clone())
        .unwrap_or_default();
    let (active, mut dispatched) = workers
        .get(&id)
        .filter(|worker| worker.instance == instance)
        .map(|worker| (worker.active.clone(), worker.dispatched.clone()))
        .unwrap_or_default();
    dispatched.retain(|model_id, ts| {
        now.duration_since(*ts) < Duration::from_secs(10)
            && !registration.models.iter().any(|m| {
                m.id == *model_id
                    && (m.resident == Some(true) || m.status.as_deref() == Some("loading"))
            })
    });
    let worker = Worker {
        instance,
        inventory,
        url,
        api_key: registration.api_key,
        models: registration.models,
        blocked,
        capacity: registration.capacity,
        active,
        dispatched,
        expires: now + Duration::from_secs(defaults().worker_lease_seconds.get()),
    };
    let locality = locality_label(locality_rank(&worker));
    {
        let mut seen = master.seen.lock().unwrap_or_else(|e| e.into_inner());
        seen.retain(|_, worker| now.duration_since(worker.at) < FORGET_WORKER);
        seen.insert(id.clone(), Seen { at: now, locality });
    }
    workers.insert(id, worker);
    StatusCode::NO_CONTENT.into_response()
}

async fn workers(State(master): State<Arc<Master>>, headers: HeaderMap) -> Response {
    if !has_key(&headers, &master.api_key) {
        return unauthorized();
    }
    let mut workers = master
        .workers
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    remove_expired(&mut workers);
    let data: Vec<_> = workers
        .values()
        .map(|worker| {
            let warm_model_ids: Vec<_> = worker
                .models
                .iter()
                .filter(|model| model.resident == Some(true))
                .map(|model| &model.id)
                .collect();
            let loading_model_ids: Vec<_> = worker
                .models
                .iter()
                .filter(|model| model.status.as_deref() == Some("loading"))
                .map(|model| &model.id)
                .collect();
            json!({
                "url": worker.url.as_str(),
                "model_ids": worker.models.iter().map(|model| &model.id).collect::<Vec<_>>(),
                "warm_model_ids": warm_model_ids,
                "loading_model_ids": loading_model_ids,
                "locality": locality_label(locality_rank(worker)),
                "capacity": &worker.capacity,
                "active_requests": worker.active.load(Ordering::Relaxed)
            })
        })
        .collect();
    Json(json!({"object":"list","data":data})).into_response()
}

fn available_models(master: &Master) -> BTreeMap<String, ModelInfo> {
    let mut workers = master
        .workers
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    remove_expired(&mut workers);
    let mut models = BTreeMap::new();
    for worker in workers.values() {
        for model in &worker.models {
            let mut advertised = model.clone();
            advertised.locality = Some("worker".into());
            models.entry(model.id.clone()).or_insert(advertised);
        }
    }
    for cloud in &master.cloud.models {
        models.entry(cloud.id.clone()).or_insert_with(|| {
            let mut advertised = ModelInfo::new(&cloud.id);
            advertised.locality = Some("cloud".into());
            advertised.owned_by = Some(cloud.provider.as_str().into());
            advertised.capabilities = cloud.capabilities.clone();
            advertised.tasks = cloud.tasks.clone();
            advertised
        });
    }
    models
}

/// Combines what the workers report. A worker that does not answer in time is left out.
async fn capabilities(State(master): State<Arc<Master>>, headers: HeaderMap) -> Response {
    if !has_key(&headers, &master.api_key) {
        return unauthorized();
    }
    let targets: Vec<_> = {
        let mut workers = master
            .workers
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        remove_expired(&mut workers);
        workers
            .values()
            .map(|worker| (worker.url.clone(), worker.api_key.clone()))
            .collect()
    };
    let timeout = Duration::from_secs(defaults().dashboard_fetch_timeout_seconds.get());
    let mut requests = tokio::task::JoinSet::new();
    for (url, api_key) in targets {
        let Ok(url) = url.join("/v1/capabilities") else {
            continue;
        };
        let request = master
            .client
            .get(url)
            .bearer_auth(api_key)
            .timeout(timeout)
            .send();
        requests.spawn(async move {
            let response = request.await?.error_for_status()?;
            response.json::<serde_json::Value>().await
        });
    }
    let mut documents = Vec::new();
    while let Some(result) = requests.join_next().await {
        match result {
            Ok(Ok(document)) => documents.push(document),
            Ok(Err(error)) => tracing::warn!("Could not read a worker's capabilities: {error}"),
            Err(error) => tracing::warn!("A capabilities request stopped: {error}"),
        }
    }
    let models = available_models(&master);
    Json(crate::api::discovery::combined(&documents, |id| {
        models.contains_key(id)
    }))
    .into_response()
}

async fn models(State(master): State<Arc<Master>>, headers: HeaderMap) -> Response {
    if !has_key(&headers, &master.api_key) {
        return unauthorized();
    }
    Json(json!({"object":"list","data":available_models(&master).into_values().collect::<Vec<_>>() })).into_response()
}

async fn model(
    State(master): State<Arc<Master>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if !has_key(&headers, &master.api_key) {
        return unauthorized();
    }
    match available_models(&master).remove(&id) {
        Some(model) => Json(model).into_response(),
        None => match blocked_reason(&master, &id) {
            Some(reason) => crate::api::model_unavailable(&id, &reason),
            None => api_error(
                StatusCode::NOT_FOUND,
                "model_not_found",
                "Model is unavailable",
            ),
        },
    }
}

/// Why no worker can serve a model that some worker has configured.
fn blocked_reason(master: &Master, model: &str) -> Option<String> {
    let mut workers = master
        .workers
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    remove_expired(&mut workers);
    workers
        .values()
        .find_map(|worker| worker.blocked.get(model).cloned())
}

const OPTIMISTIC_DISPATCH_WINDOW: Duration = Duration::from_secs(10);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct PlacementRank {
    would_evict: bool,
    active_requests: usize,
    warm_tier: u8,
    secondary_pressure: usize,
    stalest_victim_inv_ms: u64,
    locality_rank: u8,
}

fn locality_rank(worker: &Worker) -> u8 {
    if let Some(hint) = worker
        .capacity
        .as_ref()
        .and_then(|c| c.locality_hint.as_deref())
    {
        match hint.to_ascii_lowercase().as_str() {
            "local" | "loopback" | "docker" => return 0,
            "lan" | "ethernet" | "private" => return 1,
            "vpn" | "remote" | "wan" => return 2,
            _ => {}
        }
    }
    let Some(host) = worker.url.host_str() else {
        return 2;
    };
    if host.eq_ignore_ascii_case("localhost") || !host.contains('.') {
        return 0;
    }
    if let Ok(ip) = host.parse::<std::net::IpAddr>() {
        return match ip {
            std::net::IpAddr::V4(v4) => {
                if v4.is_loopback() {
                    0
                } else {
                    let octets = v4.octets();
                    let is_cgnat = octets[0] == 100 && (64..=127).contains(&octets[1]);
                    if !is_cgnat && (v4.is_private() || v4.is_link_local()) {
                        1
                    } else {
                        2
                    }
                }
            }
            std::net::IpAddr::V6(v6) => {
                if v6.is_loopback() {
                    0
                } else if v6.is_unique_local() {
                    1
                } else {
                    2
                }
            }
        };
    }
    2
}

fn locality_label(rank: u8) -> &'static str {
    match rank {
        0 => "local",
        1 => "lan",
        _ => "remote",
    }
}

fn effective_occupied_slots(worker: &Worker, now: Instant) -> usize {
    let mut active_ids = std::collections::HashSet::<&str>::new();
    for m in &worker.models {
        if m.resident == Some(true) || m.status.as_deref() == Some("loading") {
            active_ids.insert(m.id.as_str());
        }
    }
    for (id, ts) in &worker.dispatched {
        if now.duration_since(*ts) < OPTIMISTIC_DISPATCH_WINDOW {
            active_ids.insert(id.as_str());
        }
    }
    let reported_from_capacity = worker
        .capacity
        .as_ref()
        .map_or(0, |c| c.loaded_count.saturating_add(c.loading_count));
    active_ids.len().max(reported_from_capacity)
}

fn cold_load_would_evict(worker: &Worker, info: &ModelInfo, occupied: usize) -> bool {
    if occupied == 0 {
        return false;
    }
    let Some(cap) = worker.capacity.as_ref() else {
        return false;
    };
    if cap.max_loaded_models > 0 && occupied >= cap.max_loaded_models {
        return true;
    }
    if let (Some(total), Some(used), Some(vram_mb)) = (
        cap.vram_total_bytes,
        cap.vram_used_bytes,
        info.vram_mb_estimate,
    ) && total > 0
        && vram_mb > 0
    {
        let budget_ratio = if (0.05..=1.0).contains(&cap.vram_budget_ratio) {
            cap.vram_budget_ratio
        } else {
            0.95
        };
        let budget_bytes = ((total as f64) * budget_ratio) as u64;
        let remaining = budget_bytes.saturating_sub(used);
        let needed = vram_mb.saturating_mul(1024 * 1024);
        if needed > remaining {
            return true;
        }
    }
    false
}

fn placement_rank(worker: &Worker, model: &str, live: bool, now: Instant) -> Option<PlacementRank> {
    let info = worker
        .models
        .iter()
        .find(|m| m.id == model && (!live || m.live_speech_to_speech == Some(true)))?;
    let active_requests = worker.active.load(Ordering::Relaxed);
    let occupied = effective_occupied_slots(worker, now);
    let loc = locality_rank(worker);
    let is_resident = info.resident == Some(true);
    let is_loading = info.status.as_deref() == Some("loading");
    let is_dispatched = worker
        .dispatched
        .get(model)
        .is_some_and(|ts| now.duration_since(*ts) < OPTIMISTIC_DISPATCH_WINDOW);

    let would_evict = !is_resident
        && !is_loading
        && !is_dispatched
        && cold_load_would_evict(worker, info, occupied);

    let warm_tier = if is_resident {
        0
    } else if is_loading {
        1
    } else {
        2
    };

    let secondary_pressure = if warm_tier == 2 && !would_evict {
        occupied
    } else {
        0
    };
    let stalest_victim_inv_ms = if would_evict {
        u64::MAX
            - worker
                .capacity
                .as_ref()
                .and_then(|c| c.max_idle_ms)
                .unwrap_or(0)
    } else {
        0
    };

    Some(PlacementRank {
        would_evict,
        active_requests,
        warm_tier,
        secondary_pressure,
        stalest_victim_inv_ms,
        locality_rank: loc,
    })
}

#[cfg(test)]
fn select_worker(master: &Master, model: &str) -> Option<Relay> {
    worker_for(master, model, false, &|_| true)
}

/// The best placed worker for `model` among those `eligible` accepts.
fn worker_for(
    master: &Master,
    model: &str,
    live: bool,
    eligible: &dyn Fn(&Url) -> bool,
) -> Option<Relay> {
    let mut workers = master
        .workers
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    remove_expired(&mut workers);
    let now = Instant::now();
    let mut ranked: Vec<(&mut Worker, PlacementRank)> = workers
        .values_mut()
        .filter(|worker| eligible(&worker.url))
        .filter_map(|worker| {
            worker
                .dispatched
                .retain(|_, ts| now.duration_since(*ts) < OPTIMISTIC_DISPATCH_WINDOW);
            let rank = placement_rank(worker, model, live, now)?;
            Some((worker, rank))
        })
        .collect();
    let best = ranked.iter().map(|(_, rank)| *rank).min()?;
    ranked.retain(|(_, rank)| *rank == best);
    ranked.sort_unstable_by(|(a, _), (b, _)| a.url.as_str().cmp(b.url.as_str()));
    let idx = master.next.fetch_add(1, Ordering::Relaxed) % ranked.len();
    let (worker, rank) = &mut ranked[idx];
    let rank = *rank;
    worker.active.fetch_add(1, Ordering::Relaxed);
    worker.dispatched.insert(model.to_string(), now);
    if rank.warm_tier != 0 || rank.would_evict {
        master.logs.push(
            "INFO",
            "master::router",
            format!(
                "Sending {model} to {}, which {}",
                web::host(&worker.url),
                match (rank.warm_tier, rank.would_evict) {
                    (_, true) => "has to unload another model and load it first",
                    (1, _) => "is still loading it",
                    _ => "has to load it first",
                }
            ),
        );
    }
    Some(Relay {
        url: worker.url.clone(),
        api_key: worker.api_key.clone(),
        active: worker.active.clone(),
    })
}

fn worker_operation(path: &str) -> bool {
    matches!(
        path,
        "chat/completions"
            | "embeddings"
            | "rerank"
            | "moderations"
            | "inference"
            | "images/generations"
            | "images/edits"
            | "videos/generations"
            | "images/detections"
            | "images/segmentations"
            | "images/classifications"
            | "images/portrait-mattings"
            | "images/embeddings"
            | "images/recognize"
            | "images/upscales"
            | "images/restorations"
            | "images/style-transfers"
            | "images/grounding"
            | "audio/transcriptions"
            | "audio/translations"
            | "audio/speech"
            | "audio/speech-to-speech"
            | "meshes/generations"
            | "decisions"
            | "ocr"
            | "nlu/intents"
    )
}

async fn model_id(headers: &HeaderMap, extensions: &Extensions, body: &Bytes) -> Option<String> {
    if let Some(content_type) = headers
        .get(header::CONTENT_TYPE)
        .filter(|value| value.as_bytes().starts_with(b"multipart/form-data"))
    {
        let mut request = Request::builder()
            .header(header::CONTENT_TYPE, content_type)
            .body(Body::from(body.clone()))
            .ok()?;
        request.extensions_mut().clone_from(extensions);
        let mut form = Multipart::from_request(request, &()).await.ok()?;
        while let Some(field) = form.next_field().await.ok()? {
            if field.name() == Some("model") {
                let model = field.text().await.ok()?;
                return (!model.trim().is_empty()).then_some(model);
            }
        }
        None
    } else {
        serde_json::from_slice::<serde_json::Value>(body)
            .ok()?
            .get("model")?
            .as_str()
            .filter(|model| !model.trim().is_empty())
            .map(str::to_owned)
    }
}

async fn inference(
    State(master): State<Arc<Master>>,
    Path(operation): Path<String>,
    request: Request,
) -> Response {
    if !has_key(request.headers(), &master.api_key) {
        return unauthorized();
    }
    if request.headers().contains_key(RELAY_HEADER) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "relay_loop",
            "A master cannot relay to another master",
        );
    }
    if request.method() != Method::POST || !worker_operation(&operation) {
        return api_error(
            StatusCode::NOT_FOUND,
            "unsupported_operation",
            "Operation is not available on the master",
        );
    }
    if request.headers().contains_key("x-rune-local-only") {
        return api_error(
            StatusCode::BAD_REQUEST,
            "local_only_unavailable",
            "A master cannot run models on this device",
        );
    }
    let sensitive = match route::sensitive(request.headers()) {
        Ok(sensitive) => sensitive,
        Err(response) => return *response,
    };
    let (parts, body) = request.into_parts();
    let Ok(body) = to_bytes(body, defaults().relay_max_body_bytes.get()).await else {
        return api_error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "invalid_body",
            "Request body exceeds the relay limit or could not be read",
        );
    };
    let Some(model) = model_id(&parts.headers, &parts.extensions, &body).await else {
        return api_error(
            StatusCode::BAD_REQUEST,
            "model_required",
            "An exact model ID is required",
        );
    };
    let candidates = match route::candidates(model, body) {
        Ok(candidates) => candidates,
        Err(response) => return *response,
    };
    route::place(
        &master,
        &operation,
        &parts.uri,
        &parts.headers,
        candidates,
        sensitive,
    )
    .await
}

fn unavailable() -> Response {
    api_error(
        StatusCode::BAD_GATEWAY,
        "worker_unavailable",
        "Could not reach the selected worker",
    )
}

// A later heartbeat re-admits a worker. Never remove a replacement at the same URL.
fn disconnect(master: &Master, relay: &Relay) {
    let mut workers = master.workers.lock().unwrap_or_else(|e| e.into_inner());
    if workers
        .get(relay.url.as_str())
        .is_some_and(|w| Arc::ptr_eq(&w.active, &relay.active))
    {
        workers.remove(relay.url.as_str());
        master.logs.push(
            "WARN",
            "master::workers",
            format!(
                "Worker {} is not answering, and gets no requests until it registers again",
                web::host(&relay.url)
            ),
        );
    }
}

const DISCONNECTED_EVENT: &[u8] = b"event: error\ndata: {\"error\":{\"message\":\"The worker disconnected before the response finished\",\"type\":\"server_error\",\"code\":\"worker_disconnected\"}}\n\n";

/// The length of the leading part of `buffer` made of whole server-sent events.
fn complete_events(buffer: &[u8]) -> Option<usize> {
    (1..buffer.len())
        .rev()
        .find(|&at| {
            buffer[at] == b'\n' && (buffer[at - 1] == b'\n' || buffer[..at].ends_with(b"\n\r"))
        })
        .map(|at| at + 1)
}

/// Marks a failure after the request reached a worker.
#[derive(Clone)]
struct Delivered;

async fn forward(
    master: &Master,
    worker: Relay,
    operation: &str,
    uri: &Uri,
    headers: &HeaderMap,
    body: Bytes,
) -> Result<Response, reqwest::Error> {
    let mut url = worker.url.clone();
    url.set_path(&format!("/v1/{operation}"));
    url.set_query(uri.query());
    let mut request = master
        .client
        .post(url)
        .bearer_auth(&worker.api_key)
        .header(RELAY_HEADER, "1")
        .body(body);
    for (name, value) in headers {
        if name == header::CONTENT_TYPE
            || name == header::ACCEPT
            || name.as_str() == "x-priority"
            || name.as_str() == "x-no-swap"
            || name.as_str().starts_with("x-rune-")
        {
            request = request.header(name, value);
        }
    }
    let upstream = match request.send().await {
        Ok(response) => response,
        Err(error) if error.is_connect() => {
            disconnect(master, &worker);
            return Err(error);
        }
        Err(_) => {
            // The worker may already be running it, so nothing else may.
            let mut lost = unavailable();
            lost.extensions_mut().insert(Delivered);
            return Ok(lost);
        }
    };
    let status = upstream.status();
    let upstream_headers = upstream.headers().clone();
    if let Some(metrics) = upstream_headers.get(RELAY_METRICS_HEADER) {
        crate::telemetry::observe_relay_metrics(metrics.as_bytes());
    }
    if let Some(timings) = upstream_headers.get(RELAY_TIMINGS_HEADER) {
        crate::telemetry::observe_relay_timings(timings.as_bytes());
    }
    if let Some(trace) = upstream_headers
        .get(crate::telemetry::RELAY_MODEL_TRACE_HEADER)
        .and_then(|value| value.to_str().ok())
    {
        crate::telemetry::observe_model_trace(trace);
    }
    let events = upstream_headers
        .get(header::CONTENT_TYPE)
        .is_some_and(|value| value.as_bytes().starts_with(b"text/event-stream"));
    let stream = async_stream::stream! {
        let _lease = worker;
        let mut source = std::pin::pin!(upstream.bytes_stream());
        // Server-sent events leave whole, so a lost worker cannot leave half of one behind.
        let mut partial = Vec::new();
        while let Some(result) = source.next().await {
            match result {
                Ok(chunk) if events => {
                    partial.extend_from_slice(&chunk);
                    if let Some(end) = complete_events(&partial) {
                        let rest = partial.split_off(end);
                        yield Ok(Bytes::from(std::mem::replace(&mut partial, rest)));
                    }
                }
                Err(error) if events => {
                    tracing::warn!(%error, "Worker disconnected during a stream");
                    yield Ok(Bytes::from_static(DISCONNECTED_EVENT));
                    return;
                }
                other => yield other,
            }
        }
        if !partial.is_empty() {
            yield Ok(Bytes::from(partial));
        }
    };
    let mut response = Response::new(Body::from_stream(stream));
    *response.status_mut() = status;
    for (name, value) in &upstream_headers {
        if name == header::CONTENT_TYPE
            || name == header::CONTENT_DISPOSITION
            || name == header::RETRY_AFTER
            || name == header::CACHE_CONTROL
            || name.as_str().starts_with("x-model-")
        {
            response.headers_mut().append(name, value.clone());
        }
    }
    if response.headers().contains_key("x-model-execution") {
        response.headers_mut().insert(
            "x-model-execution",
            header::HeaderValue::from_static("worker"),
        );
    }
    Ok(response)
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use tower::ServiceExt;

    pub(super) fn fixture() -> Arc<Master> {
        let cloud = ModelRegistry::default();
        Arc::new(Master {
            api_key: "master-key".into(),
            registration_key: Some("registration-key".into()),
            private_workers: Default::default(),
            proxy: ProxyService::new(&cloud),
            cloud,
            client: reqwest::Client::new(),
            workers: Mutex::new(HashMap::new()),
            seen: Mutex::default(),
            next: AtomicUsize::new(0),
            request_history: RequestHistory::default(),
            traces: TraceHistory::default(),
            logs: web::LogHistory::default(),
        })
    }

    fn registration(url: &str, key: &str) -> Request {
        let mut missing = ModelInfo::new("missing-model");
        missing.installed = Some(false);
        Request::post(REGISTRATION_PATH)
            .header(header::CONTENT_TYPE, "application/json")
            .header(header::AUTHORIZATION, format!("Bearer {key}"))
            .body(Body::from(
                serde_json::to_vec(&Registration {
                    url: url.into(),
                    api_key: "worker-key".into(),
                    models: vec![ModelInfo::new("shared-model"), missing],
                    capacity: None,
                })
                .unwrap(),
            ))
            .unwrap()
    }

    #[tokio::test]
    async fn capabilities_combine_worker_models_and_require_the_client_key() {
        let state = fixture();
        let app = router(state.clone());
        let ask = |key: &str| {
            let request = Request::get("/v1/capabilities")
                .header(header::AUTHORIZATION, format!("Bearer {key}"))
                .body(Body::empty())
                .unwrap();
            app.clone().oneshot(request)
        };
        assert_eq!(
            ask("wrong").await.unwrap().status(),
            StatusCode::UNAUTHORIZED
        );
        // One worker answers with a model it no longer advertises; the other one is unreachable.
        for (reported, reachable) in [
            (vec!["embed-b", "gone"], true),
            (vec!["embed-a"], true),
            (vec!["embed-c"], false),
        ] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = Url::parse(&format!("http://{}", listener.local_addr().unwrap())).unwrap();
            let models = vec![ModelInfo::new(reported[0])];
            if reachable {
                let reply =
                    json!({"operations":{"endpoints":[{"id":"embeddings","model_ids":reported}]}});
                let stub = Router::new().route(
                    "/v1/capabilities",
                    get(move |headers: HeaderMap| async move {
                        assert!(has_key(&headers, "worker-key"));
                        Json(reply)
                    }),
                );
                tokio::spawn(async move { axum::serve(listener, stub).await.unwrap() });
            }
            state.workers.lock().unwrap().insert(
                url.to_string(),
                Worker {
                    instance: None,
                    inventory: Default::default(),
                    url,
                    api_key: "worker-key".into(),
                    models,
                    blocked: Default::default(),
                    capacity: None,
                    active: Arc::default(),
                    dispatched: HashMap::new(),
                    expires: Instant::now() + Duration::from_secs(60),
                },
            );
        }
        let response = ask("master-key").await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body: serde_json::Value =
            serde_json::from_slice(&to_bytes(response.into_body(), 1 << 20).await.unwrap())
                .unwrap();
        assert_eq!(body["local_execution"]["endpoints"], json!([]));
        assert!(body["operations"]["specialist_inference"].is_object());
        let endpoints = body["operations"]["endpoints"].as_array().unwrap();
        let find = |id: &str| endpoints.iter().find(|entry| entry["id"] == id).unwrap();
        assert_eq!(
            find("embeddings")["model_ids"],
            json!(["embed-a", "embed-b"])
        );
        assert_eq!(find("embeddings")["request_example"]["model"], "embed-a");
        assert_eq!(find("rerank")["model_ids"], json!([]));
    }

    #[tokio::test]
    async fn route_resolver_requires_reviewed_advertised_models_and_honors_latency_bound() {
        let state = fixture();
        let mut model = ModelInfo::new("rex-omni-3b-ud-iq4-xs");
        model.tasks = vec!["text-image-to-detection".into()];
        model.engine = Some("llama-cpp".into());
        model.installed = Some(true);
        let url = Url::parse("http://127.0.0.1:8001").unwrap();
        state.workers.lock().unwrap().insert(
            "test-worker".into(),
            Worker {
                instance: None,
                inventory: Default::default(),
                url,
                api_key: "worker-key".into(),
                models: vec![model],
                blocked: Default::default(),
                capacity: None,
                active: Arc::new(AtomicUsize::new(0)),
                dispatched: HashMap::new(),
                expires: Instant::now() + Duration::from_secs(30),
            },
        );
        let app = router(state.clone());
        let resolve = |key: &str, body: &str| {
            app.clone().oneshot(
                Request::post("/v1/routes/resolve")
                    .header(header::AUTHORIZATION, format!("Bearer {key}"))
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body.to_owned()))
                    .unwrap(),
            )
        };
        let vision = r#"{"operation":"object_detection"}"#;
        assert_eq!(
            resolve("wrong", vision).await.unwrap().status(),
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            resolve(
                "master-key",
                r#"{"operation":"object_detection","max_estimated_latency_ms":1}"#
            )
            .await
            .unwrap()
            .status(),
            StatusCode::SERVICE_UNAVAILABLE
        );
        assert_eq!(
            resolve("master-key", r#"{"operation":"text_draft"}"#)
                .await
                .unwrap()
                .status(),
            StatusCode::SERVICE_UNAVAILABLE
        );
        let response = resolve("master-key", vision).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let response: serde_json::Value =
            serde_json::from_slice(&to_bytes(response.into_body(), 8192).await.unwrap()).unwrap();
        assert_eq!(
            response["call"]["headers"][resolve::WORKER_ONLY_HEADER],
            "true"
        );
        assert_eq!(response["call"]["path"], "/v1/images/detections");
        state.workers.lock().unwrap().clear();
        assert_eq!(
            resolve("master-key", vision).await.unwrap().status(),
            StatusCode::SERVICE_UNAVAILABLE
        );
    }

    #[tokio::test]
    async fn dashboard_sessions_are_scoped_revocable_and_same_origin() {
        let app = router(fixture());
        let login = |remember: bool, key: &str| {
            Request::post("/dashboard/api/session")
                .header("host", "dashboard.test")
                .header("origin", "https://dashboard.test")
                .header("x-rune-dashboard", "1")
                .header(header::CONTENT_TYPE, "application/json")
                .header(header::AUTHORIZATION, format!("Bearer {key}"))
                .body(Body::from(json!({"remember":remember}).to_string()))
                .unwrap()
        };
        assert_eq!(
            app.clone()
                .oneshot(login(true, "wrong"))
                .await
                .unwrap()
                .status(),
            StatusCode::UNAUTHORIZED
        );
        let session = app
            .clone()
            .oneshot(login(false, "master-key"))
            .await
            .unwrap();
        assert!(
            !session.headers()[header::SET_COOKIE]
                .to_str()
                .unwrap()
                .contains("Max-Age")
        );
        let res = app
            .clone()
            .oneshot(login(true, "master-key"))
            .await
            .unwrap();
        let value = res.headers()[header::SET_COOKIE].to_str().unwrap();
        for attribute in [
            "HttpOnly",
            "SameSite=Strict",
            "Secure",
            "Max-Age=",
            "Path=/dashboard/api",
        ] {
            assert!(value.contains(attribute));
        }
        assert!(!value.contains("master-key"));
        let cookie = value.split(';').next().unwrap();
        let request = |method, path: &str, site: &str| {
            Request::builder()
                .method(method)
                .uri(path)
                .header("sec-fetch-site", site)
                .header("x-rune-dashboard", "1")
                .header(header::COOKIE, cookie)
                .body(Body::empty())
                .unwrap()
        };
        let status = |req: Request<Body>| {
            let app = app.clone();
            async move { app.oneshot(req).await.unwrap().status() }
        };
        for path in [
            "/dashboard/api/v1/models",
            "/dashboard/api/v1/workers",
            "/dashboard/api/v1/telemetry",
            "/dashboard/api/v1/dashboard/state",
        ] {
            assert_eq!(
                status(request(Method::GET, path, "same-origin")).await,
                StatusCode::OK
            );
        }
        assert_eq!(
            status(request(Method::GET, "/v1/models", "same-origin")).await,
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            status(request(Method::GET, "/dashboard/api/session", "cross-site")).await,
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            status(request(
                Method::DELETE,
                "/dashboard/api/session",
                "same-origin"
            ))
            .await,
            StatusCode::NO_CONTENT
        );
        assert_eq!(
            status(request(
                Method::GET,
                "/dashboard/api/session",
                "same-origin"
            ))
            .await,
            StatusCode::UNAUTHORIZED
        );
    }

    #[tokio::test]
    async fn worker_efforts_survive_registration_and_master_discovery() {
        let app = router(fixture());
        let mut info = ModelInfo::new("test-model");
        crate::reasoning::Profile::BasaltQwen4.advertise(&mut info, Some("low"));
        let mut req = registration("http://127.0.0.1:8001", "registration-key");
        *req.body_mut() = Body::from(
            serde_json::to_vec(&Registration {
                url: "http://127.0.0.1:8001".into(),
                api_key: "worker-key".into(),
                models: vec![info],
                capacity: None,
            })
            .unwrap(),
        );
        assert_eq!(
            app.clone().oneshot(req).await.unwrap().status(),
            StatusCode::NO_CONTENT
        );
        let response = app
            .oneshot(
                Request::get("/v1/models/test-model")
                    .header(header::AUTHORIZATION, "Bearer master-key")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let info: serde_json::Value =
            serde_json::from_slice(&to_bytes(response.into_body(), 8192).await.unwrap()).unwrap();
        assert!(info["reasoning_effort_aliases"].get("medium").is_none());
        assert_eq!(info["default_reasoning_effort"], "low");
        assert_eq!(
            info["reasoning_efforts"],
            json!(["none", "low", "high", "xhigh"])
        );
    }

    #[tokio::test]
    async fn authenticated_registration_routes_to_least_busy_worker_and_expires() {
        let state = fixture();
        let router = router(state.clone());
        let first = "http://127.0.0.1:8001";
        let second = "http://127.0.0.1:8002";
        assert_eq!(
            router
                .clone()
                .oneshot(registration(first, "master-key"))
                .await
                .unwrap()
                .status(),
            StatusCode::UNAUTHORIZED
        );
        for origin in [first, second] {
            assert_eq!(
                router
                    .clone()
                    .oneshot(registration(origin, "registration-key"))
                    .await
                    .unwrap()
                    .status(),
                StatusCode::NO_CONTENT
            );
        }
        let first_request = select_worker(&state, "shared-model").unwrap();
        let second_request = select_worker(&state, "shared-model").unwrap();
        assert_ne!(first_request.url, second_request.url);
        assert!(!available_models(&state).contains_key("missing-model"));
        assert!(select_worker(&state, "missing-model").is_none());
        assert!(select_worker(&state, "unknown").is_none());
        drop(first_request);
        assert_eq!(
            select_worker(&state, "shared-model").unwrap().url.port(),
            Some(8001)
        );
        for worker in state.workers.lock().unwrap().values_mut() {
            worker.expires = Instant::now();
        }
        assert!(select_worker(&state, "shared-model").is_none());
        assert!(available_models(&state).is_empty());
    }

    #[tokio::test]
    async fn stale_departures_and_connection_errors_cannot_remove_a_replacement() {
        let state = fixture();
        let app = router(state.clone());
        let origin = "http://127.0.0.1:8001/";
        let join = |instance| {
            let mut req = registration(origin, "registration-key");
            req.headers_mut().insert(
                crate::routing::INSTANCE_HEADER,
                header::HeaderValue::from_static(instance),
            );
            req
        };
        let leave = |instance: &str, key: &str| {
            Request::delete(REGISTRATION_PATH)
                .header(header::CONTENT_TYPE, "application/json")
                .header(header::AUTHORIZATION, format!("Bearer {key}"))
                .header(crate::routing::INSTANCE_HEADER, instance)
                .body(Body::from(json!({"url":origin}).to_string()))
                .unwrap()
        };
        assert_eq!(
            app.clone().oneshot(join("old")).await.unwrap().status(),
            StatusCode::NO_CONTENT
        );
        let old = select_worker(&state, "shared-model").unwrap();
        assert_eq!(
            app.clone().oneshot(join("new")).await.unwrap().status(),
            StatusCode::NO_CONTENT
        );
        disconnect(&state, &old);
        assert_eq!(
            app.clone()
                .oneshot(leave("old", "registration-key"))
                .await
                .unwrap()
                .status(),
            StatusCode::NO_CONTENT
        );
        assert_eq!(
            app.clone()
                .oneshot(leave("new", "master-key"))
                .await
                .unwrap()
                .status(),
            StatusCode::UNAUTHORIZED
        );
        assert!(select_worker(&state, "shared-model").is_some());
        assert_eq!(
            app.oneshot(leave("new", "registration-key"))
                .await
                .unwrap()
                .status(),
            StatusCode::NO_CONTENT
        );
        assert!(select_worker(&state, "shared-model").is_none());
    }

    #[tokio::test]
    async fn connection_refusal_fails_over_once_and_registration_restores_worker() {
        let state = fixture();
        let app = router(state.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let good = format!("http://{}/", listener.local_addr().unwrap());
        let closed = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let bad = format!("http://{}/", closed.local_addr().unwrap());
        drop(closed);
        let worker = Router::new().route("/v1/chat/completions", post(|| async { StatusCode::OK }));
        let task = tokio::spawn(async move { axum::serve(listener, worker).await.unwrap() });
        for url in [&good, &bad] {
            assert_eq!(
                app.clone()
                    .oneshot(registration(url, "registration-key"))
                    .await
                    .unwrap()
                    .status(),
                StatusCode::NO_CONTENT
            );
        }
        state.next.store(usize::from(bad > good), Ordering::Relaxed);
        let request = Request::post("/v1/chat/completions")
            .header(header::AUTHORIZATION, "Bearer master-key")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(r#"{"model":"shared-model"}"#))
            .unwrap();
        assert_eq!(
            app.clone().oneshot(request).await.unwrap().status(),
            StatusCode::OK
        );
        assert!(!state.workers.lock().unwrap().contains_key(&bad));
        assert_eq!(
            app.oneshot(registration(&bad, "registration-key"))
                .await
                .unwrap()
                .status(),
            StatusCode::NO_CONTENT
        );
        assert!(state.workers.lock().unwrap().contains_key(&bad));
        task.abort();
    }

    #[tokio::test]
    async fn master_forwards_stream_and_uses_worker_credentials() {
        let state = fixture();
        let app = router(state.clone());
        const STREAM: &str =
            "data: worker response\n\n: rune-metrics [6,12,400]\n\ndata: [DONE]\n\n";
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        let worker = Router::new()
            .route(
                "/v1/chat/completions",
                post(
                    |headers: HeaderMap, Json(body): Json<serde_json::Value>| async move {
                        assert_eq!(headers[header::AUTHORIZATION], "Bearer worker-key");
                        assert_eq!(body["model"], "shared-model");
                        if body["stream"] == true {
                            crate::telemetry::record_completion("shared-model", 500, 6, 12, 400);
                            let metrics = crate::telemetry::relay_metrics().unwrap();
                            let body =
                                format!("data: worker response\n\n: {metrics}\n\ndata: [DONE]\n\n");
                            ([(header::CONTENT_TYPE, "text/event-stream")], body).into_response()
                        } else {
                            crate::telemetry::record_completion("shared-model", 400, 4, 9, 300);
                            Json(json!({"usage": {"prompt_tokens": 4, "completion_tokens": 9}}))
                                .into_response()
                        }
                    },
                ),
            )
            .layer(axum::middleware::from_fn(
                crate::telemetry::request_lifecycle,
            ));
        let task = tokio::spawn(async { axum::serve(listener, worker).await.unwrap() });
        assert_eq!(
            app.clone()
                .oneshot(registration(&origin, "registration-key"))
                .await
                .unwrap()
                .status(),
            StatusCode::NO_CONTENT
        );
        let response = app
            .clone()
            .oneshot(
                Request::post("/v1/chat/completions")
                    .header(header::AUTHORIZATION, "Bearer master-key")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"model":"shared-model","stream":true}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers()[header::CONTENT_TYPE],
            "text/event-stream"
        );
        assert_eq!(
            state
                .workers
                .lock()
                .unwrap()
                .values()
                .next()
                .unwrap()
                .active
                .load(Ordering::Relaxed),
            1
        );
        assert_eq!(to_bytes(response.into_body(), 1024).await.unwrap(), STREAM);
        assert_eq!(
            state
                .workers
                .lock()
                .unwrap()
                .values()
                .next()
                .unwrap()
                .active
                .load(Ordering::Relaxed),
            0
        );
        let response = app
            .oneshot(
                Request::post("/v1/chat/completions")
                    .header(header::AUTHORIZATION, "Bearer master-key")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"model":"shared-model"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert!(!response.headers().contains_key(RELAY_METRICS_HEADER));
        to_bytes(response.into_body(), 1024).await.unwrap();
        let denied = router(state.clone())
            .oneshot(Request::get("/v1/telemetry").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(denied.status(), StatusCode::UNAUTHORIZED);

        let snapshot = router(state.clone())
            .oneshot(
                Request::get("/v1/telemetry")
                    .header(header::AUTHORIZATION, "Bearer master-key")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(snapshot.status(), StatusCode::OK);
        assert_eq!(snapshot.headers()[header::CACHE_CONTROL], "no-store");
        let snapshot: serde_json::Value =
            serde_json::from_slice(&to_bytes(snapshot.into_body(), 4096).await.unwrap()).unwrap();
        let records = snapshot["data"].as_array().unwrap();
        assert_eq!(records.len(), 2);
        assert_eq!(records[0]["endpoint"], "/v1/chat/completions");
        assert_eq!(records[0]["prompt_tokens"], 4);
        assert_eq!(records[1]["phase"], "completed");
        assert_eq!(records[1]["tokens_per_second"], 30.0);

        let route = format!("/v1/telemetry/{}/trace", records[1]["id"]);
        let restricted = router(state.clone())
            .oneshot(
                Request::get(&route)
                    .header(header::AUTHORIZATION, "Bearer wrong-key")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(restricted.status(), StatusCode::UNAUTHORIZED);
        let capture = router(state)
            .oneshot(
                Request::get(&route)
                    .header(header::AUTHORIZATION, "Bearer master-key")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(capture.status(), StatusCode::OK);
        assert_eq!(capture.headers()[header::CACHE_CONTROL], "no-store");
        let capture: serde_json::Value =
            serde_json::from_slice(&to_bytes(capture.into_body(), 4096).await.unwrap()).unwrap();
        assert_eq!(capture["request"]["complete"], true);
        assert_eq!(capture["response"]["complete"], true);
        assert_eq!(capture["response"]["data"], STREAM);
        let request: serde_json::Value =
            serde_json::from_str(capture["request"]["data"].as_str().unwrap()).unwrap();
        assert_eq!(request["model"], "shared-model");
        assert_eq!(request["stream"], true);

        task.abort();
    }

    #[tokio::test]
    async fn master_relays_configured_cloud_chat_and_keeps_worker_management_local() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        let upstream = Router::new().route(
            "/chat/completions",
            post(|Json(body): Json<serde_json::Value>| async move {
                assert_eq!(body["model"], "upstream-model");
                Json(json!({"id":"completion","model":"upstream-model","choices":[{"index":0,"message":{"role":"assistant","content":"cloud result"}}]}))
            }),
        );
        let task = tokio::spawn(async { axum::serve(listener, upstream).await.unwrap() });
        let mut state = Arc::into_inner(fixture()).unwrap();
        let catalog: crate::schema::ModelEntry = serde_json::from_value(json!({
            "id": "cloud-model",
            "name": "Cloud model",
            "tasks": ["text-to-text"],
            "remote": {"provider":"custom","base_url":origin,"upstream_model":"upstream-model","api_key":"upstream-key"}
        })).unwrap();
        state.cloud.models.push(catalog.try_into().unwrap());
        state.proxy = ProxyService::new(&state.cloud);
        let app = router(Arc::new(state));
        let response = app
            .clone()
            .oneshot(
                Request::post("/v1/chat/completions")
                    .header(header::AUTHORIZATION, "Bearer master-key")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        r#"{"model":"cloud-model","messages":[{"role":"user","content":"Test"}]}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()["x-model-execution"], "upstream");
        assert!(
            String::from_utf8_lossy(&to_bytes(response.into_body(), 1024).await.unwrap())
                .contains("cloud result")
        );
        let worker_only = app
            .clone()
            .oneshot(
                Request::post("/v1/chat/completions")
                    .header(header::AUTHORIZATION, "Bearer master-key")
                    .header(resolve::WORKER_ONLY_HEADER, "true")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        r#"{"model":"cloud-model","messages":[{"role":"user","content":"Test"}]}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(worker_only.status(), StatusCode::NOT_FOUND);
        let response = app
            .oneshot(
                Request::post("/v1/management/model-download")
                    .header(header::AUTHORIZATION, "Bearer master-key")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
        task.abort();
    }

    #[tokio::test]
    async fn master_routes_live_session_after_reading_the_first_event() {
        use axum::extract::ws::{Message, WebSocketUpgrade};
        use futures_util::SinkExt;
        use tokio_tungstenite::tungstenite;

        let worker = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin = format!("http://{}", worker.local_addr().unwrap());
        let worker_router = Router::new().route(
            "/v1/live/sessions",
            get(|headers: HeaderMap, upgrade: WebSocketUpgrade| async move {
                assert_eq!(headers[header::AUTHORIZATION], "Bearer worker-key");
                upgrade.on_upgrade(|mut socket| async move {
                    let Some(Ok(Message::Text(start))) = socket.recv().await else {
                        panic!("No session start")
                    };
                    assert!(start.contains("shared-model"));
                    socket.send(Message::Text("started".into())).await.unwrap();
                    let Some(Ok(Message::Binary(audio))) = socket.recv().await else {
                        panic!("No voice frame")
                    };
                    socket.send(Message::Binary(audio)).await.unwrap();
                })
            }),
        );
        let worker_task = tokio::spawn(async { axum::serve(worker, worker_router).await.unwrap() });
        let state = fixture();
        let app = router(state.clone());
        assert_eq!(
            app.clone()
                .oneshot(registration(&origin, "registration-key"))
                .await
                .unwrap()
                .status(),
            StatusCode::NO_CONTENT
        );
        state
            .workers
            .lock()
            .unwrap()
            .values_mut()
            .next()
            .unwrap()
            .models[0]
            .live_speech_to_speech = Some(true);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let master = Relay {
            url: endpoint(&format!("http://{}", listener.local_addr().unwrap())).unwrap(),
            api_key: "master-key".into(),
            active: Arc::new(AtomicUsize::new(1)),
        };
        let master_task = tokio::spawn(async { axum::serve(listener, app).await.unwrap() });
        let mut socket = live::open_worker(&state.client, &master, false)
            .await
            .unwrap();
        socket
            .send(tungstenite::Message::Text(
                r#"{"type":"session.start","session":{"model":"shared-model"}}"#.into(),
            ))
            .await
            .unwrap();
        assert_eq!(
            socket.next().await.unwrap().unwrap().to_text().unwrap(),
            "started"
        );
        socket
            .send(tungstenite::Message::Binary(Bytes::from_static(b"audio")))
            .await
            .unwrap();
        assert_eq!(socket.next().await.unwrap().unwrap().into_data(), "audio");
        // The worker dropped the session without closing it.
        let lost = socket.next().await.unwrap().unwrap();
        assert!(lost.to_text().unwrap().contains("worker_disconnected"));

        // No device is approved, so a sensitive session has nowhere to go.
        let mut headers = HeaderMap::new();
        headers.insert(
            route::SENSITIVE_HEADER,
            header::HeaderValue::from_static("1"),
        );
        let sensitive = reqwest::Client::builder()
            .default_headers(headers)
            .build()
            .unwrap();
        let mut socket = live::open_worker(&sensitive, &master, false).await.unwrap();
        socket
            .send(tungstenite::Message::Text(
                r#"{"type":"session.start","session":{"model":"shared-model"}}"#.into(),
            ))
            .await
            .unwrap();
        let denied = socket.next().await.unwrap().unwrap();
        assert!(denied.to_text().unwrap().contains("model_unavailable"));
        worker_task.abort();
        master_task.abort();
    }

    #[tokio::test]
    async fn blocked_models_are_unlisted_and_unavailable_until_one_worker_is_repaired() {
        let state = fixture();
        let app = router(state.clone());
        let register = |url: &str, blocker: Option<&str>| {
            let mut model = ModelInfo::new("shared-model");
            model.installed = Some(blocker.is_none());
            model.blocker = blocker.map(str::to_owned);
            let body = serde_json::to_vec(&Registration {
                url: url.into(),
                api_key: "worker-key".into(),
                models: vec![model],
                capacity: None,
            })
            .unwrap();
            app.clone().oneshot(
                Request::post(REGISTRATION_PATH)
                    .header(header::CONTENT_TYPE, "application/json")
                    .header(header::AUTHORIZATION, "Bearer registration-key")
                    .body(Body::from(body))
                    .unwrap(),
            )
        };
        let ask = || {
            app.clone().oneshot(
                Request::post("/v1/chat/completions")
                    .header(header::AUTHORIZATION, "Bearer master-key")
                    .body(Body::from(r#"{"model":"shared-model","messages":[]}"#))
                    .unwrap(),
            )
        };
        let reply = |response: Response| async {
            let status = response.status();
            let bytes = to_bytes(response.into_body(), 4096).await.unwrap();
            (status, String::from_utf8_lossy(&bytes).into_owned())
        };

        for url in ["http://127.0.0.1:9", "http://127.0.0.1:10"] {
            register(url, Some("Missing or empty weights"))
                .await
                .unwrap();
        }
        assert!(!available_models(&state).contains_key("shared-model"));
        assert!(select_worker(&state, "shared-model").is_none());
        let (status, body) = reply(ask().await.unwrap()).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert!(body.contains("model_unavailable") && body.contains("Missing or empty weights"));
        let by_id = app
            .clone()
            .oneshot(
                Request::get("/v1/models/shared-model")
                    .header(header::AUTHORIZATION, "Bearer master-key")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(by_id.status(), StatusCode::SERVICE_UNAVAILABLE);

        register("http://127.0.0.1:10", None).await.unwrap();
        assert!(available_models(&state).contains_key("shared-model"));
        let worker = select_worker(&state, "shared-model").expect("repaired worker");
        assert_eq!(worker.url.port(), Some(10));
    }

    fn worker_entry(url: &str, models: Vec<ModelInfo>, capacity: Option<WorkerCapacity>) -> Worker {
        Worker {
            instance: None,
            inventory: Default::default(),
            url: Url::parse(url).unwrap(),
            api_key: "worker-key".into(),
            models,
            blocked: Default::default(),
            capacity,
            active: Arc::new(AtomicUsize::new(0)),
            dispatched: HashMap::new(),
            expires: Instant::now() + Duration::from_secs(60),
        }
    }

    #[test]
    fn placement_keeps_both_models_warm_across_workers() {
        let state = fixture();
        let make_model = |id: &str, resident: bool| {
            let mut m = ModelInfo::new(id);
            m.installed = Some(true);
            m.resident = Some(resident);
            m.status = Some(if resident { "loaded" } else { "available" }.into());
            m
        };
        let cap = |loaded: usize, max: usize, locality: &str, max_idle_ms: Option<u64>| {
            Some(WorkerCapacity {
                max_loaded_models: max,
                loaded_count: loaded,
                loading_count: 0,
                vram_total_bytes: None,
                vram_free_bytes: None,
                vram_used_bytes: None,
                vram_budget_ratio: 0.95,
                max_idle_ms,
                locality_hint: Some(locality.into()),
            })
        };

        {
            let mut workers = state.workers.lock().unwrap();
            // Even when worker-a has a higher locality priority or alphabetical precedence,
            // once A is dispatched/warm on worker-a (1 slot), B must go to worker-b (0/1 slots)!
            workers.insert(
                "http://worker-a:8080/".into(),
                worker_entry(
                    "http://worker-a:8080/",
                    vec![make_model("model-a", false), make_model("model-b", false)],
                    cap(0, 1, "local", None),
                ),
            );
            workers.insert(
                "http://worker-b:8080/".into(),
                worker_entry(
                    "http://worker-b:8080/",
                    vec![make_model("model-b", false), make_model("model-c", false)],
                    cap(0, 1, "lan", None),
                ),
            );
        }

        // 1) Request model-a -> only worker-a has it.
        let req_a = select_worker(&state, "model-a").unwrap();
        assert_eq!(req_a.url.host_str(), Some("worker-a"));
        drop(req_a);

        // 2) Immediately request model-b (even BEFORE worker-a's next heartbeat arrives!)
        // worker-a is optimistically occupying its 1/1 slot with model-a -> B routes to worker-b!
        let req_b = select_worker(&state, "model-b").unwrap();
        assert_eq!(req_b.url.host_str(), Some("worker-b"));
        drop(req_b);

        // 3) Simulate heartbeats confirming A is warm on worker-a and B is warm on worker-b.
        {
            let mut workers = state.workers.lock().unwrap();
            workers.insert(
                "http://worker-a:8080/".into(),
                worker_entry(
                    "http://worker-a:8080/",
                    vec![make_model("model-a", true), make_model("model-b", false)],
                    cap(1, 1, "local", Some(1000)),
                ),
            );
            workers.insert(
                "http://worker-b:8080/".into(),
                worker_entry(
                    "http://worker-b:8080/",
                    vec![make_model("model-b", true), make_model("model-c", false)],
                    cap(1, 1, "lan", Some(200)),
                ),
            );
        }

        // Repeated calls keep hitting warm instances without evicting either A or B.
        for _ in 0..3 {
            assert_eq!(
                select_worker(&state, "model-a").unwrap().url.host_str(),
                Some("worker-a")
            );
            assert_eq!(
                select_worker(&state, "model-b").unwrap().url.host_str(),
                Some("worker-b")
            );
        }
    }

    #[test]
    fn placement_evicts_stalest_worker_when_all_eligible_workers_are_full() {
        let state = fixture();
        let make_model = |id: &str, resident: bool| {
            let mut m = ModelInfo::new(id);
            m.installed = Some(true);
            m.resident = Some(resident);
            m.status = Some(if resident { "loaded" } else { "available" }.into());
            m
        };
        let cap = |idle_ms: u64, locality: &str| {
            Some(WorkerCapacity {
                max_loaded_models: 1,
                loaded_count: 1,
                loading_count: 0,
                vram_total_bytes: None,
                vram_free_bytes: None,
                vram_used_bytes: None,
                vram_budget_ratio: 0.95,
                max_idle_ms: Some(idle_ms),
                locality_hint: Some(locality.into()),
            })
        };

        {
            let mut workers = state.workers.lock().unwrap();
            workers.insert(
                "http://hot-worker:8080/".into(),
                worker_entry(
                    "http://hot-worker:8080/",
                    vec![make_model("model-a", true), make_model("model-b", false)],
                    cap(1_500, "local"),
                ),
            );
            workers.insert(
                "http://stale-worker:8080/".into(),
                worker_entry(
                    "http://stale-worker:8080/",
                    vec![make_model("model-c", true), make_model("model-b", false)],
                    cap(600_000, "lan"),
                ),
            );
        }

        // Request model-b: both full, so choose stale-worker (600s idle) over hot-worker (1.5s idle).
        let chosen = select_worker(&state, "model-b").unwrap();
        assert_eq!(chosen.url.host_str(), Some("stale-worker"));
    }

    #[test]
    fn placement_prefers_free_vram_over_evicting_when_slot_count_is_unlimited() {
        let state = fixture();
        let make_model = |id: &str, resident: bool, vram_mb: u64| {
            let mut m = ModelInfo::new(id);
            m.installed = Some(true);
            m.resident = Some(resident);
            m.vram_mb_estimate = Some(vram_mb);
            m.status = Some(if resident { "loaded" } else { "available" }.into());
            m
        };
        let gi = 1024 * 1024 * 1024u64;
        {
            let mut workers = state.workers.lock().unwrap();
            // Worker 1 has 12 GiB total, 10 GiB used by A, unlimited slots: loading 8 GiB B would evict A.
            workers.insert(
                "http://worker-1:8080/".into(),
                worker_entry(
                    "http://worker-1:8080/",
                    vec![
                        make_model("model-a", true, 10240),
                        make_model("model-b", false, 8192),
                    ],
                    Some(WorkerCapacity {
                        max_loaded_models: 0,
                        loaded_count: 1,
                        loading_count: 0,
                        vram_total_bytes: Some(12 * gi),
                        vram_used_bytes: Some(10 * gi),
                        vram_free_bytes: Some(2 * gi),
                        vram_budget_ratio: 0.95,
                        max_idle_ms: Some(1000),
                        locality_hint: Some("local".into()),
                    }),
                ),
            );
            // Worker 2 has 24 GiB total, 0 GiB used: 8 GiB B fits without eviction.
            workers.insert(
                "http://worker-2:8080/".into(),
                worker_entry(
                    "http://worker-2:8080/",
                    vec![make_model("model-b", false, 8192)],
                    Some(WorkerCapacity {
                        max_loaded_models: 0,
                        loaded_count: 0,
                        loading_count: 0,
                        vram_total_bytes: Some(24 * gi),
                        vram_used_bytes: Some(0),
                        vram_free_bytes: Some(24 * gi),
                        vram_budget_ratio: 0.95,
                        max_idle_ms: None,
                        locality_hint: Some("lan".into()),
                    }),
                ),
            );
        }

        let chosen = select_worker(&state, "model-b").unwrap();
        assert_eq!(chosen.url.host_str(), Some("worker-2"));
    }

    #[tokio::test]
    async fn shutdown_closes_the_listener() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let mut cloud = ModelRegistry::default();
        cloud.server.api_key = Some("master-key".into());
        let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
        let server = tokio::spawn(serve(cloud, listener, async {
            let _ = stopped.await;
        }));
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let url = format!("http://{address}/v1/models");
        let response = client.get(url).bearer_auth("master-key").send().await;
        assert_eq!(response.unwrap().status(), StatusCode::OK);
        stop.send(()).unwrap();
        tokio::time::timeout(Duration::from_secs(10), server)
            .await
            .expect("the listener stops")
            .unwrap()
            .unwrap();
        assert!(tokio::net::TcpStream::connect(address).await.is_err());
    }
}
