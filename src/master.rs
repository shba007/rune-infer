use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Result, ensure};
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
use crate::telemetry::{RELAY_HEADER, RELAY_METRICS_HEADER, RequestHistory, TraceHistory};
use crate::types::{ApiError, ChatCompletionRequest, ErrorResponse, ModelInfo};

mod live;
mod pool;
mod resolve;
mod session;
pub mod web;

struct Worker {
    inventory: web::InventoryCache,
    instance: Option<String>,
    url: Url,
    api_key: String,
    models: Vec<ModelInfo>,
    #[cfg_attr(not(feature = "master"), allow(dead_code))]
    capacity: Option<WorkerCapacity>,
    active: Arc<AtomicUsize>,
    dispatched: HashMap<String, Instant>,
    expires: Instant,
}

struct Master {
    api_key: String,
    registration_key: Option<String>,
    cloud: ModelRegistry,
    proxy: ProxyService,
    client: reqwest::Client,
    workers: Mutex<HashMap<String, Worker>>,
    next: AtomicUsize,
    request_history: RequestHistory,
    traces: Option<(String, TraceHistory)>,
    pub(crate) logs: web::LogHistory,
}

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
    let trace_key = std::env::var("RUNE_DASHBOARD_TRACE_KEY")
        .ok()
        .filter(|key| !key.trim().is_empty());
    ensure!(
        trace_key
            .as_ref()
            .is_none_or(|key| { key != &api_key && registration_key.as_ref() != Some(key) }),
        "RUNE_DASHBOARD_TRACE_KEY must differ from client and registration keys"
    );
    let logs = web::LogHistory::default();
    logs.register_global();
    Ok(Arc::new(Master {
        api_key,
        registration_key,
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
        next: AtomicUsize::new(0),
        request_history: RequestHistory::default(),
        traces: trace_key.map(|key| (key, TraceHistory::default())),
        logs,
    }))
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
        if let Some((_, traces)) = &master.traces {
            request.extensions_mut().insert(traces.clone());
        }
        return crate::telemetry::request_lifecycle(request, next).await;
    }
    next.run(request).await
}

async fn request_trace(
    State(master): State<Arc<Master>>,
    Path(id): Path<u64>,
    headers: HeaderMap,
) -> Response {
    let Some((key, traces)) = &master.traces else {
        return api_error(
            StatusCode::FORBIDDEN,
            "trace_disabled",
            "Payload capture is disabled on this master",
        );
    };
    if !has_key(&headers, key) {
        return unauthorized();
    }
    match traces.view(id) {
        Some(trace) => ([(header::CACHE_CONTROL, "no-store")], Json(trace)).into_response(),
        None => api_error(
            StatusCode::NOT_FOUND,
            "trace_unavailable",
            "This request is outside the payload capture window",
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
                "status": (record.status != 0).then_some(record.status),
                "latency_ms": record.phase.is_finished().then_some(record.latency_ms),
                "prompt_tokens": (record.prompt_tokens > 0).then_some(record.prompt_tokens),
                "completion_tokens": (record.completion_tokens > 0).then_some(record.completion_tokens),
                "generation_ms": (record.generation_ms > 0).then_some(record.generation_ms),
                "tokens_per_second": record.tokens_per_second(),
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
        master
            .logs
            .push("INFO", "master::workers", format!("Worker {url} left"));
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
    registration
        .models
        .retain(|model| model.installed != Some(false));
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
        let msg = if next_warm.is_empty() {
            format!(
                "Worker {} synced ({} models)",
                id,
                registration.models.len()
            )
        } else {
            format!(
                "Worker {} synced ({} models, warm: {})",
                id,
                registration.models.len(),
                next_warm
            )
        };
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
    workers.insert(
        id,
        Worker {
            instance,
            inventory,
            url,
            api_key: registration.api_key,
            models: registration.models,
            capacity: registration.capacity,
            active,
            dispatched,
            expires: Instant::now() + Duration::from_secs(defaults().worker_lease_seconds.get()),
        },
    );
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
        None => api_error(
            StatusCode::NOT_FOUND,
            "model_not_found",
            "Model is unavailable",
        ),
    }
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

fn select_worker(master: &Master, model: &str) -> Option<Relay> {
    worker_for(master, model, false)
}

fn worker_for(master: &Master, model: &str, live: bool) -> Option<Relay> {
    let mut workers = master
        .workers
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    remove_expired(&mut workers);
    let now = Instant::now();
    let mut ranked: Vec<(&mut Worker, PlacementRank)> = workers
        .values_mut()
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
    let url_str = worker.url.to_string();
    worker.active.fetch_add(1, Ordering::Relaxed);
    worker.dispatched.insert(model.to_string(), now);
    if rank.warm_tier != 0 || rank.would_evict {
        master.logs.push(
            "INFO",
            "master::router",
            format!(
                "Placed {model} -> {url_str} (locality={}, warm_tier={}, would_evict={}, active={})",
                locality_label(rank.locality_rank),
                rank.warm_tier,
                rank.would_evict,
                rank.active_requests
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
    let worker_only = request.headers().contains_key(resolve::WORKER_ONLY_HEADER);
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
    crate::telemetry::set_request_model(&model);
    if let Some(worker) = select_worker(&master, &model) {
        let first = worker.url.clone();
        match forward(
            &master,
            worker,
            &operation,
            &parts.uri,
            &parts.headers,
            body.clone(),
        )
        .await
        {
            Ok(response) => return response,
            Err(_) => {
                // Only a connection failure before sending the body is safe to replay.
                if let Some(next) = select_worker(&master, &model).filter(|w| w.url != first)
                    && let Ok(response) =
                        forward(&master, next, &operation, &parts.uri, &parts.headers, body).await
                {
                    return response;
                }
                return unavailable();
            }
        }
    }
    if !worker_only && operation == "chat/completions" {
        if let Some(cloud) = master.cloud.models.iter().find(|entry| entry.id == model) {
            let Ok(request) = serde_json::from_slice::<ChatCompletionRequest>(&body) else {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request",
                    "Expected an OpenAI-compatible chat request",
                );
            };
            let validator = match crate::api::chat::structured::validator(&request) {
                Ok(validator) => validator,
                Err(message) => {
                    return api_error(StatusCode::BAD_REQUEST, "invalid_json_schema", &message);
                }
            };
            if validator.is_some() && request.stream {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    "unsupported_response_format",
                    "Validated structured output requires a non-streaming request",
                );
            }
            let mut response = master.proxy.execute_chat(cloud, &request).await;
            if let Some(validator) = validator
                .as_ref()
                .filter(|_| response.status().is_success())
            {
                response = crate::api::chat::structured::validate_remote(validator, response).await;
            }
            crate::api::provenance::attach_model_headers(&mut response, cloud);
            return response;
        }
    }
    api_error(
        StatusCode::NOT_FOUND,
        "model_not_found",
        "No worker or cloud provider can serve this model and operation",
    )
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
            format!("Worker {} unreachable; awaiting registration", relay.url),
        );
    }
}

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
            || name.as_str() == "x-no-swap"
            || name.as_str().starts_with("x-rune-")
        {
            request = request.header(name, value);
        }
    }
    if crate::telemetry::wants_model_trace() {
        request = request.header(crate::telemetry::TRACE_REQUEST_HEADER, "1");
    }
    let upstream = match request.send().await {
        Ok(response) => response,
        Err(error) if error.is_connect() => {
            disconnect(master, &worker);
            return Err(error);
        }
        Err(_) => return Ok(unavailable()),
    };
    let status = upstream.status();
    let upstream_headers = upstream.headers().clone();
    if let Some(metrics) = upstream_headers.get(RELAY_METRICS_HEADER) {
        crate::telemetry::observe_relay_metrics(metrics.as_bytes());
    }
    if let Some(trace) = upstream_headers
        .get(crate::telemetry::RELAY_MODEL_TRACE_HEADER)
        .and_then(|value| value.to_str().ok())
    {
        crate::telemetry::observe_model_trace(trace);
    }
    let stream = async_stream::stream! {
        let _lease = worker;
        let mut source = std::pin::pin!(upstream.bytes_stream());
        while let Some(result) = source.next().await {
            yield result;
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
mod tests {
    use super::*;
    use tower::ServiceExt;

    fn fixture() -> Arc<Master> {
        let cloud = ModelRegistry::default();
        Arc::new(Master {
            api_key: "master-key".into(),
            registration_key: Some("registration-key".into()),
            proxy: ProxyService::new(&cloud),
            cloud,
            client: reqwest::Client::new(),
            workers: Mutex::new(HashMap::new()),
            next: AtomicUsize::new(0),
            request_history: RequestHistory::default(),
            traces: Some(("trace-key".into(), TraceHistory::default())),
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
    async fn route_resolver_requires_reviewed_advertised_models_and_honors_latency_bound() {
        let state = fixture();
        let mut model = ModelInfo::new("qwen4-35b-a3b-gsq-rco-iq3-s");
        model.tasks = vec!["text-image-to-text".into()];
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
        let vision = r#"{"operation":"image_chat"}"#;
        assert_eq!(
            resolve("wrong", vision).await.unwrap().status(),
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            resolve(
                "master-key",
                r#"{"operation":"image_chat","max_estimated_latency_ms":1}"#
            )
            .await
            .unwrap()
            .status(),
            StatusCode::SERVICE_UNAVAILABLE
        );
        assert_eq!(
            resolve("master-key", r#"{"operation":"text_chat"}"#)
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
        assert_eq!(response["call"]["path"], "/v1/chat/completions");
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
                    .header(header::AUTHORIZATION, "Bearer master-key")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(restricted.status(), StatusCode::UNAUTHORIZED);
        let capture = router(state)
            .oneshot(
                Request::get(&route)
                    .header(header::AUTHORIZATION, "Bearer trace-key")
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
        worker_task.abort();
        master_task.abort();
    }

    fn worker_entry(url: &str, models: Vec<ModelInfo>, capacity: Option<WorkerCapacity>) -> Worker {
        Worker {
            instance: None,
            inventory: Default::default(),
            url: Url::parse(url).unwrap(),
            api_key: "worker-key".into(),
            models,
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
}
