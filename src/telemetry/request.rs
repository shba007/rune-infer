use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering},
};
use std::time::Instant;

use super::{EngineTimings, RequestPhase, RequestRecord};
use axum::body::Body;
use axum::extract::Request;
use axum::middleware::Next;
use axum::response::Response;
use base64::Engine;
use tokio_stream::StreamExt;

pub(crate) type DashboardEvents = tokio::sync::mpsc::Sender<super::UiEvent>;
pub(crate) const RELAY_HEADER: &str = "x-rune-master-relay";
pub(crate) const RELAY_METRICS_HEADER: &str = "x-rune-relay-metrics";
pub(crate) const RELAY_MODEL_TRACE_HEADER: &str = "x-rune-relay-model-trace";
pub(crate) const RELAY_TIMINGS_HEADER: &str = "x-rune-relay-timings";
pub(crate) const MODEL_TRACE_COMMENT: &str = "rune-model-trace ";
pub(super) const CAPTURED_MODEL_BYTES: usize = 64 * 1024;
const METRICS_COMMENT: &str = "rune-metrics ";
// Separate from the metrics line so that older masters keep reading that one.
const TIMINGS_COMMENT: &str = "rune-timings ";
type Context = Arc<RequestContext>;

struct RequestContext {
    record: Mutex<RequestRecord>,
    dashboard: Option<DashboardEvents>,
    relay: bool,
    model_trace: Mutex<Option<String>>,
}

impl RequestContext {
    fn tracks_metrics(&self) -> bool {
        self.dashboard.is_some()
    }

    fn emit(&self, record: &RequestRecord) {
        if let Some(events) = &self.dashboard {
            let _ = events.try_send(super::UiEvent::Request(record.clone()));
        }
        emit(record);
    }
}
tokio::task_local! { static CURRENT: Context; }
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

fn update(f: impl FnOnce(&RequestContext, &mut RequestRecord)) -> u64 {
    CURRENT
        .try_with(|context| {
            let mut record = context.record.lock().unwrap_or_else(|e| e.into_inner());
            f(context, &mut record);
            record.id
        })
        .unwrap_or(0)
}

pub(crate) fn set_request_model(model: &str) {
    update(|context, r| {
        r.model = model.to_string();
        context.emit(r);
    });
}

pub(super) fn completion(
    model: &str,
    latency: u128,
    prompt: u32,
    output: u32,
    generation: u128,
) -> u64 {
    update(|_, r| {
        r.model = model.to_string();
        r.latency_ms = latency as u64;
        r.prompt_tokens = prompt;
        r.completion_tokens = output;
        r.generation_ms = generation as u64;
    })
}

pub(super) fn failure(model: &str, status: u16, latency: u128, error: &str) -> u64 {
    update(|_, r| {
        r.model = model.to_string();
        r.status = status;
        r.latency_ms = latency as u64;
        r.error = Some(error.to_string());
    })
}

pub(crate) fn spawn_blocking<F, R>(f: F) -> tokio::task::JoinHandle<R>
where
    F: FnOnce() -> R + Send + 'static,
    R: Send + 'static,
{
    let context = CURRENT.try_with(Clone::clone).ok();
    let dispatcher = tracing::dispatcher::get_default(Clone::clone);
    tokio::task::spawn_blocking(move || {
        tracing::dispatcher::with_default(&dispatcher, || match context {
            Some(context) => CURRENT.sync_scope(context, f),
            None => f(),
        })
    })
}

fn emit(r: &RequestRecord) {
    let phase = match r.phase {
        RequestPhase::Incoming => "incoming",
        RequestPhase::Processing => "processing",
        RequestPhase::Succeeded => "succeeded",
        RequestPhase::Failed => "failed",
    };
    tracing::info!(target: "audit", event = "request_state", request_id = r.id,
        phase, endpoint = %r.endpoint, model = %r.model, status = r.status, latency_ms = r.latency_ms,
        prompt_tokens = r.prompt_tokens, completion_tokens = r.completion_tokens,
        generation_ms = r.generation_ms, error = r.error.as_deref().unwrap_or(""),
        error_code = r.error_code.as_deref().unwrap_or(""),
        "Request state changed");
}

fn read_timings(timings: &serde_json::Value) -> Option<EngineTimings> {
    let number = |name| {
        timings
            .get(name)
            .and_then(serde_json::Value::as_f64)
            .filter(|value| value.is_finite() && *value > 0.0)
            .map_or(0, |value| {
                value.round().clamp(1.0, f64::from(u32::MAX)) as u32
            })
    };
    let result = EngineTimings {
        prompt_tokens: number("prompt_n"),
        prompt_ms: number("prompt_ms"),
        decode_ms: number("predicted_ms"),
    };
    (result != EngineTimings::default()).then_some(result)
}

/// Records the `timings` object of a llama-server reply for the current request.
pub(crate) fn record_engine_timings(timings: Option<&serde_json::Value>) {
    if let Some(timings) = timings.and_then(read_timings) {
        update(|_, record| record.timings = Some(timings));
    }
}

/// A short protocol identifier such as `length` or `context_length_exceeded`.
fn identifier(value: Option<&serde_json::Value>) -> Option<String> {
    value
        .and_then(serde_json::Value::as_str)
        .filter(|text| {
            !text.is_empty()
                && text.len() <= 64
                && text
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || b"_-.".contains(&byte))
        })
        .map(str::to_owned)
}

fn observe_reply(context: &RequestContext, value: &serde_json::Value) {
    if !context.tracks_metrics() {
        return;
    }
    let finish_reason = identifier(value.pointer("/choices/0/finish_reason"));
    let error_code = identifier(value.pointer("/error/code"));
    let timings = value.get("timings").and_then(read_timings);
    {
        let mut record = context.record.lock().unwrap_or_else(|e| e.into_inner());
        if finish_reason.is_some() {
            record.finish_reason = finish_reason;
        }
        if error_code.is_some() {
            record.error_code = error_code;
        }
        if timings.is_some() {
            record.timings = timings;
        }
    }
    let Some(usage) = value.get("usage") else {
        return;
    };
    let tokens = |name| {
        usage
            .get(name)
            .and_then(serde_json::Value::as_u64)
            .and_then(|count| u32::try_from(count).ok())
    };
    let mut record = context.record.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(count) = tokens("prompt_tokens") {
        record.prompt_tokens = count;
    }
    if let Some(count) = tokens("completion_tokens") {
        record.completion_tokens = count;
    }
    if let Some(count) = usage
        .pointer("/prompt_tokens_details/cached_tokens")
        .and_then(serde_json::Value::as_u64)
        .and_then(|count| u32::try_from(count).ok())
    {
        record.cached_tokens = Some(count);
    }
    if let Some(ms) = value
        .pointer("/timings/predicted_ms")
        .and_then(serde_json::Value::as_f64)
        .filter(|ms| ms.is_finite() && *ms > 0.0)
    {
        record.generation_ms = ms.round().max(1.0) as u64;
    }
}

fn record_metrics(record: &RequestRecord) -> String {
    serde_json::json!([
        record.prompt_tokens,
        record.completion_tokens,
        record.generation_ms
    ])
    .to_string()
}

pub(crate) fn relay_metrics() -> Option<String> {
    let context = CURRENT.try_with(Clone::clone).ok()?;
    if !context.relay {
        return None;
    }
    let record = context.record.lock().unwrap_or_else(|e| e.into_inner());
    Some(format!("{METRICS_COMMENT}{}", record_metrics(&record)))
}

pub(crate) fn relay_timings() -> Option<String> {
    let context = CURRENT.try_with(Clone::clone).ok()?;
    if !context.relay {
        return None;
    }
    let record = context.record.lock().unwrap_or_else(|e| e.into_inner());
    let timings = record.timings?;
    Some(format!("{TIMINGS_COMMENT}{}", encode_timings(timings)))
}

fn encode_timings(timings: EngineTimings) -> String {
    serde_json::json!([timings.prompt_tokens, timings.prompt_ms, timings.decode_ms]).to_string()
}

fn read_relay_timings(context: &RequestContext, bytes: &[u8]) {
    if context.tracks_metrics()
        && let Ok((prompt_tokens, prompt_ms, decode_ms)) =
            serde_json::from_slice::<(u32, u32, u32)>(bytes)
    {
        context
            .record
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .timings = Some(EngineTimings {
            prompt_tokens,
            prompt_ms,
            decode_ms,
        });
    }
}

pub(crate) fn record_model_trace(value: Option<&serde_json::Value>) {
    let _ = CURRENT.try_with(|context| {
        if !context.relay {
            return;
        }
        let encoded = value
            .and_then(|value| serde_json::to_vec(value).ok())
            .filter(|bytes| bytes.len() <= CAPTURED_MODEL_BYTES)
            .map(|bytes| base64::engine::general_purpose::STANDARD.encode(bytes));
        if let Some(encoded) = encoded {
            *context
                .model_trace
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = Some(encoded);
        }
    });
}

pub(crate) fn relay_model_trace() -> Option<String> {
    CURRENT
        .try_with(|context| {
            if context.relay {
                return context
                    .model_trace
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone();
            }
            None
        })
        .ok()
        .flatten()
}

fn read_relay_metrics(context: &RequestContext, bytes: &[u8]) {
    if context.tracks_metrics()
        && let Ok((prompt, output, generation)) = serde_json::from_slice::<(u32, u32, u64)>(bytes)
    {
        let mut record = context.record.lock().unwrap_or_else(|e| e.into_inner());
        record.prompt_tokens = prompt;
        record.completion_tokens = output;
        record.generation_ms = generation;
    }
}

struct Lifecycle {
    context: Context,
    started: Instant,
    status: u16,
    finished: bool,
}

impl Lifecycle {
    fn finish(&mut self, status: u16) {
        if self.finished {
            return;
        }
        self.finished = true;
        let mut r = self
            .context
            .record
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if r.status < 400 {
            r.status = status;
        }
        r.latency_ms = self.started.elapsed().as_millis() as u64;
        if r.status >= 400 && r.error.is_none() {
            r.error = Some(if r.status == 499 {
                "Client disconnected".to_string()
            } else {
                axum::http::StatusCode::from_u16(r.status)
                    .ok()
                    .and_then(|s| s.canonical_reason())
                    .unwrap_or("Request failed")
                    .to_string()
            });
        }
        r.phase = if r.status >= 400 || r.error.is_some() {
            RequestPhase::Failed
        } else {
            RequestPhase::Succeeded
        };
        self.context.emit(&r);
    }
}

impl Drop for Lifecycle {
    fn drop(&mut self) {
        self.finish(499);
    }
}

pub(crate) async fn request_lifecycle(req: Request, next: Next) -> Response {
    if req.method() != axum::http::Method::POST {
        return next.run(req).await;
    }
    let record = RequestRecord {
        id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
        phase: RequestPhase::Incoming,
        ts: super::now_ts(),
        endpoint: req.uri().path().to_owned(),
        model: req.uri().path().to_string(),
        status: 0,
        latency_ms: 0,
        prompt_tokens: 0,
        completion_tokens: 0,
        generation_ms: 0,
        error: None,
        finish_reason: None,
        error_code: None,
        timings: None,
        started_ms: chrono::Utc::now().timestamp_millis(),
        first_token_ms: None,
        cached_tokens: None,
    };
    let context = Arc::new(RequestContext {
        model_trace: Mutex::new(None),
        record: Mutex::new(record),
        dashboard: req.extensions().get::<DashboardEvents>().cloned(),
        relay: req
            .headers()
            .get(RELAY_HEADER)
            .is_some_and(|value| value == "1"),
    });
    let mut lifecycle = Lifecycle {
        context: context.clone(),
        started: Instant::now(),
        status: 200,
        finished: false,
    };
    {
        let mut r = context.record.lock().unwrap_or_else(|e| e.into_inner());
        context.emit(&r);
        r.phase = RequestPhase::Processing;
        context.emit(&r);
    }
    let response = CURRENT.scope(context.clone(), next.run(req)).await;
    lifecycle.status = response.status().as_u16();
    if let Some(model) = response
        .headers()
        .get("x-model-served")
        .and_then(|v| v.to_str().ok())
    {
        let mut record = context.record.lock().unwrap_or_else(|e| e.into_inner());
        record.model = model.to_string();
        context.emit(&record);
    }
    let (mut parts, body) = response.into_parts();
    let content_type = parts
        .headers
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|h| h.to_str().ok())
        .unwrap_or_default();
    let is_sse = content_type.starts_with("text/event-stream");
    // Error bodies are observed too, for their `error.code`.
    let observe_json = context.tracks_metrics() && content_type.starts_with("application/json");
    if context.relay && parts.status.is_success() && !is_sse {
        let record = context.record.lock().unwrap_or_else(|e| e.into_inner());
        if let Ok(value) = record_metrics(&record).parse() {
            parts.headers.insert(RELAY_METRICS_HEADER, value);
        }
        if let Some(value) = record
            .timings
            .and_then(|timings| encode_timings(timings).parse().ok())
        {
            parts.headers.insert(RELAY_TIMINGS_HEADER, value);
        }
        if let Some(value) = context
            .model_trace
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_deref()
            .and_then(|value| value.parse().ok())
        {
            parts.headers.insert(RELAY_MODEL_TRACE_HEADER, value);
        }
    }
    if !is_sse && lifecycle.status >= 400 {
        context
            .record
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .status = lifecycle.status;
    }
    let stream = async_stream::stream! {
        let mut lifecycle = lifecycle;
        let mut body = body.into_data_stream();
        let mut line = Vec::new();
        let mut json = observe_json.then(Vec::new);
        const DASHBOARD_JSON_BYTES: usize = 1_048_576;
        while let Some(chunk) = body.next().await {
            match chunk {
                Ok(bytes) => {
                    if let Some(buffer) = json.as_mut() {
                        if buffer.len().saturating_add(bytes.len()) <= DASHBOARD_JSON_BYTES {
                            buffer.extend_from_slice(&bytes);
                        } else {
                            json = None;
                        }
                    }
                    if is_sse {
                        for byte in bytes.iter().copied() {
                            if byte == b'\n' {
                                if let Some(data) = line.strip_prefix(b"data:") {
                                    if let Ok(value) = serde_json::from_slice::<serde_json::Value>(data) {
                                        observe_reply(&context, &value);
                                        if value.get("error").is_some() {
                                            let mut r = context.record.lock().unwrap_or_else(|e| e.into_inner());
                                            if r.status < 400 {
                                                r.status = if value.pointer("/error/code").and_then(serde_json::Value::as_str)
                                                    == Some("context_length_exceeded") { 413 } else { 500 };
                                            }
                                            if r.error.is_none() {
                                                r.error = Some("Stream reported an error".into());
                                            }
                                        }
                                    }
                                } else if let Some(comment) = line.strip_prefix(b": ")
                                    && let Some(metrics) = comment.strip_prefix(METRICS_COMMENT.as_bytes())
                                {
                                    read_relay_metrics(&context, metrics);
                                } else if let Some(comment) = line.strip_prefix(b": ")
                                    && let Some(timings) = comment.strip_prefix(TIMINGS_COMMENT.as_bytes())
                                {
                                    read_relay_timings(&context, timings);
                                }
                                line.clear();
                            } else if line.len() < 65_536 { line.push(byte); }
                        }
                    }
                    yield Ok::<_, axum::Error>(bytes);
                }
                Err(error) => { lifecycle.finish(500); yield Err(error); return; }
            }
        }
        if let Some(json) = json
            && let Ok(value) = serde_json::from_slice(&json)
        {
            observe_reply(&context, &value);
        }
        lifecycle.finish(lifecycle.status);
    };
    let body = Body::from_stream(stream);
    Response::from_parts(parts, body)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::telemetry::{EventLayer, UiEvent};
    use axum::{
        Router,
        body::{Bytes, to_bytes},
        http::StatusCode,
        routing::post,
    };
    use tower::ServiceExt;
    use tracing::instrument::WithSubscriber;
    use tracing_subscriber::layer::SubscriberExt;

    fn requests(rx: &mut tokio::sync::mpsc::UnboundedReceiver<UiEvent>) -> Vec<RequestRecord> {
        let mut records = Vec::new();
        while let Ok(event) = rx.try_recv() {
            if let UiEvent::Request(r) = event {
                records.push(r);
            }
        }
        records
    }

    fn req(path: &str) -> Request {
        Request::builder()
            .method("POST")
            .uri(path)
            .body(Body::empty())
            .unwrap()
    }

    #[tokio::test]
    async fn incoming_is_emitted_before_handler_finishes_and_worker_stats_stay_correlated() {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let subscriber = tracing_subscriber::registry().with(EventLayer::new(tx));
        let notify = Arc::new(tokio::sync::Notify::new());
        let gate = notify.clone();
        let app = Router::new()
            .route(
                "/ok",
                post(move || async move {
                    set_request_model("same-model");
                    gate.notified().await;
                    spawn_blocking(|| super::super::record_completion("same-model", 20, 17, 23, 5))
                        .await
                        .unwrap();
                    "ok"
                }),
            )
            .layer(axum::middleware::from_fn(request_lifecycle));
        let task = tokio::spawn(
            async move {
                let response = app.oneshot(req("/ok")).await.unwrap();
                to_bytes(response.into_body(), 1024).await.unwrap()
            }
            .with_subscriber(subscriber),
        );
        let mut phases = Vec::new();
        let mut id = None;
        while phases.len() < 2 {
            if let UiEvent::Request(record) = rx.recv().await.unwrap() {
                assert_eq!(*id.get_or_insert(record.id), record.id);
                phases.push(record.phase);
            }
        }
        assert_eq!(phases, [RequestPhase::Incoming, RequestPhase::Processing]);
        assert!(!task.is_finished());
        notify.notify_one();
        assert_eq!(task.await.unwrap(), "ok");
        let records = requests(&mut rx);
        let final_records: Vec<_> = records.iter().filter(|r| r.phase.is_finished()).collect();
        assert_eq!(final_records.len(), 1);
        let r = final_records[0];
        assert_eq!(Some(r.id), id);
        assert_eq!(r.phase, RequestPhase::Succeeded);
        assert_eq!(r.model, "same-model");
        assert_eq!(
            (r.prompt_tokens, r.completion_tokens, r.generation_ms),
            (17, 23, 5)
        );
    }

    #[tokio::test]
    async fn early_refusals_and_concurrent_requests_have_distinct_ids() {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let subscriber = tracing_subscriber::registry().with(EventLayer::new(tx));
        async {
            let app = Router::new()
                .route("/reject", post(|| async { StatusCode::BAD_REQUEST }))
                .layer(axum::middleware::from_fn(request_lifecycle));
            let run = |app: Router| async move {
                let response = app.oneshot(req("/reject")).await.unwrap();
                to_bytes(response.into_body(), 1024).await.unwrap();
            };
            tokio::join!(run(app.clone()), run(app));
        }
        .with_subscriber(subscriber)
        .await;
        let records = requests(&mut rx);
        let final_records: Vec<_> = records.iter().filter(|r| r.phase.is_finished()).collect();
        assert_eq!(final_records.len(), 2);
        assert_ne!(final_records[0].id, final_records[1].id);
        assert!(
            final_records
                .iter()
                .all(|r| r.phase == RequestPhase::Failed && r.status == 400)
        );
    }

    #[tokio::test]
    async fn stream_headers_do_not_finish_and_dropping_body_reports_disconnect() {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let subscriber = tracing_subscriber::registry().with(EventLayer::new(tx));
        async {
            let app = Router::new()
                .route(
                    "/stream",
                    post(|| async {
                        Response::builder()
                            .header("content-type", "text/event-stream")
                            .body(Body::from_stream(tokio_stream::pending::<
                                Result<Bytes, std::convert::Infallible>,
                            >()))
                            .unwrap()
                    }),
                )
                .layer(axum::middleware::from_fn(request_lifecycle));
            let response = app.oneshot(req("/stream")).await.unwrap();
            let initial = requests(&mut rx);
            assert_eq!(initial.len(), 2);
            assert!(!initial.iter().any(|r| r.phase.is_finished()));
            drop(response);
        }
        .with_subscriber(subscriber)
        .await;
        let final_records = requests(&mut rx);
        assert_eq!(final_records.len(), 1);
        assert_eq!(final_records[0].phase, RequestPhase::Failed);
        assert_eq!(final_records[0].status, 499);
    }

    async fn last_record(route: Response) -> RequestRecord {
        let (events, mut rx) = tokio::sync::mpsc::channel(16);
        let reply = Arc::new(Mutex::new(Some(route)));
        let app = Router::new()
            .route(
                "/reply",
                post(move || async move { reply.lock().unwrap().take().unwrap() }),
            )
            .layer(axum::middleware::from_fn(request_lifecycle));
        let mut request = req("/reply");
        request.extensions_mut().insert::<DashboardEvents>(events);
        let response = app.oneshot(request).await.unwrap();
        to_bytes(response.into_body(), 4096).await.unwrap();
        let mut last = None;
        while let Ok(UiEvent::Request(record)) = rx.try_recv() {
            last = Some(record);
        }
        last.expect("request record")
    }

    #[tokio::test]
    async fn streamed_finish_reason_and_relayed_timings_are_recorded() {
        let record = last_record(
            Response::builder()
                .header("content-type", "text/event-stream")
                .body(Body::from(concat!(
                    ": rune-metrics [100,50,900]\n\n",
                    ": rune-timings [80,400,500]\n\n",
                    "data: {\"choices\":[{\"delta\":{},\"finish_reason\":null}]}\n\n",
                    "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"length\"}]}\n\n",
                    "data: [DONE]\n\n",
                )))
                .unwrap(),
        )
        .await;
        assert_eq!(record.finish_reason.as_deref(), Some("length"));
        assert_eq!(record.error_code, None);
        let timings = record.timings.unwrap();
        assert_eq!(timings.prompt_tokens_per_second(), Some(200.0));
        assert_eq!(record.decode_ms(), 500);
        assert_eq!(record.tokens_per_second(), Some(100.0));
    }

    #[tokio::test]
    async fn error_replies_record_their_code_without_the_message() {
        let record = last_record(
            Response::builder()
                .status(413)
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"error":{"message":"private","code":"context_length_exceeded"}}"#,
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(record.status, 413);
        assert_eq!(
            record.error_code.as_deref(),
            Some("context_length_exceeded")
        );
        assert_eq!(record.error.as_deref(), Some("Payload Too Large"));
        assert_eq!(record.finish_reason, None);
        assert_eq!(record.timings, None);
    }

    #[test]
    fn engine_timings_ignore_missing_or_invalid_values() {
        assert_eq!(read_timings(&serde_json::json!({})), None);
        assert_eq!(
            read_timings(&serde_json::json!({"prompt_n": 7, "prompt_ms": 0.4, "predicted_ms": -1})),
            Some(EngineTimings {
                prompt_tokens: 7,
                prompt_ms: 1,
                decode_ms: 0,
            })
        );
        assert_eq!(identifier(Some(&serde_json::json!("bad code\n"))), None);
    }

    #[tokio::test]
    async fn split_sse_error_is_failed_even_after_http_200() {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let subscriber = tracing_subscriber::registry().with(EventLayer::new(tx));
        async {
            let app = Router::new()
                .route(
                    "/stream",
                    post(|| async {
                        let chunks = [
                            "data: {\"err",
                            "or\":{\"message\":\"failed\"}}\n\n",
                            "data: [DONE]\n\n",
                        ];
                        Response::builder()
                            .header("content-type", "text/event-stream")
                            .body(Body::from_stream(tokio_stream::iter(
                                chunks.map(|s| Ok::<_, std::convert::Infallible>(Bytes::from(s))),
                            )))
                            .unwrap()
                    }),
                )
                .layer(axum::middleware::from_fn(request_lifecycle));
            let response = app.oneshot(req("/stream")).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            to_bytes(response.into_body(), 1024).await.unwrap();
        }
        .with_subscriber(subscriber)
        .await;
        let records = requests(&mut rx);
        let final_records: Vec<_> = records.iter().filter(|r| r.phase.is_finished()).collect();
        assert_eq!(final_records.len(), 1);
        assert_eq!(final_records[0].phase, RequestPhase::Failed);
        assert_eq!(final_records[0].status, 500);
    }
}
