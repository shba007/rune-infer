//! The worker's browser interface: sign-in, the calls its pages make, its log and the page files.
use std::collections::{HashMap, VecDeque};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use axum::extract::{ConnectInfo, DefaultBodyLimit, Query, Request, State};
use axum::http::{HeaderMap, Method, StatusCode, Uri, header};
use axum::middleware::{Next, from_fn, from_fn_with_state};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::json;
use tracing::field::{Field, Visit};
use tracing::{Event, Level, Subscriber};
use tracing_subscriber::Layer;
use tracing_subscriber::layer::Context;

use crate::api::{AppState, constant_time_eq, interface_routes};
use crate::config::defaults;

/// The folder with the built pages. Without it the worker serves its API only.
pub const UI_DIR_ENV: &str = "RUNE_WORKER_UI_DIR";
// Cookies ignore the port, so this differs from the master's for both to stay signed in on one computer.
const COOKIE: &str = "rune_worker";
const API: &str = "/dashboard/api";
const MAX_LINES: usize = 2000;
const MAX_FAILURES: u32 = 10;
const FAILURE_WINDOW: Duration = Duration::from_secs(60);

#[derive(Clone, Serialize)]
struct Line {
    /// Tells lines apart, so that a page can keep the ones it shows.
    id: u64,
    /// Unix time in milliseconds, for the reader's own clock.
    at: i64,
    level: &'static str,
    message: String,
    /// The worker keeps no request history to link to.
    request_id: Option<u64>,
}

static LINES: LazyLock<Mutex<VecDeque<Line>>> = LazyLock::new(Default::default);
// Starting at the clock keeps numbers growing after a restart, so an open page can ask for newer lines.
static NEXT_LINE: LazyLock<AtomicU64> =
    LazyLock::new(|| AtomicU64::new(chrono::Utc::now().timestamp_millis() as u64));

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poison| poison.into_inner())
}

fn keep(level: &'static str, message: String) {
    let mut lines = lock(&LINES);
    lines.push_back(Line {
        id: NEXT_LINE.fetch_add(1, Ordering::Relaxed),
        at: chrono::Utc::now().timestamp_millis(),
        level,
        message,
        request_id: None,
    });
    if lines.len() > MAX_LINES {
        lines.pop_front();
    }
}

pub(crate) fn clear_log() {
    lock(&LINES).clear();
}

#[derive(Default)]
struct Fields(HashMap<&'static str, String>);

impl Visit for Fields {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        let text = format!("{value:?}");
        self.0
            .insert(field.name(), text.trim_matches('"').to_owned());
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        self.0.insert(field.name(), value.to_owned());
    }
}

impl Fields {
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
                let who = if named { model } else { "The worker" };
                let tokens = match (
                    self.number("prompt_tokens"),
                    self.number("completion_tokens"),
                ) {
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
                let level = match status {
                    499 => "INFO",
                    500.. => "ERROR",
                    _ => "WARN",
                };
                let message =
                    format!("{endpoint} failed{whom} after {took}: {why} (HTTP {status})");
                Some((level, message))
            }
            _ => None,
        }
    }
}

/// Collects the lines the Logs page shows.
pub struct LogLayer;

impl<S: Subscriber> Layer<S> for LogLayer {
    fn on_event(&self, event: &Event<'_>, _context: Context<'_, S>) {
        let meta = event.metadata();
        // Engine output is long and has its own file.
        if *meta.level() > Level::INFO || meta.target() == "llama_server" {
            return;
        }
        let mut fields = Fields::default();
        event.record(&mut fields);
        if fields.text("event") == "request_state" {
            if let Some((level, message)) = fields.outcome() {
                keep(level, message);
            }
            return;
        }
        // The end of a request says the same and more.
        if meta.target() == crate::telemetry::AUDIT_TARGET && fields.number("request_id") > 0 {
            return;
        }
        let mut message = fields.text("message").to_owned();
        for (name, before) in [("model", ": "), ("detail", " — "), ("error", " — ")] {
            let text = fields.text(name);
            if !text.is_empty() {
                message.push_str(before);
                message.push_str(text);
            }
        }
        let level = match *meta.level() {
            Level::ERROR => "ERROR",
            Level::WARN => "WARN",
            _ => "INFO",
        };
        keep(level, message);
    }
}

#[derive(Deserialize)]
pub(crate) struct After {
    after: Option<u64>,
}

pub(crate) async fn read_log(Query(query): Query<After>) -> Response {
    let lines = lock(&LINES);
    let after = query.after.unwrap_or(0);
    let oldest = lines
        .front()
        .map_or_else(|| NEXT_LINE.load(Ordering::Relaxed), |line| line.id);
    let newer: Vec<_> = lines.iter().filter(|line| line.id > after).collect();
    Json(json!({ "logs": newer, "oldest": oldest })).into_response()
}

#[derive(Default)]
struct Sessions {
    tokens: HashMap<String, Instant>,
    failures: HashMap<IpAddr, (u32, Instant)>,
}

#[derive(Clone)]
struct Web {
    state: Arc<AppState>,
    sessions: Arc<Mutex<Sessions>>,
}

/// The sign-in and the calls of the pages, and the pages themselves when they were built.
/// Keep it outside the public API's CORS layer: it trusts a cookie.
pub(crate) fn router(state: AppState, pages: Option<PathBuf>) -> Router {
    let web = Web {
        state: Arc::new(state.clone()),
        sessions: Arc::default(),
    };
    let signed_in = interface_routes(state).layer(from_fn_with_state(web.clone(), authenticate));
    let session = Router::new()
        .route(
            "/session",
            get(|| async { StatusCode::NO_CONTENT })
                .layer(from_fn_with_state(web.clone(), authenticate)),
        )
        .route("/session", post(sign_in).delete(sign_out))
        .with_state(web);
    let router = Router::new().nest(
        API,
        session
            .nest("/v1", signed_in)
            .layer(from_fn(same_origin))
            .layer(DefaultBodyLimit::max(1_100_000)),
    );
    match pages {
        Some(folder) => router.fallback(move |method, uri| page(folder.clone(), method, uri)),
        None => router,
    }
}

async fn same_origin(request: Request, next: Next) -> Response {
    let headers = request.headers();
    let host = headers.get(header::HOST);
    let foreign = headers
        .get("x-rune-dashboard")
        .is_none_or(|value| value != "1")
        || headers
            .get("sec-fetch-site")
            .is_some_and(|value| value != "same-origin")
        || headers.get(header::ORIGIN).is_some_and(|origin| {
            let origin = origin.to_str().ok().and_then(|origin| {
                origin
                    .strip_prefix("https://")
                    .or_else(|| origin.strip_prefix("http://"))
            });
            origin.is_none_or(|origin| host.is_none_or(|host| host != origin))
        });
    if foreign {
        return StatusCode::FORBIDDEN.into_response();
    }
    let mut response = next.run(request).await;
    response.headers_mut().insert(
        header::CACHE_CONTROL,
        header::HeaderValue::from_static("no-store"),
    );
    response
}

fn token(headers: &HeaderMap) -> Option<&str> {
    headers
        .get_all(header::COOKIE)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|cookies| cookies.split(';'))
        .find_map(|pair| {
            let (name, value) = pair.trim().split_once('=')?;
            (name == COOKIE).then_some(value)
        })
}

fn refused(status: StatusCode, code: &str, message: &str) -> Response {
    (
        status,
        Json(json!({ "error": { "message": message, "code": code } })),
    )
        .into_response()
}

fn unauthorized() -> Response {
    refused(
        StatusCode::UNAUTHORIZED,
        "invalid_api_key",
        "Invalid or expired API key.",
    )
}

async fn authenticate(State(web): State<Web>, request: Request, next: Next) -> Response {
    let valid = token(request.headers()).is_some_and(|token| {
        lock(&web.sessions)
            .tokens
            .get(token)
            .is_some_and(|until| *until > Instant::now())
    });
    if valid {
        next.run(request).await
    } else {
        unauthorized()
    }
}

#[derive(Deserialize)]
struct SignIn {
    remember: bool,
}

fn cookie(headers: &HeaderMap, token: &str, age: Option<u64>) -> Response {
    let https = headers
        .get(header::ORIGIN)
        .is_some_and(|value| value.as_bytes().starts_with(b"https://"));
    let secure = if https { "; Secure" } else { "" };
    let lifetime = age
        .map(|seconds| format!("; Max-Age={seconds}"))
        .unwrap_or_default();
    let value =
        format!("{COOKIE}={token}; Path={API}; HttpOnly; SameSite=Strict{secure}{lifetime}");
    (StatusCode::NO_CONTENT, [(header::SET_COOKIE, value)]).into_response()
}

async fn sign_in(State(web): State<Web>, request: Request) -> Response {
    let address = request
        .extensions()
        .get::<ConnectInfo<SocketAddr>>()
        .map_or(IpAddr::V4(Ipv4Addr::UNSPECIFIED), |info| info.0.ip());
    let headers = request.headers().clone();
    let now = Instant::now();
    if let Some((count, until)) = lock(&web.sessions).failures.get(&address)
        && *count >= MAX_FAILURES
        && *until > now
    {
        let wait = until.duration_since(now).as_secs() + 1;
        let mut response = refused(
            StatusCode::TOO_MANY_REQUESTS,
            "too_many_attempts",
            "Too many failed sign-ins. Try again in a minute.",
        );
        response
            .headers_mut()
            .insert(header::RETRY_AFTER, wait.into());
        return response;
    }
    let Some(expected) = web.state.config().server.effective_api_key() else {
        return refused(
            StatusCode::FORBIDDEN,
            "no_api_key",
            "Set RUNE_WORKER_KEY or RUNE_API_KEY on this worker to use its interface.",
        );
    };
    let given = headers
        .get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("Bearer "));
    if !given.is_some_and(|key| constant_time_eq(key.trim(), expected.trim())) {
        let mut sessions = lock(&web.sessions);
        sessions.failures.retain(|_, (_, until)| *until > now);
        sessions
            .failures
            .entry(address)
            .or_insert((0, now + FAILURE_WINDOW))
            .0 += 1;
        return unauthorized();
    }
    let Ok(body) = axum::body::to_bytes(request.into_body(), 1024).await else {
        return StatusCode::BAD_REQUEST.into_response();
    };
    let Ok(SignIn { remember }) = serde_json::from_slice(&body) else {
        return refused(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            "Say whether to remember this sign-in",
        );
    };
    let mut bytes = [0_u8; 32];
    if getrandom::fill(&mut bytes).is_err() {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    }
    let id = hex::encode(bytes);
    let age = defaults().dashboard_session_seconds.get();
    let mut sessions = lock(&web.sessions);
    sessions
        .tokens
        .retain(|key, until| *until > now && Some(key.as_str()) != token(&headers));
    if sessions.tokens.len() >= defaults().dashboard_max_sessions.get()
        && let Some(oldest) = sessions
            .tokens
            .iter()
            .min_by_key(|(_, until)| **until)
            .map(|(key, _)| key.clone())
    {
        sessions.tokens.remove(&oldest);
    }
    sessions
        .tokens
        .insert(id.clone(), now + Duration::from_secs(age));
    cookie(&headers, &id, remember.then_some(age))
}

async fn sign_out(State(web): State<Web>, headers: HeaderMap) -> Response {
    if let Some(token) = token(&headers) {
        lock(&web.sessions).tokens.remove(token);
    }
    cookie(&headers, "", Some(0))
}

/// A file of the built pages. Any other address is one of the pages, which the browser draws.
async fn page(folder: PathBuf, method: Method, uri: Uri) -> Response {
    let path = uri.path().trim_start_matches('/');
    let of_the_api = ["v1", "health", "dashboard/api"]
        .iter()
        .any(|root| path == *root || path.starts_with(&format!("{root}/")));
    if of_the_api || !matches!(method, Method::GET | Method::HEAD) {
        return StatusCode::NOT_FOUND.into_response();
    }
    // Nothing but plain names, so that an address cannot leave the folder.
    let inside = Path::new(path)
        .components()
        .all(|part| matches!(part, Component::Normal(_)));
    let asset = path.starts_with("assets/");
    let file = if inside && !path.is_empty() {
        folder.join(path)
    } else {
        folder.join("index.html")
    };
    let (file, bytes) = match tokio::fs::read(&file).await {
        Ok(bytes) => (file, bytes),
        Err(_) if asset => return StatusCode::NOT_FOUND.into_response(),
        Err(_) => {
            let index = folder.join("index.html");
            match tokio::fs::read(&index).await {
                Ok(bytes) => (index, bytes),
                Err(_) => return StatusCode::NOT_FOUND.into_response(),
            }
        }
    };
    let kind = match file.extension().and_then(|extension| extension.to_str()) {
        Some("html") => "text/html; charset=utf-8",
        Some("js") => "text/javascript; charset=utf-8",
        Some("css") => "text/css; charset=utf-8",
        Some("svg") => "image/svg+xml",
        Some("png") => "image/png",
        Some("woff2") => "font/woff2",
        _ => "application/octet-stream",
    };
    // Built assets carry a fingerprint in their name, so only the page itself is asked for again.
    let cache = if asset {
        "public, max-age=31536000, immutable"
    } else {
        "no-cache"
    };
    (
        [
            (header::CONTENT_TYPE, kind),
            (header::CACHE_CONTROL, cache),
            (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
        ],
        bytes,
    )
        .into_response()
}

#[cfg(test)]
#[path = "web_tests.rs"]
mod tests;
