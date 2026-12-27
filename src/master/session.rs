//! Browser-only credentials. The public API and trace endpoints never accept these cookies.
use super::{Master, defaults, has_key, unauthorized, web};
use axum::{
    Json, Router,
    extract::{Request, State},
    http::{HeaderMap, StatusCode, header},
    middleware::{Next, from_fn_with_state},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

const COOKIE: &str = "rune_dashboard";
const PATH: &str = "/dashboard/api";

#[derive(Clone)]
struct Sessions {
    master: Arc<Master>,
    tokens: Arc<Mutex<HashMap<String, Instant>>>,
}

pub(super) fn router(master: Arc<Master>) -> Router<Arc<Master>> {
    let sessions = Sessions {
        master,
        tokens: Default::default(),
    };
    // Keep this allowlist outside the public API's permissive CORS layer.
    web::management()
        .route("/v1/models", get(super::models))
        .route("/v1/workers", get(super::workers))
        .route("/v1/telemetry", get(super::telemetry))
        .route("/v1/telemetry/{id}/trace", get(super::request_trace))
        .route("/session", get(|| async { StatusCode::NO_CONTENT }))
        .route_layer(from_fn_with_state(sessions.clone(), authenticate))
        .merge(
            Router::new()
                .route("/session", post(login).delete(logout))
                .with_state(sessions),
        )
        .layer(axum::middleware::from_fn(same_origin))
        .layer(axum::extract::DefaultBodyLimit::max(
            defaults().relay_max_body_bytes.get(),
        ))
}

async fn same_origin(request: Request, next: Next) -> Response {
    let headers = request.headers();
    if headers.get("x-rune-dashboard").is_none_or(|v| v != "1")
        || headers
            .get("sec-fetch-site")
            .is_some_and(|v| v != "same-origin")
        || headers.get(header::ORIGIN).is_some_and(|origin| {
            let Ok(origin) = origin.to_str() else {
                return true;
            };
            let Some(host) = origin
                .strip_prefix("https://")
                .or_else(|| origin.strip_prefix("http://"))
            else {
                return true;
            };
            headers.get(header::HOST).is_none_or(|value| value != host)
        })
    {
        return StatusCode::FORBIDDEN.into_response();
    }
    let mut response = next.run(request).await;
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, "no-store".parse().unwrap());
    response
}

fn token(headers: &HeaderMap) -> Option<&str> {
    headers
        .get_all(header::COOKIE)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|s| s.split(';'))
        .find_map(|pair| {
            let (key, value) = pair.trim().split_once('=')?;
            (key == COOKIE).then_some(value)
        })
}

async fn authenticate(
    State(sessions): State<Sessions>,
    mut request: Request,
    next: Next,
) -> Response {
    let Some(id) = token(request.headers()) else {
        return unauthorized();
    };
    let valid = sessions
        .tokens
        .lock()
        .is_ok_and(|tokens| tokens.get(id).is_some_and(|until| *until > Instant::now()));
    if !valid {
        return unauthorized();
    }
    // Only the explicitly mounted dashboard handlers receive the existing internal credential.
    request.headers_mut().remove(header::COOKIE);
    let Ok(mut key) = sessions.master.api_key.parse::<axum::http::HeaderValue>() else {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };
    key.set_sensitive(true);
    request.headers_mut().insert("x-api-key", key);
    next.run(request).await
}

#[derive(serde::Deserialize)]
struct Login {
    remember: bool,
}

fn cookie(headers: &HeaderMap, id: &str, age: Option<u64>) -> Response {
    let secure = if headers
        .get(header::ORIGIN)
        .is_some_and(|v| v.as_bytes().starts_with(b"https://"))
    {
        "; Secure"
    } else {
        ""
    };
    let lifetime = age.map(|n| format!("; Max-Age={n}")).unwrap_or_default();
    let value = format!("{COOKIE}={id}; Path={PATH}; HttpOnly; SameSite=Strict{secure}{lifetime}");
    (StatusCode::NO_CONTENT, [(header::SET_COOKIE, value)]).into_response()
}

async fn login(
    State(sessions): State<Sessions>,
    headers: HeaderMap,
    Json(input): Json<Login>,
) -> Response {
    if !has_key(&headers, &sessions.master.api_key) {
        return unauthorized();
    }
    let mut bytes = [0_u8; 32];
    if getrandom::fill(&mut bytes).is_err() {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    }
    let id = hex::encode(bytes);
    let now = Instant::now();
    let ttl = defaults().dashboard_session_seconds.get();
    let Ok(mut tokens) = sessions.tokens.lock() else {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };
    tokens.retain(|key, until| *until > now && Some(key.as_str()) != token(&headers));
    if tokens.len() >= defaults().dashboard_max_sessions.get()
        && let Some(oldest) = tokens
            .iter()
            .min_by_key(|(_, until)| **until)
            .map(|(k, _)| k.clone())
    {
        tokens.remove(&oldest);
    }
    tokens.insert(id.clone(), now + Duration::from_secs(ttl));
    cookie(&headers, &id, input.remember.then_some(ttl))
}

async fn logout(State(sessions): State<Sessions>, headers: HeaderMap) -> Response {
    if let Some(id) = token(&headers) {
        let Ok(mut tokens) = sessions.tokens.lock() else {
            return StatusCode::INTERNAL_SERVER_ERROR.into_response();
        };
        tokens.remove(id);
    }
    cookie(&headers, "", Some(0))
}
