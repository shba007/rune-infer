use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Router;
use axum::body::{Body, to_bytes};
use axum::extract::Request;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::Response;
use axum::routing::post;
use serde_json::{Value, json};
use tower::ServiceExt;

use super::super::tests::fixture;
use super::super::{Master, router};
use super::{PLACEMENT_HEADER, SENSITIVE_HEADER, resolve};
use crate::proxy::ProxyService;
use crate::routing::{REGISTRATION_PATH, Registration};
use crate::types::ModelInfo;

#[derive(Clone, Copy)]
enum Reply {
    Answer(StatusCode),
    /// One whole event, half of another, then a dropped connection.
    BrokenStream,
}

#[derive(Default)]
struct Seen(Mutex<Vec<(HeaderMap, String)>>);

impl Seen {
    fn count(&self) -> usize {
        self.0.lock().unwrap().len()
    }

    fn body(&self, index: usize) -> String {
        self.0.lock().unwrap()[index].1.clone()
    }

    fn header(&self, index: usize, name: &str) -> Option<String> {
        self.0.lock().unwrap()[index]
            .0
            .get(name)
            .map(|value| value.to_str().unwrap().to_owned())
    }
}

/// A server that records every chat request and always answers the same way.
async fn endpoint(reply: Reply) -> (String, Arc<Seen>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    let seen = Arc::new(Seen::default());
    let recorded = seen.clone();
    let handler = move |headers: HeaderMap, body: String| {
        let recorded = recorded.clone();
        async move {
            recorded.0.lock().unwrap().push((headers, body));
            answer(reply)
        }
    };
    let app = Router::new()
        .route("/v1/chat/completions", post(handler.clone()))
        .route("/chat/completions", post(handler));
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (origin, seen)
}

fn answer(reply: Reply) -> Response {
    match reply {
        Reply::Answer(status) => Response::builder()
            .status(status)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                r#"{"id":"c","model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"ok"}}]}"#,
            ))
            .unwrap(),
        Reply::BrokenStream => {
            let chunks = async_stream::stream! {
                yield Ok::<_, std::io::Error>("data: {\"n\":1}\n\ndata: {\"n\"");
                tokio::time::sleep(Duration::from_millis(50)).await;
                yield Err(std::io::Error::other("lost"));
            };
            Response::builder()
                .header(header::CONTENT_TYPE, "text/event-stream")
                .body(Body::from_stream(chunks))
                .unwrap()
        }
    }
}

fn master(private: &[&str], cloud: Option<(&str, &str)>) -> Arc<Master> {
    let mut state = Arc::into_inner(fixture()).unwrap();
    state.private_workers = private.iter().map(|url| url.to_string()).collect();
    if let Some((id, origin)) = cloud {
        let entry: crate::schema::ModelEntry = serde_json::from_value(json!({
            "id": id,
            "name": id,
            "tasks": ["text-to-text"],
            "remote": {"provider":"custom","base_url":origin,"upstream_model":"up","api_key":"k"}
        }))
        .unwrap();
        state.cloud.models.push(entry.try_into().unwrap());
        state.proxy = ProxyService::new(&state.cloud);
    }
    Arc::new(state)
}

async fn register(state: &Arc<Master>, origin: &str, models: &[&str]) {
    let body = serde_json::to_vec(&Registration {
        url: origin.into(),
        api_key: "worker-key".into(),
        models: models.iter().map(|id| ModelInfo::new(id)).collect(),
        capacity: None,
    })
    .unwrap();
    let request = Request::post(REGISTRATION_PATH)
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::AUTHORIZATION, "Bearer registration-key")
        .body(Body::from(body))
        .unwrap();
    let response = router(state.clone()).oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::NO_CONTENT);
}

struct Answer {
    status: StatusCode,
    placement: Option<String>,
    body: String,
}

impl Answer {
    fn code(&self) -> String {
        serde_json::from_str::<Value>(&self.body).unwrap()["error"]["code"]
            .as_str()
            .unwrap()
            .to_owned()
    }
}

async fn send(app: Router, headers: &[(&str, &str)], body: &str) -> Answer {
    let mut request = Request::post("/v1/chat/completions")
        .header(header::AUTHORIZATION, "Bearer master-key")
        .header(header::CONTENT_TYPE, "application/json");
    for (name, value) in headers {
        request = request.header(*name, *value);
    }
    let response = app
        .oneshot(request.body(Body::from(body.to_owned())).unwrap())
        .await
        .unwrap();
    let status = response.status();
    let placement = response
        .headers()
        .get(PLACEMENT_HEADER)
        .map(|value| value.to_str().unwrap().to_owned());
    let body = to_bytes(response.into_body(), 4096).await.unwrap();
    Answer {
        status,
        placement,
        body: String::from_utf8_lossy(&body).into_owned(),
    }
}

fn chat(model: &str, fallbacks: &[&str]) -> String {
    json!({
        "model": model,
        "fallback_models": fallbacks,
        "messages": [{"role": "user", "content": "Test"}]
    })
    .to_string()
}

#[tokio::test]
async fn fallback_models_are_tried_in_the_callers_order() {
    let (broken, broken_seen) = endpoint(Reply::Answer(StatusCode::INTERNAL_SERVER_ERROR)).await;
    let (good, good_seen) = endpoint(Reply::Answer(StatusCode::OK)).await;
    let state = master(&[], None);
    register(&state, &broken, &["first"]).await;
    register(&state, &good, &["second", "third"]).await;

    let tools = r#"[{"z":1,"a":2}]"#;
    let body = format!(
        r#"{{"model":"missing","fallback_models":["first","second","third"],"tools":{tools},"messages":[]}}"#
    );
    let answer = send(router(state), &[], &body).await;

    assert_eq!(answer.status, StatusCode::OK);
    assert_eq!(answer.placement.as_deref(), Some("worker"));
    assert_eq!(broken_seen.count(), 1);
    assert_eq!(good_seen.count(), 1);
    let sent = good_seen.body(0);
    assert!(sent.contains(r#""model":"second""#), "{sent}");
    assert!(sent.contains(tools), "nested values changed: {sent}");
    assert!(!sent.contains("fallback_models"), "{sent}");
}

#[tokio::test]
async fn a_rejected_request_is_final_and_a_failed_placement_is_reported() {
    let (rejects, _) = endpoint(Reply::Answer(StatusCode::BAD_REQUEST)).await;
    let (spare, spare_seen) = endpoint(Reply::Answer(StatusCode::OK)).await;
    let (busy, _) = endpoint(Reply::Answer(StatusCode::TOO_MANY_REQUESTS)).await;
    let state = master(&[], None);
    register(&state, &rejects, &["first"]).await;
    register(&state, &spare, &["second"]).await;
    register(&state, &busy, &["busy"]).await;

    let rejected = send(router(state.clone()), &[], &chat("first", &["second"])).await;
    assert_eq!(rejected.status, StatusCode::BAD_REQUEST);
    assert_eq!(spare_seen.count(), 0);

    // When nothing else can serve, the last place answers for itself.
    let failed = send(router(state.clone()), &[], &chat("busy", &["absent"])).await;
    assert_eq!(failed.status, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(failed.placement.as_deref(), Some("worker"));

    for list in [r#""second""#, r#"["first"]"#, r#"["a","a"]"#, r#"[""]"#] {
        let body = format!(r#"{{"model":"first","fallback_models":{list},"messages":[]}}"#);
        let invalid = send(router(state.clone()), &[], &body).await;
        assert_eq!(invalid.code(), "invalid_fallback_models", "{list}");
    }
}

#[tokio::test]
async fn sensitive_requests_stay_on_approved_devices() {
    let (stranger, stranger_seen) = endpoint(Reply::Answer(StatusCode::OK)).await;
    let (owned, owned_seen) = endpoint(Reply::Answer(StatusCode::OK)).await;
    let (cloud, cloud_seen) = endpoint(Reply::Answer(StatusCode::OK)).await;
    let state = master(&[&owned], Some(("cloud", &cloud)));
    register(&state, &stranger, &["local", "elsewhere"]).await;
    register(&state, &owned, &["local"]).await;
    let sensitive = [(SENSITIVE_HEADER, "1")];

    for _ in 0..3 {
        let answer = send(router(state.clone()), &sensitive, &chat("local", &[])).await;
        assert_eq!(answer.status, StatusCode::OK);
        assert_eq!(answer.placement.as_deref(), Some("personal-device"));
    }
    assert_eq!(stranger_seen.count(), 0);
    assert_eq!(
        owned_seen.header(0, "x-rune-local-only").as_deref(),
        Some("1")
    );

    let denied = send(
        router(state.clone()),
        &sensitive,
        &chat("elsewhere", &["cloud"]),
    )
    .await;
    assert_eq!(denied.status, StatusCode::FORBIDDEN);
    assert_eq!(denied.code(), "private_placement_unavailable");

    let malformed = send(
        router(state.clone()),
        &[(SENSITIVE_HEADER, "true")],
        &chat("local", &[]),
    )
    .await;
    assert_eq!(malformed.code(), "invalid_sensitive_constraint");
    assert_eq!(stranger_seen.count(), 0);
    assert_eq!(cloud_seen.count(), 0);

    // Without the flag the same list may reach the cloud.
    let open = send(router(state), &[], &chat("absent", &["cloud"])).await;
    assert_eq!(open.placement.as_deref(), Some("cloud"));
    assert_eq!(cloud_seen.count(), 1);
}

#[tokio::test]
async fn a_failing_approved_device_never_releases_the_request() {
    let (owned, owned_seen) = endpoint(Reply::Answer(StatusCode::SERVICE_UNAVAILABLE)).await;
    let (cloud, cloud_seen) = endpoint(Reply::Answer(StatusCode::OK)).await;
    let state = master(&[&owned], Some(("cloud", &cloud)));
    register(&state, &owned, &["local"]).await;

    let answer = send(
        router(state),
        &[(SENSITIVE_HEADER, "1")],
        &chat("local", &["cloud"]),
    )
    .await;

    assert_eq!(answer.status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(owned_seen.count(), 1);
    assert_eq!(cloud_seen.count(), 0);
}

#[tokio::test]
async fn cloud_is_skipped_for_background_and_worker_only_requests() {
    let (cloud, cloud_seen) = endpoint(Reply::Answer(StatusCode::OK)).await;
    let state = master(&[], Some(("cloud", &cloud)));

    let background = send(
        router(state.clone()),
        &[("x-priority", "background")],
        &chat("cloud", &[]),
    )
    .await;
    assert_eq!(background.code(), "background_unsupported");

    let worker_only = send(
        router(state),
        &[(resolve::WORKER_ONLY_HEADER, "true")],
        &chat("cloud", &[]),
    )
    .await;
    assert_eq!(worker_only.status, StatusCode::NOT_FOUND);
    assert_eq!(cloud_seen.count(), 0);
}

#[tokio::test]
async fn a_broken_stream_ends_with_an_error_and_is_not_replayed() {
    let (broken, broken_seen) = endpoint(Reply::BrokenStream).await;
    let (spare, spare_seen) = endpoint(Reply::Answer(StatusCode::OK)).await;
    let state = master(&[], None);
    register(&state, &broken, &["first"]).await;
    register(&state, &spare, &["second"]).await;

    let answer = send(router(state), &[], &chat("first", &["second"])).await;

    assert_eq!(answer.status, StatusCode::OK);
    let (sent, error) = answer.body.split_once("event: error\n").expect("an error");
    assert_eq!(sent, "data: {\"n\":1}\n\n");
    assert!(error.contains("worker_disconnected"), "{error}");
    assert_eq!(broken_seen.count(), 1);
    assert_eq!(spare_seen.count(), 0);
}

#[tokio::test]
async fn a_request_lost_after_delivery_is_not_replayed() {
    use tokio::io::AsyncReadExt;

    // Reads the request, then hangs up without answering.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let silent = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut buffer = [0; 1024];
        let _ = socket.read(&mut buffer).await.unwrap();
    });
    let (spare, spare_seen) = endpoint(Reply::Answer(StatusCode::OK)).await;
    let state = master(&[], None);
    register(&state, &silent, &["first"]).await;
    register(&state, &spare, &["second"]).await;

    let answer = send(router(state), &[], &chat("first", &["second"])).await;

    assert_eq!(answer.status, StatusCode::BAD_GATEWAY);
    assert_eq!(answer.code(), "worker_unavailable");
    assert_eq!(spare_seen.count(), 0);
}

#[tokio::test]
async fn an_unreachable_worker_is_skipped() {
    // Nothing listens once the listener is dropped, so the connection is refused.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let gone = format!("http://{}", listener.local_addr().unwrap());
    drop(listener);
    let (spare, spare_seen) = endpoint(Reply::Answer(StatusCode::OK)).await;
    let state = master(&[], None);
    register(&state, &gone, &["first"]).await;
    register(&state, &spare, &["second"]).await;

    let answer = send(router(state), &[], &chat("first", &["second"])).await;

    assert_eq!(answer.status, StatusCode::OK);
    assert_eq!(spare_seen.count(), 1);
}

#[test]
fn only_whole_events_are_released() {
    use super::super::complete_events;
    assert_eq!(complete_events(b"data: a"), None);
    assert_eq!(complete_events(b"data: a\n"), None);
    assert_eq!(complete_events(b"data: a\n\n"), Some(9));
    assert_eq!(complete_events(b"data: a\r\n\r\ndata"), Some(11));
    assert_eq!(complete_events(b"a\n\nb\n\nc"), Some(6));
}
