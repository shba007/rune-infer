use super::*;
use axum::body::Body;
use tower::ServiceExt;

fn worker(key: Option<&str>) -> AppState {
    let mut config = crate::config::ModelRegistry::default();
    config.server.api_key = key.map(str::to_owned);
    let inference = Arc::new(crate::inference::AppState::new(&config));
    AppState::new(inference, config)
}

fn request(method: &str, path: &str) -> axum::http::request::Builder {
    Request::builder()
        .method(method)
        .uri(path)
        .header("x-rune-dashboard", "1")
        .header("host", "worker.test")
}

async fn send(router: &Router, request: axum::http::request::Builder, body: &str) -> Response {
    let request = request.body(Body::from(body.to_owned())).unwrap();
    router.clone().oneshot(request).await.unwrap()
}

async fn sign_in(router: &Router, key: &str) -> Response {
    let request =
        request("POST", "/dashboard/api/session").header("authorization", format!("Bearer {key}"));
    send(router, request, r#"{"remember":true}"#).await
}

#[tokio::test]
async fn a_session_opens_management_until_signing_out() {
    let router = router(worker(Some("secret")), None);
    let models = "/dashboard/api/v1/models";
    assert_eq!(
        send(&router, request("GET", models), "").await.status(),
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        sign_in(&router, "wrong").await.status(),
        StatusCode::UNAUTHORIZED
    );

    let signed = sign_in(&router, "secret").await;
    assert_eq!(signed.status(), StatusCode::NO_CONTENT);
    let cookie = signed.headers()[header::SET_COOKIE]
        .to_str()
        .unwrap()
        .to_owned();
    for part in [
        "HttpOnly",
        "SameSite=Strict",
        "Path=/dashboard/api",
        "Max-Age=",
    ] {
        assert!(cookie.contains(part), "{cookie}");
    }
    assert!(!cookie.contains("secret") && !cookie.contains("Secure"));
    let cookie = cookie.split(';').next().unwrap();

    let ask = |method: &str, path: &str| request(method, path).header("cookie", cookie);
    assert_eq!(
        send(&router, ask("GET", models), "").await.status(),
        StatusCode::OK
    );
    // Only management and the model list: a cookie does not run inference.
    let chat = ask("POST", "/dashboard/api/v1/chat/completions");
    assert_eq!(
        send(&router, chat, "{}").await.status(),
        StatusCode::NOT_FOUND
    );
    for headers in [
        ("sec-fetch-site", "cross-site"),
        ("origin", "http://elsewhere.test"),
    ] {
        let foreign = ask("GET", models).header(headers.0, headers.1);
        assert_eq!(
            send(&router, foreign, "").await.status(),
            StatusCode::FORBIDDEN
        );
    }

    let out = ask("DELETE", "/dashboard/api/session");
    assert_eq!(
        send(&router, out, "").await.status(),
        StatusCode::NO_CONTENT
    );
    assert_eq!(
        send(&router, ask("GET", models), "").await.status(),
        StatusCode::UNAUTHORIZED
    );
}

#[tokio::test]
async fn guessing_is_stopped_and_a_worker_without_a_key_stays_closed() {
    let router = router(worker(Some("secret")), None);
    for _ in 0..MAX_FAILURES {
        assert_eq!(
            sign_in(&router, "wrong").await.status(),
            StatusCode::UNAUTHORIZED
        );
    }
    let refused = sign_in(&router, "secret").await;
    assert_eq!(refused.status(), StatusCode::TOO_MANY_REQUESTS);
    assert!(refused.headers().contains_key(header::RETRY_AFTER));

    let open = super::router(worker(None), None);
    assert_eq!(
        sign_in(&open, "anything").await.status(),
        StatusCode::FORBIDDEN
    );
}

#[tokio::test]
async fn pages_stay_inside_their_folder() {
    let folder = std::env::temp_dir().join(format!("rune-pages-{}", std::process::id()));
    let pages = folder.join("pages");
    std::fs::create_dir_all(pages.join("assets")).unwrap();
    std::fs::write(pages.join("index.html"), "the page").unwrap();
    std::fs::write(pages.join("assets/app.js"), "script").unwrap();
    std::fs::write(folder.join("secret.txt"), "secret").unwrap();
    let router = router(worker(Some("secret")), Some(pages));

    let read = |path: &'static str| {
        let router = router.clone();
        async move {
            let response = send(&router, request("GET", path), "").await;
            let status = response.status();
            let body = axum::body::to_bytes(response.into_body(), 1024)
                .await
                .unwrap();
            (status, String::from_utf8_lossy(&body).into_owned())
        }
    };
    assert_eq!(read("/").await, (StatusCode::OK, "the page".into()));
    assert_eq!(
        read("/models/some-id").await,
        (StatusCode::OK, "the page".into())
    );
    assert_eq!(
        read("/assets/app.js").await,
        (StatusCode::OK, "script".into())
    );
    assert_eq!(read("/assets/gone.js").await.0, StatusCode::NOT_FOUND);
    for path in [
        "/../secret.txt",
        "/assets/../../secret.txt",
        "/%2e%2e/secret.txt",
    ] {
        assert_ne!(read(path).await.1, "secret", "{path}");
    }
    assert_eq!(read("/v1/unknown").await.0, StatusCode::NOT_FOUND);
    std::fs::remove_dir_all(folder).unwrap();
}

#[tokio::test]
async fn only_the_desktop_apps_own_calls_manage_a_worker_without_a_key() {
    let files = std::env::temp_dir().join(crate::setup::generate_api_key());
    let state = crate::server::worker_state(
        crate::config::ModelRegistry::default(),
        Arc::new(crate::inference::AppState::new(&Default::default())),
        Some((&files.join("server.json"), &files.join("catalog.json"))),
    );
    let mut own = state.clone();
    own.own_pages = true;
    let status = |state: AppState| async move {
        let router = crate::api::interface_routes(state);
        send(&router, request("GET", "/management/transfers"), "")
            .await
            .status()
    };
    // Reads the variables a key may also come from, so an environment with one cannot show this.
    if std::env::var_os("RUNE_API_KEY").is_none() && std::env::var_os("RUNE_WORKER_KEY").is_none() {
        assert_eq!(status(state).await, StatusCode::FORBIDDEN);
    }
    assert_eq!(status(own).await, StatusCode::OK);
}
