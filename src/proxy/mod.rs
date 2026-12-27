pub mod adapters;
pub mod controller;

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};

use crate::config::{ModelConfig, ModelRegistry};
use crate::types::{ApiError, ChatCompletionRequest, ErrorResponse};
use controller::RemoteModelController;

type ControllerRegistry = HashMap<
    String,
    (
        Option<crate::config::RateLimitConfig>,
        Arc<RemoteModelController>,
    ),
>;

#[derive(Clone)]
pub struct ProxyService {
    client: reqwest::Client,
    controllers: Arc<std::sync::RwLock<ControllerRegistry>>,
}

fn is_retryable_error(err: &ApiError) -> bool {
    if let Some(ref code) = err.code {
        match code.as_str() {
            "503" | "429" | "502" | "504" | "500" => return true,
            _ => {}
        }
    }
    let lower = err.message.to_lowercase();
    lower.contains("503")
        || lower.contains("high demand")
        || lower.contains("service unavailable")
        || lower.contains("rate limit")
        || lower.contains("too many requests")
        || lower.contains("temporarily unavailable")
        || lower.contains("connection reset")
        || lower.contains("timeout")
}

impl ProxyService {
    pub fn new(registry: &ModelRegistry) -> Self {
        let client = reqwest::Client::builder()
            .pool_idle_timeout(Duration::from_secs(90))
            .tcp_nodelay(true)
            .timeout(Duration::from_secs(300))
            // A redirect to another host would take the provider key headers along.
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .expect("Failed to initialize proxy HTTP client");

        let mut controllers = HashMap::new();
        for model in &registry.models {
            if !model.is_local() {
                let controller = Arc::new(RemoteModelController::new(
                    model.id.clone(),
                    model.rate_limit.as_ref(),
                ));
                controllers.insert(model.id.clone(), (model.rate_limit.clone(), controller));
            }
        }

        Self {
            client,
            controllers: Arc::new(std::sync::RwLock::new(controllers)),
        }
    }

    pub fn client(&self) -> &reqwest::Client {
        &self.client
    }

    pub async fn execute_chat(
        &self,
        config: &ModelConfig,
        request: &ChatCompletionRequest,
    ) -> Response {
        crate::telemetry::set_request_model(&config.id);
        let controller = {
            let mut controllers = self.controllers.write().unwrap_or_else(|e| e.into_inner());
            let (limits, controller) = controllers.entry(config.id.clone()).or_insert_with(|| {
                (
                    config.rate_limit.clone(),
                    Arc::new(RemoteModelController::new(
                        config.id.clone(),
                        config.rate_limit.as_ref(),
                    )),
                )
            });
            if *limits != config.rate_limit {
                return (
                    StatusCode::SERVICE_UNAVAILABLE,
                    Json(ErrorResponse {
                        error: ApiError::new(
                            "Restart Infer to apply updated remote model rate limits",
                        )
                        .with_code("restart_required"),
                    }),
                )
                    .into_response();
            }
            Some(controller.clone())
        };

        let layered = config.effective_sampling(&crate::config::SamplingConfig {
            temperature: request.temperature,
            top_p: request.top_p,
            top_k: request.top_k,
            min_p: request.min_p,
            max_tokens: request.max_tokens,
            reasoning_effort: request.reasoning_effort.clone(),
        });
        let mut filled = request.clone();
        filled.temperature = layered.temperature;
        filled.top_p = layered.top_p;
        filled.top_k = layered.top_k;
        filled.min_p = layered.min_p;
        filled.max_tokens = layered.max_tokens;
        filled.reasoning_effort = layered.reasoning_effort;
        let request = &filled;

        let _permit = if let Some(ref c) = controller {
            match c.acquire_permit().await {
                Ok(p) => Some(p),
                Err(api_err) => {
                    return (
                        StatusCode::TOO_MANY_REQUESTS,
                        Json(ErrorResponse { error: api_err }),
                    )
                        .into_response();
                }
            }
        } else {
            None
        };

        let max_retries = config
            .rate_limit
            .as_ref()
            .map(|r| r.max_retries)
            .unwrap_or(5);

        let retry_timeout = Duration::from_secs(
            config
                .rate_limit
                .as_ref()
                .map(|r| r.retry_timeout_seconds)
                .unwrap_or(30),
        );

        let base_retry_delay_ms = config
            .rate_limit
            .as_ref()
            .map(|r| r.effective_retry_delay_ms())
            .unwrap_or(1000);

        let overall_deadline = Instant::now() + retry_timeout;
        let mut attempt = 0u32;

        loop {
            attempt += 1;
            let start_time = Instant::now();

            match adapters::dispatch_chat(&self.client, config, request).await {
                Ok(resp) => {
                    crate::telemetry::record_completion(
                        &config.id,
                        start_time.elapsed().as_millis(),
                        0,
                        0,
                        0,
                    );
                    tracing::info!(
                        target: "audit",
                        status = 200,
                        latency_ms = start_time.elapsed().as_millis(),
                        model = %config.id,
                        provider = %config.provider.as_str(),
                        attempts = attempt,
                        "Proxy chat completion dispatched successfully"
                    );
                    return resp;
                }
                Err(err) => {
                    let retryable = is_retryable_error(&err);
                    let now = Instant::now();

                    if !retryable || attempt > max_retries || now >= overall_deadline {
                        crate::telemetry::record_failure(
                            &config.id,
                            err.code
                                .as_deref()
                                .and_then(|c| c.parse().ok())
                                .unwrap_or(500),
                            start_time.elapsed().as_millis(),
                            &err.message,
                        );
                        tracing::warn!(
                            target: "audit",
                            status = err.code.as_deref().unwrap_or("500"),
                            latency_ms = start_time.elapsed().as_millis(),
                            model = %config.id,
                            provider = %config.provider.as_str(),
                            attempts = attempt,
                            error = %err.message,
                            "Proxy chat completion failed (unretryable or retry budget exhausted)"
                        );

                        if err.code.as_deref() == Some("429") {
                            if let Some(ref c) = controller {
                                c.record_rate_limit_backoff(None).await;
                            }
                        }

                        let status = match err.code.as_deref() {
                            Some("401") => StatusCode::UNAUTHORIZED,
                            Some("403") => StatusCode::FORBIDDEN,
                            Some("404") => StatusCode::NOT_FOUND,
                            Some("429") => StatusCode::TOO_MANY_REQUESTS,
                            Some("400") => StatusCode::BAD_REQUEST,
                            Some("503") => StatusCode::SERVICE_UNAVAILABLE,
                            _ => StatusCode::INTERNAL_SERVER_ERROR,
                        };

                        return (status, Json(ErrorResponse { error: err })).into_response();
                    }

                    let factor = 1u64 << (attempt - 1).min(3);
                    let base_delay_ms = base_retry_delay_ms.saturating_mul(factor);
                    let jitter_ms = (std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .unwrap_or_default()
                        .subsec_millis() as u64)
                        % 500;
                    let delay = Duration::from_millis(base_delay_ms + jitter_ms);

                    let time_left = overall_deadline.saturating_duration_since(now);
                    let sleep_dur = delay.min(time_left);

                    tracing::warn!(
                        target: "audit",
                        status = err.code.as_deref().unwrap_or("503"),
                        attempt = attempt,
                        max_retries = max_retries,
                        retry_in_ms = sleep_dur.as_millis(),
                        model = %config.id,
                        "Upstream returned transient capacity error; retrying in-flight without dropping request..."
                    );

                    tokio::time::sleep(sleep_dur).await;
                }
            }
        }
    }
}

#[cfg(test)]
mod catalog_reload_tests {
    use super::*;

    #[tokio::test]
    async fn changed_rate_limits_require_restart_before_requests() {
        let entry: crate::schema::ModelEntry = serde_json::from_value(serde_json::json!({
            "id":"remote", "name":"Remote", "modality":"Text",
            "remote":{"provider":"openai","upstream_model":"example","api_key":"key"}
        }))
        .unwrap();
        let model: ModelConfig = entry.try_into().unwrap();
        let mut registry = ModelRegistry::new();
        registry.models.push(model.clone());
        let proxy = ProxyService::new(&registry);
        let mut changed = model;
        changed.rate_limit = Some(crate::config::RateLimitConfig::default());
        let request: ChatCompletionRequest =
            serde_json::from_value(serde_json::json!({"model":"remote","messages":[]})).unwrap();
        assert_eq!(
            proxy.execute_chat(&changed, &request).await.status(),
            StatusCode::SERVICE_UNAVAILABLE
        );
    }
}

#[cfg(test)]
mod key_tests {
    use super::*;
    use axum::{Router, body::to_bytes, extract::Request, http::header::LOCATION};
    use std::sync::Mutex;

    const KEY: &str = "fixture-provider-key";

    /// What a provider received: the address, and the headers that held the key.
    type Seen = Arc<Mutex<Vec<(String, Vec<String>)>>>;

    async fn provider(
        answer: impl Fn() -> Response + Clone + Send + Sync + 'static,
    ) -> (String, Seen) {
        let seen = Seen::default();
        let record = seen.clone();
        let app = Router::new().fallback(move |request: Request| {
            let holders = request
                .headers()
                .iter()
                .filter(|(_, value)| value.to_str().is_ok_and(|value| value.contains(KEY)))
                .map(|(name, _)| name.to_string())
                .collect();
            record
                .lock()
                .unwrap()
                .push((request.uri().to_string(), holders));
            let answer = answer();
            async move { answer }
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await });
        (address, seen)
    }

    async fn ask(provider: &str, base_url: &str, stream: bool) -> (StatusCode, String) {
        let entry: crate::schema::ModelEntry = serde_json::from_value(serde_json::json!({
            "id": "remote", "name": "Remote", "modality": "Text",
            "remote": {
                "provider": provider, "upstream_model": "example", "api_key": KEY,
                "base_url": base_url, "rate_limit": {"max_retries": 0}
            }
        }))
        .unwrap();
        let model: ModelConfig = entry.try_into().unwrap();
        let request = serde_json::from_value(serde_json::json!({
            "model": "remote", "stream": stream,
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        let response = ProxyService::new(&ModelRegistry::new())
            .execute_chat(&model, &request)
            .await;
        let status = response.status();
        let body = to_bytes(response.into_body(), 100_000).await.unwrap();
        (status, String::from_utf8_lossy(&body).into_owned())
    }

    #[tokio::test]
    async fn gemini_takes_its_key_in_a_header_and_not_in_the_address() {
        for (stream, address) in [
            (false, "/v1beta/models/example:generateContent"),
            (true, "/v1beta/models/example:streamGenerateContent?alt=sse"),
        ] {
            let (url, seen) = provider(|| {
                Json(serde_json::json!({"candidates": [{"content": {"parts": [{"text": "hello"}]}}]}))
                    .into_response()
            })
            .await;
            let (status, body) = ask("google", &format!("{url}/v1beta"), stream).await;
            assert_eq!(status, StatusCode::OK, "{body}");
            assert!(stream || body.contains("hello"), "{body}");
            assert_eq!(
                *seen.lock().unwrap(),
                [(address.to_owned(), vec!["x-goog-api-key".to_owned()])]
            );
        }
    }

    #[tokio::test]
    async fn a_failed_connection_does_not_repeat_the_key() {
        // Bound and closed again, so nothing answers there.
        let closed = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", closed.local_addr().unwrap());
        drop(closed);
        let check = async |provider: &str, stream: bool| {
            let (status, body) = ask(provider, &url, stream).await;
            assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{provider}");
            assert!(body.contains("Failed to connect"), "{provider}: {body}");
            assert!(!body.contains(KEY), "{provider}: {body}");
        };
        tokio::join!(
            check("google", false),
            check("google", true),
            check("anthropic", false),
            check("openai", false),
        );
    }

    #[tokio::test]
    async fn a_redirect_does_not_take_the_key_to_another_host() {
        for name in ["google", "anthropic", "openai"] {
            let (elsewhere, stolen) = provider(|| StatusCode::OK.into_response()).await;
            let (url, seen) = provider(move || {
                (
                    StatusCode::TEMPORARY_REDIRECT,
                    [(LOCATION, elsewhere.clone())],
                )
                    .into_response()
            })
            .await;
            let (status, body) = ask(name, &url, false).await;
            assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{name}");
            assert!(body.contains("307"), "{name}: {body}");
            assert_eq!(seen.lock().unwrap().len(), 1, "{name}");
            assert!(stolen.lock().unwrap().is_empty(), "{name}");
        }
    }
}
