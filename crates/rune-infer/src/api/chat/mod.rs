pub mod prompt;
pub mod response;
pub mod stream;
pub(crate) mod structured;
pub mod tools;

pub use prompt::*;
pub use response::*;
pub use stream::*;
pub use tools::*;

use axum::Json;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use std::sync::Arc;

use super::AppState;
use crate::inference::types::InferenceTaskResponse;
use crate::types::{ApiError, ChatCompletionRequest, ErrorResponse};

fn context_overflow(error: &str) -> bool {
    error.starts_with(crate::inference::engines::basalt::CONTEXT_OVERFLOW_PREFIX)
        || error
            .strip_prefix("llama-server error: ")
            .and_then(|body| serde_json::from_str::<serde_json::Value>(body).ok())
            .is_some_and(|body| {
                matches!(
                    body.pointer("/error/type")
                        .and_then(serde_json::Value::as_str),
                    Some("exceed_context_size_error" | "context_length_exceeded")
                )
            })
}

fn chat_error_status(error: &str, invalid_structured_output: bool) -> StatusCode {
    use crate::inference::engines::llama_server::{
        INVALID_TOOL_OUTPUT, STREAM_ERROR_PREFIX, UPSTREAM_HTTP_ERROR_PREFIX,
    };
    if context_overflow(error) {
        StatusCode::PAYLOAD_TOO_LARGE
    } else if invalid_structured_output
        || error == INVALID_TOOL_OUTPUT
        || error.starts_with(STREAM_ERROR_PREFIX)
        || error.starts_with(UPSTREAM_HTTP_ERROR_PREFIX)
        || error.starts_with(crate::inference::engines::needle::NEEDLE_ERROR_PREFIX)
        || error.starts_with(crate::inference::engines::basalt::WORKER_ERROR_PREFIX)
    {
        StatusCode::BAD_GATEWAY
    } else if error.contains("context") || error.contains("tokens") || error.contains("limit") {
        StatusCode::PAYLOAD_TOO_LARGE
    } else {
        StatusCode::BAD_REQUEST
    }
}

#[cfg(test)]
#[test]
fn llama_context_overflow_is_a_request_error() {
    let error = r#"llama-server error: {"error":{"code":400,"type":"exceed_context_size_error","n_ctx":131072,"n_prompt_tokens":132554}}"#;
    assert!(context_overflow(error));
    assert_eq!(
        chat_error_status(error, false),
        StatusCode::PAYLOAD_TOO_LARGE
    );
}

#[cfg(test)]
#[test]
fn basalt_context_overflow_is_a_request_error_the_client_can_compact() {
    let error = "context_overflow prompt=106611 max_new=24576 context=131072: prompt (106611 tokens) + max_new (24576) exceeds the context (131072)";
    assert!(context_overflow(error));
    assert_eq!(
        chat_error_status(error, false),
        StatusCode::PAYLOAD_TOO_LARGE
    );
}

#[axum::debug_handler]
pub async fn chat_completions_handler(
    State(state): State<Arc<AppState>>,
    headers: axum::http::HeaderMap,
    bytes: Bytes,
) -> Response {
    let start_time = std::time::Instant::now();
    let foreground_epoch = state
        .concurrency
        .foreground_epoch
        .load(std::sync::atomic::Ordering::SeqCst);

    let is_background = headers
        .get("x-rune-priority")
        .or_else(|| headers.get("x-priority"))
        .and_then(|v| v.to_str().ok())
        .map(|s| s.eq_ignore_ascii_case("background") || s.eq_ignore_ascii_case("low"))
        .unwrap_or(false);

    if is_background
        && state
            .concurrency
            .active_foreground
            .load(std::sync::atomic::Ordering::SeqCst)
            > 0
    {
        return (
            StatusCode::TOO_MANY_REQUESTS,
            [(axum::http::header::RETRY_AFTER, "1")],
            Json(ErrorResponse {
                error: ApiError::new("Server busy with foreground request")
                    .with_type("server_busy")
                    .with_code("busy"),
            }),
        )
            .into_response();
    }

    if is_background {
        state
            .concurrency
            .active_background
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    } else {
        state
            .concurrency
            .active_foreground
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        state
            .concurrency
            .foreground_epoch
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        state.concurrency.yield_notify.notify_waiters();
    }

    let _concurrency_guard = crate::api::gate::ConcurrencyGuard {
        concurrency: state.concurrency.clone(),
        is_background,
    };

    let body_val: serde_json::Value = match serde_json::from_slice(&bytes) {
        Ok(v) => v,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(ErrorResponse {
                    error: ApiError::new(format!("Invalid JSON payload: {e}"))
                        .with_type("invalid_request_error"),
                }),
            )
                .into_response();
        }
    };

    match body_val.get("messages") {
        None | Some(serde_json::Value::Null) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(ErrorResponse {
                    error: ApiError::new("'messages' field must be an array of message objects.")
                        .with_type("invalid_request_error")
                        .with_param("messages")
                        .with_code("invalid_type"),
                }),
            )
                .into_response();
        }
        Some(val) if !val.is_array() => {
            return (
                StatusCode::BAD_REQUEST,
                Json(ErrorResponse {
                    error: ApiError::new("'messages' field must be an array of message objects.")
                        .with_type("invalid_request_error")
                        .with_param("messages")
                        .with_code("invalid_type"),
                }),
            )
                .into_response();
        }
        Some(serde_json::Value::Array(arr)) if arr.is_empty() => {
            return (
                StatusCode::BAD_REQUEST,
                Json(ErrorResponse {
                    error: ApiError::new("'messages' array cannot be empty.")
                        .with_type("invalid_request_error")
                        .with_param("messages")
                        .with_code("empty_array"),
                }),
            )
                .into_response();
        }
        _ => {}
    }

    match body_val.get("model") {
        None | Some(serde_json::Value::Null) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(ErrorResponse {
                    error: ApiError::new("Missing required field: 'model'")
                        .with_type("invalid_request_error")
                        .with_param("model")
                        .with_code("model_missing"),
                }),
            )
                .into_response();
        }
        Some(val) if val.as_str().map(|s| s.trim().is_empty()).unwrap_or(true) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(ErrorResponse {
                    error: ApiError::new("Missing required field: 'model'")
                        .with_type("invalid_request_error")
                        .with_param("model")
                        .with_code("model_missing"),
                }),
            )
                .into_response();
        }
        _ => {}
    }

    if body_val
        .get("modalities")
        .is_some_and(|value| !value.is_null() && value != &serde_json::json!(["text"]))
        || body_val.get("audio").is_some_and(|value| !value.is_null())
    {
        return structured::error(
            StatusCode::BAD_REQUEST,
            "unsupported_output_modality",
            "Chat completions currently produce text output only.".into(),
        );
    }

    if let Err(err_resp) = tools::validate_tools(&body_val) {
        return err_resp.into_response();
    }

    let request: ChatCompletionRequest = match serde_json::from_value(body_val) {
        Ok(r) => r,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(ErrorResponse {
                    error: ApiError::new(format!("Invalid request structure: {e}"))
                        .with_type("invalid_request_error"),
                }),
            )
                .into_response();
        }
    };

    crate::telemetry::set_request_model(&request.model);
    if let Err(error) = tools::validate_tool_history(&request.messages) {
        return error.into_response();
    }

    if request.model.trim().is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: ApiError::new("Missing required field: 'model'")
                    .with_type("invalid_request_error")
                    .with_code("model_missing"),
            }),
        )
            .into_response();
    }

    let local_only = headers.contains_key(super::local_execution::HEADER);
    let model_config = match state.config().find(&request.model) {
        Some(c) => c.clone(),
        None => {
            return (
                StatusCode::NOT_FOUND,
                Json(ErrorResponse {
                    error: ApiError::new(format!("Model '{}' not found", request.model))
                        .with_type("invalid_request_error")
                        .with_code("model_not_found"),
                }),
            )
                .into_response();
        }
    };

    if local_only && (!model_config.is_local() || model_config.id != request.model) {
        return super::local_execution::error(
            StatusCode::BAD_REQUEST,
            "local_execution_required",
            "Protected requests require an exact local model ID.",
        );
    }

    let requirements = crate::api::task::Requirements::chat(&request);
    if let Err(response) = requirements.check(&state, &model_config, None) {
        return response;
    }
    let resident = state
        .inference
        .registry
        .lock()
        .is_ok_and(|registry| registry.is_model_loaded(&model_config.id));
    if let Some(reason) = crate::api::unavailable_reason(&model_config, resident) {
        return crate::api::model_unavailable(&model_config.id, &reason);
    }

    let no_swap = headers
        .get("x-no-swap")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.eq_ignore_ascii_case("true") || s == "1")
        .unwrap_or(false);

    let was_resident = if model_config.is_local() {
        state
            .inference
            .registry
            .lock()
            .map(|r| r.is_model_loaded(&model_config.id))
            .unwrap_or(false)
    } else {
        true
    };

    if no_swap && !was_resident {
        return (
            StatusCode::CONFLICT,
            Json(ErrorResponse {
                error: ApiError::new(format!(
                    "Model '{}' is not currently resident and x-no-swap was requested",
                    model_config.id
                ))
                .with_type("swap_refused")
                .with_code("swap_refused"),
            }),
        )
            .into_response();
    }

    let structured_validator = match structured::validator(&request) {
        Ok(value) => value,
        Err(message) => {
            return structured::error(StatusCode::BAD_REQUEST, "invalid_json_schema", message);
        }
    };
    if structured_validator.is_some() && request.stream {
        return structured::error(
            StatusCode::BAD_REQUEST,
            "unsupported_response_format",
            "Validated structured output requires a non-streaming request.".into(),
        );
    }

    let req_for_prep = request.clone();
    let cfg_for_prep = model_config.clone();
    let validated_schema = structured_validator.is_some();
    let prepared = match tokio::task::spawn_blocking(move || {
        prompt::prepare_validated_prompt(&req_for_prep, &cfg_for_prep, validated_schema)
    })
    .await
    {
        Ok(Ok(p)) => p,
        Ok(Err(err_resp)) => return err_resp.into_response(),
        Err(join_err) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorResponse {
                    error: ApiError::new(format!("Media preparation thread error: {join_err}")),
                }),
            )
                .into_response();
        }
    };

    if model_config.engine_plan() == [crate::config::EngineKind::Basalt]
        && let Err(message) = crate::inference::engines::basalt::validate_task(
            &prepared.task,
            matches!(
                model_config.reasoning_profile(None),
                Some(crate::reasoning::Profile::BasaltMuse)
            ),
        )
    {
        return structured::error(
            StatusCode::BAD_REQUEST,
            "basalt_option_unsupported",
            message.into(),
        );
    }

    if is_background && !was_resident {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            [(axum::http::header::RETRY_AFTER, "1")],
            Json(ErrorResponse {
                error: ApiError::new(
                    "Background work requires a resident model; warm it with a foreground request",
                )
                .with_type("server_busy")
                .with_code("background_requires_resident"),
            }),
        )
            .into_response();
    }
    let inference = state.inference.clone();
    let model_target = request.model.clone();
    let pinned_model = model_config.clone();
    // Dropped with this future when the client disconnects.
    let caller = std::sync::Arc::new(());
    let watch = std::sync::Arc::downgrade(&caller);
    let loaded = tokio::task::spawn_blocking(move || {
        let wanted = || watch.strong_count() > 0;
        if local_only {
            inference.acquire_engine(
                &pinned_model.id,
                Some(&pinned_model),
                no_swap || is_background,
                &wanted,
            )
        } else if no_swap || is_background {
            inference
                .registry
                .lock()
                .map_err(|err| err.to_string())?
                .get_loaded(&model_target)
                .ok_or_else(|| "Model is no longer resident".to_string())
        } else {
            inference.acquire_engine(&model_target, None, false, &wanted)
        }
    })
    .await;
    drop(caller);
    let engine = match loaded {
        Ok(Ok(e)) => e,
        Ok(Err(err)) => {
            if !local_only && err == crate::inference::BUSY {
                return crate::api::gate::models_in_use();
            }
            if local_only {
                return super::local_execution::error(
                    StatusCode::CONFLICT,
                    "local_execution_unavailable",
                    &err,
                );
            }
            if no_swap || is_background {
                let (status, kind, code) = if no_swap {
                    (StatusCode::CONFLICT, "swap_refused", "swap_refused")
                } else {
                    (
                        StatusCode::SERVICE_UNAVAILABLE,
                        "server_busy",
                        "background_requires_resident",
                    )
                };
                return (
                    status,
                    Json(ErrorResponse {
                        error: ApiError::new(err).with_type(kind).with_code(code),
                    }),
                )
                    .into_response();
            }
            tracing::error!(
                target: "audit",
                model = %request.model,
                error = %err,
                "Failed to load model runtime engine"
            );
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorResponse {
                    error: ApiError::new(format!("Model '{}' failed to load", request.model))
                        .with_type("server_error")
                        .with_code("model_load_failed"),
                }),
            )
                .into_response();
        }
        Err(join_err) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorResponse {
                    error: ApiError::new(format!("Thread execution error: {join_err}")),
                }),
            )
                .into_response();
        }
    };

    if let Some(limit) = engine.context_limit()
        && let Err(response) = prepared.check_context(&model_config.id, limit)
    {
        return response.into_response();
    }
    if let Err(response) = requirements.check(&state, &model_config, Some(&engine)) {
        return response;
    }

    if structured_validator.is_some() && model_config.structured_output_support.is_some() {
        let selected = state.inference.registry.lock().ok().and_then(|registry| {
            registry.engine_leases.iter().find_map(|(kind, lease)| {
                lease
                    .upgrade()
                    .filter(|actual| std::sync::Arc::ptr_eq(actual, &engine))
                    .map(|_| *kind)
            })
        });
        if !model_config.supports_structured_output_with_engine(selected) {
            return structured::error(
                StatusCode::BAD_REQUEST,
                "unsupported_response_format",
                "Structured output has not been verified for the selected engine.".into(),
            );
        }
    }

    let load_duration_ms = state
        .inference
        .registry
        .lock()
        .map(|r| r.get_load_duration_ms(&model_config.id))
        .unwrap_or(None);
    let last_evicted = state
        .inference
        .registry
        .lock()
        .map(|r| r.get_load_eviction(&model_config.id))
        .unwrap_or(None);

    let attach_attribution_headers = |mut resp: Response| -> Response {
        super::provenance::attach_model_headers(&mut resp, &model_config);
        let hdrs = resp.headers_mut();
        if local_only {
            hdrs.insert(
                super::local_execution::HEADER,
                axum::http::HeaderValue::from_static("1"),
            );
        }
        hdrs.insert(
            "x-model-resident",
            axum::http::HeaderValue::from_static(if was_resident { "true" } else { "false" }),
        );
        if !was_resident {
            if let Some(dur) = load_duration_ms {
                if let Ok(val) = axum::http::HeaderValue::from_str(&dur.to_string()) {
                    hdrs.insert("x-model-load-duration-ms", val);
                }
            }
            if let Some(ref evicted) = last_evicted {
                if let Ok(val) = axum::http::HeaderValue::from_str(evicted) {
                    hdrs.insert("x-model-evicted", val);
                }
            }
        }
        if let Some(heads) = model_config.mtp_heads() {
            if let Ok(val) = axum::http::HeaderValue::from_str(&heads.to_string()) {
                hdrs.insert("x-mtp-heads", val);
            }
        }
        resp
    };

    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let include_usage = request
        .stream_options
        .as_ref()
        .map(|s| s.include_usage)
        .unwrap_or(false);

    if is_background && !engine.supports_cancellation() {
        return attach_attribution_headers(
            (
                StatusCode::SERVICE_UNAVAILABLE,
                [(axum::http::header::RETRY_AFTER, "1")],
                Json(ErrorResponse {
                    error: ApiError::new("This engine does not support background cancellation")
                        .with_type("server_busy")
                        .with_code("background_unsupported"),
                }),
            )
                .into_response(),
        );
    }

    if request.stream {
        let stream_resp = stream::handle_chat_stream(
            prepared.task,
            engine,
            model_config.clone(),
            created,
            start_time,
            prepared.image_count,
            prepared.video_count,
            include_usage,
            if is_background {
                Some((state.concurrency.clone(), foreground_epoch))
            } else {
                None
            },
            _concurrency_guard,
        );
        return attach_attribution_headers(stream_resp);
    }

    let cancel_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let cancel_flag_clone = cancel_flag.clone();
    let is_completed = Arc::new(std::sync::atomic::AtomicBool::new(false));

    struct CancelOnDrop {
        completed: Arc<std::sync::atomic::AtomicBool>,
        flag: Arc<std::sync::atomic::AtomicBool>,
        engine: Arc<dyn crate::inference::traits::InferenceEngine>,
    }
    impl Drop for CancelOnDrop {
        fn drop(&mut self) {
            if !self.completed.load(std::sync::atomic::Ordering::Relaxed) {
                self.flag.store(true, std::sync::atomic::Ordering::Relaxed);
                self.engine.cancel();
            }
        }
    }
    let _cancel_guard = CancelOnDrop {
        completed: is_completed.clone(),
        flag: cancel_flag.clone(),
        engine: engine.clone(),
    };

    let task_clone = prepared.task.clone();
    let model_for_stats = model_config.id.clone();
    let engine_for_yield = engine.clone();
    let cancel_flag_for_yield = cancel_flag.clone();

    let exec_handle = crate::telemetry::spawn_blocking(move || {
        let gen_started = std::time::Instant::now();
        let mut on_token =
            |_: &str| -> bool { !cancel_flag_clone.load(std::sync::atomic::Ordering::Relaxed) };
        let res = engine
            .execute(&task_clone, Some(&mut on_token))
            .map_err(|e| e.to_string());
        (res, gen_started.elapsed())
    });

    let (mut res, gen_elapsed) = if is_background {
        let yield_notified = state.concurrency.wait_for_foreground(foreground_epoch);
        tokio::select! {
            join_res = exec_handle => {
                match join_res {
                    Ok(pair) => pair,
                    Err(e) => (Err(format!("Thread execution error: {e}")), std::time::Duration::ZERO),
                }
            }
            _ = yield_notified => {
                cancel_flag_for_yield.store(true, std::sync::atomic::Ordering::Relaxed);
                engine_for_yield.cancel();
                is_completed.store(true, std::sync::atomic::Ordering::Relaxed);
                crate::telemetry::record_failure(
                    &model_for_stats,
                    503,
                    start_time.elapsed().as_millis(),
                    "background task yielded to foreground request",
                );
                return attach_attribution_headers((
                    StatusCode::SERVICE_UNAVAILABLE,
                    [(axum::http::header::RETRY_AFTER, "1")],
                    Json(ErrorResponse {
                        error: ApiError::new("Background request yielded to foreground request")
                            .with_type("server_busy")
                            .with_code("yielded"),
                    }),
                ).into_response());
            }
        }
    } else {
        match exec_handle.await {
            Ok(pair) => pair,
            Err(e) => (
                Err(format!("Thread execution error: {e}")),
                std::time::Duration::ZERO,
            ),
        }
    };
    let mut invalid_structured_output = false;
    if let (Some(validator), Ok(output)) = (&structured_validator, &res)
        && !matches!(
            output.response,
            InferenceTaskResponse::TruncatedStructuredText { .. }
        )
        && let Err(error) = structured::validate_output(validator, &output.response)
    {
        invalid_structured_output = true;
        res = Err(error);
    }
    if let Ok(output) = &res
        && let InferenceTaskResponse::ToolCall { tool_calls, .. } = &output.response
        && tools::convert_to_tool_calls(tool_calls, created).is_none()
    {
        res = Err(crate::inference::engines::llama_server::INVALID_TOOL_OUTPUT.to_string());
    }
    is_completed.store(true, std::sync::atomic::Ordering::Relaxed);

    if cancel_flag.load(std::sync::atomic::Ordering::Relaxed) {
        crate::telemetry::record_failure(
            &model_for_stats,
            499,
            start_time.elapsed().as_millis(),
            "client disconnected during execution",
        );
    } else {
        match &res {
            Ok(out)
                if matches!(
                    out.response,
                    InferenceTaskResponse::Text(_)
                        | InferenceTaskResponse::ToolCall { .. }
                        | InferenceTaskResponse::TruncatedText { .. }
                        | InferenceTaskResponse::TruncatedStructuredText { .. }
                ) =>
            {
                crate::telemetry::record_completion(
                    &model_for_stats,
                    start_time.elapsed().as_millis(),
                    out.usage.prompt_tokens,
                    out.usage.completion_tokens,
                    gen_elapsed.as_millis(),
                )
            }
            Err(e) => crate::telemetry::record_failure(
                &model_for_stats,
                chat_error_status(e, invalid_structured_output).as_u16(),
                start_time.elapsed().as_millis(),
                e,
            ),
            Ok(out) => crate::telemetry::record_failure(
                &model_for_stats,
                500,
                start_time.elapsed().as_millis(),
                match &out.response {
                    InferenceTaskResponse::Error(error) => error,
                    _ => "Unexpected response type from text inference",
                },
            ),
        }
    }

    match res {
        Ok(output) => match output.response {
            InferenceTaskResponse::ToolCall {
                content,
                tool_calls,
            } => {
                let parsed_calls = tools::convert_to_tool_calls(&tool_calls, created)
                    .expect("tool calls validated before response");
                let resp = response::chat_completion_response(
                    &model_config.id,
                    content,
                    Some(parsed_calls),
                    "tool_calls",
                    created,
                    output.usage,
                );
                attach_attribution_headers(Json(resp).into_response())
            }
            InferenceTaskResponse::Text(text) => {
                let resp = response::chat_completion_response_with_format(
                    &model_config.id,
                    Some(text),
                    None,
                    "stop",
                    created,
                    output.usage,
                    prepared.is_structured_mode,
                );
                attach_attribution_headers(Json(resp).into_response())
            }
            InferenceTaskResponse::TruncatedStructuredText { partial_json: text }
            | InferenceTaskResponse::TruncatedText { partial_text: text } => {
                let resp = response::chat_completion_response_with_format(
                    &model_config.id,
                    (!text.is_empty()).then_some(text),
                    None,
                    "length",
                    created,
                    output.usage,
                    prepared.is_structured_mode,
                );
                attach_attribution_headers(Json(resp).into_response())
            }
            InferenceTaskResponse::Error(e) => attach_attribution_headers(
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ErrorResponse {
                        error: ApiError::new(e)
                            .with_type("server_error")
                            .with_code("inference_error"),
                    }),
                )
                    .into_response(),
            ),
            _ => attach_attribution_headers(
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ErrorResponse {
                        error: ApiError::new("Unexpected response type from text inference")
                            .with_type("server_error"),
                    }),
                )
                    .into_response(),
            ),
        },
        Err(e) if context_overflow(&e) => attach_attribution_headers(
            (
                StatusCode::PAYLOAD_TOO_LARGE,
                Json(ErrorResponse {
                    error: ApiError::new(e)
                        .with_type("invalid_request_error")
                        .with_code("context_length_exceeded"),
                }),
            )
                .into_response(),
        ),
        Err(e) if invalid_structured_output => attach_attribution_headers(structured::error(
            StatusCode::BAD_GATEWAY,
            "structured_output_invalid",
            e,
        )),
        Err(e) if chat_error_status(&e, false) == StatusCode::BAD_GATEWAY => {
            attach_attribution_headers(
                (
                    StatusCode::BAD_GATEWAY,
                    Json(ErrorResponse {
                        error: ApiError::new(e)
                            .with_type("server_error")
                            .with_code("upstream_inference_error"),
                    }),
                )
                    .into_response(),
            )
        }
        Err(e) => {
            let status = chat_error_status(&e, false);
            attach_attribution_headers(
                (
                    status,
                    Json(ErrorResponse {
                        error: ApiError::new(e)
                            .with_type("invalid_request_error")
                            .with_code("inference_failure"),
                    }),
                )
                    .into_response(),
            )
        }
    }
}
