use axum::Json;
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use std::sync::Arc;

use crate::api::AppState;
use crate::config::ModelConfig;
use crate::inference::traits::InferenceEngine;
use crate::inference::types::{InferenceOutput, InferenceTaskRequest};
use crate::types::{ApiError, ErrorResponse};

/// The answer when the models in use did not make room in time.
pub(super) fn models_in_use() -> Response {
    (
        StatusCode::SERVICE_UNAVAILABLE,
        [(header::RETRY_AFTER, "1")],
        Json(ErrorResponse {
            error: ApiError::new(crate::inference::BUSY)
                .with_type("server_busy")
                .with_code("busy"),
        }),
    )
        .into_response()
}

pub struct ConcurrencyGuard {
    pub concurrency: Arc<crate::api::RequestConcurrencyState>,
    pub is_background: bool,
}

impl Drop for ConcurrencyGuard {
    fn drop(&mut self) {
        if self.is_background {
            self.concurrency
                .active_background
                .fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        } else {
            self.concurrency
                .active_foreground
                .fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        }
    }
}

pub struct ModelExecutionGate {
    pub model_config: ModelConfig,
    pub is_background: bool,
    pub was_resident: bool,
    foreground_epoch: u64,
    no_swap: bool,
    pub _guard: ConcurrencyGuard,
}

impl ModelExecutionGate {
    // Preserve the complete Axum error response from either gate step.
    #[allow(clippy::result_large_err)]
    pub(super) async fn run_task(
        &self,
        state: &Arc<AppState>,
        task: InferenceTaskRequest,
    ) -> Result<InferenceOutput, Response> {
        let engine = self.load_task_engine(state, &task).await?;
        self.execute_task(state, engine, task).await
    }

    #[allow(clippy::result_large_err)]
    pub async fn load_task_engine(
        &self,
        state: &Arc<AppState>,
        task: &InferenceTaskRequest,
    ) -> Result<Arc<dyn InferenceEngine>, Response> {
        super::task::Requirements::task(task).check(state, &self.model_config, None)?;
        self.load_engine(state).await
    }

    fn yielded_response(&self, state: &Arc<AppState>) -> Response {
        self.attach_headers(
            state,
            (
                StatusCode::SERVICE_UNAVAILABLE,
                [(header::RETRY_AFTER, "1")],
                Json(ErrorResponse {
                    error: ApiError::new("Background request yielded to foreground request")
                        .with_type("server_busy")
                        .with_code("yielded"),
                }),
            )
                .into_response(),
        )
    }
    #[allow(clippy::result_large_err)]
    pub async fn load_engine(
        &self,
        state: &Arc<AppState>,
    ) -> Result<Arc<dyn InferenceEngine>, Response> {
        if let Some(reason) = super::unavailable_reason(&self.model_config, self.was_resident) {
            return Err(self.attach_headers(
                state,
                super::model_unavailable(&self.model_config.id, &reason),
            ));
        }
        if self.is_background && self.model_config.is_local() && !self.was_resident {
            return Err(self.attach_headers(state, (
                StatusCode::SERVICE_UNAVAILABLE,
                [(header::RETRY_AFTER, "1")],
                Json(ErrorResponse { error: ApiError::new("Background work cannot start a non-preemptible model load; warm the model with a foreground request")
                    .with_type("server_busy").with_code("background_requires_resident") }),
            ).into_response()));
        }
        if (self.no_swap || self.is_background) && self.model_config.is_local() {
            return state
                .inference
                .registry
                .lock()
                .ok()
                .and_then(|mut registry| registry.get_loaded(&self.model_config.id))
                .ok_or_else(|| {
                    self.attach_headers(
                        state,
                        (
                            StatusCode::CONFLICT,
                            Json(ErrorResponse {
                                error: ApiError::new(
                                    "Model is no longer resident; x-no-swap forbids a cold load",
                                )
                                .with_type("swap_refused")
                                .with_code("swap_refused"),
                            }),
                        )
                            .into_response(),
                    )
                });
        }
        let inference = state.inference.clone();
        let id = self.model_config.id.clone();
        // Dropped with this future when the client disconnects.
        let caller = Arc::new(());
        let watch = Arc::downgrade(&caller);
        let loaded = crate::telemetry::spawn_blocking(move || {
            inference.acquire_engine(&id, None, false, &|| watch.strong_count() > 0)
        })
        .await;
        drop(caller);
        match loaded {
            Ok(Ok(engine)) => Ok(engine),
            Ok(Err(err)) if err == crate::inference::BUSY => {
                Err(self.attach_headers(state, models_in_use()))
            }
            result => Err(self.attach_headers(
                state,
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ErrorResponse {
                        error: ApiError::new(match result {
                            Ok(Err(err)) => err,
                            Err(err) => err.to_string(),
                            _ => unreachable!(),
                        }),
                    }),
                )
                    .into_response(),
            )),
        }
    }
    #[allow(clippy::result_large_err)]
    pub fn enter(
        state: &Arc<AppState>,
        headers: &HeaderMap,
        model_name_or_id: &str,
    ) -> Result<Self, Response> {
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
            return Err((
                StatusCode::TOO_MANY_REQUESTS,
                [(header::RETRY_AFTER, "1")],
                Json(ErrorResponse {
                    error: ApiError::new("Server busy with foreground request")
                        .with_type("server_busy")
                        .with_code("busy"),
                }),
            )
                .into_response());
        }

        crate::telemetry::set_request_model(model_name_or_id);
        let model_config = match state.config().find(model_name_or_id) {
            Some(c) => c.clone(),
            None => {
                return Err((
                    StatusCode::NOT_FOUND,
                    Json(ErrorResponse {
                        error: ApiError::new(format!("Model '{model_name_or_id}' not found"))
                            .with_type("invalid_request_error")
                            .with_code("model_not_found"),
                    }),
                )
                    .into_response());
            }
        };

        if model_config.tasks.is_empty() {
            return Err((StatusCode::SERVICE_UNAVAILABLE, Json(ErrorResponse {
                error: ApiError::new(format!("Model '{}' has no verified input/output tasks; add verified task metadata before inference.", model_config.id))
                    .with_type("invalid_request_error").with_code("model_tasks_unverified"),
            })).into_response());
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
            false
        };

        if no_swap && !was_resident && model_config.is_local() {
            return Err((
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
                .into_response());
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

        let guard = ConcurrencyGuard {
            concurrency: state.concurrency.clone(),
            is_background,
        };

        Ok(Self {
            model_config,
            is_background,
            was_resident,
            foreground_epoch,
            no_swap,
            _guard: guard,
        })
    }

    pub fn attach_headers(&self, state: &Arc<AppState>, mut resp: Response) -> Response {
        super::provenance::attach_model_headers(&mut resp, &self.model_config);
        let hdrs = resp.headers_mut();
        hdrs.insert(
            "x-model-resident",
            HeaderValue::from_static(if self.was_resident { "true" } else { "false" }),
        );
        if !self.was_resident && self.model_config.is_local() {
            if let Some(dur) = state
                .inference
                .registry
                .lock()
                .ok()
                .and_then(|r| r.get_load_duration_ms(&self.model_config.id))
            {
                if let Ok(val) = HeaderValue::from_str(&dur.to_string()) {
                    hdrs.insert("x-model-load-duration-ms", val);
                }
            }
            if let Some(evicted) = state
                .inference
                .registry
                .lock()
                .ok()
                .and_then(|r| r.get_load_eviction(&self.model_config.id))
            {
                if let Ok(val) = HeaderValue::from_str(&evicted) {
                    hdrs.insert("x-model-evicted", val);
                }
            }
        }
        if let Some(heads) = self.model_config.mtp_heads() {
            if let Ok(val) = HeaderValue::from_str(&heads.to_string()) {
                hdrs.insert("x-mtp-heads", val);
            }
        }
        resp
    }

    #[allow(clippy::result_large_err)]
    pub async fn execute_task(
        &self,
        state: &Arc<AppState>,
        engine: Arc<dyn InferenceEngine>,
        task: InferenceTaskRequest,
    ) -> Result<InferenceOutput, Response> {
        if self.is_background {
            if state
                .concurrency
                .foreground_epoch
                .load(std::sync::atomic::Ordering::SeqCst)
                != self.foreground_epoch
                || state
                    .concurrency
                    .active_foreground
                    .load(std::sync::atomic::Ordering::SeqCst)
                    > 0
            {
                return Err(self.yielded_response(state));
            }
            if !engine.supports_task_cancellation(&task) {
                return Err(self.attach_headers(
                    state,
                    (
                        StatusCode::SERVICE_UNAVAILABLE,
                        [(header::RETRY_AFTER, "1")],
                        Json(ErrorResponse {
                            error: ApiError::new(
                                "This engine does not support background cancellation",
                            )
                            .with_type("server_busy")
                            .with_code("background_unsupported"),
                        }),
                    )
                        .into_response(),
                ));
            }
        }
        super::task::Requirements::task(&task).check(state, &self.model_config, Some(&engine))?;
        let engine_clone = engine.clone();
        let task_clone = task.clone();
        let start_time = std::time::Instant::now();
        let model_id = self.model_config.id.clone();

        let is_completed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let cancel_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));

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

        let result = if self.is_background {
            let exec_handle = crate::telemetry::spawn_blocking(move || {
                let gen_start = std::time::Instant::now();
                let res = engine_clone
                    .execute(&task_clone, None)
                    .map_err(|e| e.to_string());
                (res, gen_start.elapsed())
            });
            let yield_notified = state.concurrency.wait_for_foreground(self.foreground_epoch);
            tokio::select! {
                join_res = exec_handle => {
                    match join_res {
                        Ok((Ok(out), gen_dur)) => {
                            crate::telemetry::record_completion(
                                &model_id,
                                start_time.elapsed().as_millis(),
                                out.usage.prompt_tokens,
                                out.usage.completion_tokens,
                                gen_dur.as_millis(),
                            );
                            Ok(out)
                        }
                        Ok((Err(err), _)) => {
                            crate::telemetry::record_failure(
                                &model_id,
                                500,
                                start_time.elapsed().as_millis(),
                                &err,
                            );
                            Err(self.attach_headers(state, (
                                StatusCode::INTERNAL_SERVER_ERROR,
                                Json(ErrorResponse { error: ApiError::new(err) }),
                            ).into_response()))
                        }
                        Err(join_err) => {
                            Err(self.attach_headers(state, (
                                StatusCode::INTERNAL_SERVER_ERROR,
                                Json(ErrorResponse { error: ApiError::new(format!("Execution error: {join_err}")) }),
                            ).into_response()))
                        }
                    }
                }
                _ = yield_notified => {
                    engine.cancel();
                    crate::telemetry::record_failure(
                        &model_id,
                        503,
                        start_time.elapsed().as_millis(),
                        "background task yielded to foreground request",
                    );
                    Err(self.attach_headers(state, (
                        StatusCode::SERVICE_UNAVAILABLE,
                        [(header::RETRY_AFTER, "1")],
                        Json(ErrorResponse {
                            error: ApiError::new("Background request yielded to foreground request")
                                .with_type("server_busy")
                                .with_code("yielded"),
                        }),
                    ).into_response()))
                }
            }
        } else {
            let join_res = crate::telemetry::spawn_blocking(move || {
                let gen_start = std::time::Instant::now();
                let res = engine_clone
                    .execute(&task_clone, None)
                    .map_err(|e| e.to_string());
                (res, gen_start.elapsed())
            })
            .await;
            match join_res {
                Ok((Ok(out), gen_dur)) => {
                    crate::telemetry::record_completion(
                        &model_id,
                        start_time.elapsed().as_millis(),
                        out.usage.prompt_tokens,
                        out.usage.completion_tokens,
                        gen_dur.as_millis(),
                    );
                    Ok(out)
                }
                Ok((Err(err), _)) => {
                    crate::telemetry::record_failure(
                        &model_id,
                        500,
                        start_time.elapsed().as_millis(),
                        &err,
                    );
                    Err(self.attach_headers(
                        state,
                        (
                            StatusCode::INTERNAL_SERVER_ERROR,
                            Json(ErrorResponse {
                                error: ApiError::new(err),
                            }),
                        )
                            .into_response(),
                    ))
                }
                Err(join_err) => Err(self.attach_headers(
                    state,
                    (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(ErrorResponse {
                            error: ApiError::new(format!("Execution error: {join_err}")),
                        }),
                    )
                        .into_response(),
                )),
            }
        };
        is_completed.store(true, std::sync::atomic::Ordering::Relaxed);
        if cancel_flag.load(std::sync::atomic::Ordering::Relaxed) {
            crate::telemetry::record_failure(
                &model_id,
                499,
                start_time.elapsed().as_millis(),
                "client disconnected during execution",
            );
        }
        result
    }
}
