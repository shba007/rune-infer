//! Ordered placement of one request. Each model, in the caller's order, is tried on
//! every worker that has it and then in the cloud, until one gives a final answer.
//! A response that has started, or a request lost after delivery, is never replayed.

use std::collections::{BTreeMap, HashSet};

use axum::body::Bytes;
use axum::http::header::RETRY_AFTER;
use axum::http::{HeaderMap, HeaderValue, StatusCode, Uri};
use axum::response::Response;
use serde_json::value::RawValue;

use super::{
    Delivered, Master, api_error, available_models, blocked_reason, forward, resolve, worker_for,
};
use crate::config::ModelConfig;
use crate::types::ChatCompletionRequest;

/// The caller's promise-me-my-own-hardware flag.
pub(super) const SENSITIVE_HEADER: &str = "x-rune-sensitive";
/// Where the answering model ran: `personal-device`, `worker` or `cloud`.
const PLACEMENT_HEADER: &str = "x-rune-placement";
const LOCAL_ONLY_HEADER: &str = "x-rune-local-only";
const FALLBACK_FIELD: &str = "fallback_models";
const MAX_FALLBACKS: usize = 8;
const CHAT: &str = "chat/completions";

/// A malformed value is an error, never an unprotected request.
pub(super) fn sensitive(headers: &HeaderMap) -> Result<bool, Box<Response>> {
    let mut values = headers.get_all(SENSITIVE_HEADER).iter();
    match (values.next(), values.next()) {
        (None, _) => Ok(false),
        (Some(value), None) if value == "1" => Ok(true),
        _ => Err(Box::new(api_error(
            StatusCode::BAD_REQUEST,
            "invalid_sensitive_constraint",
            "x-rune-sensitive must occur once with value 1",
        ))),
    }
}

/// One model to try, with the request body that names it.
pub(super) struct Candidate {
    model: String,
    body: Bytes,
}

/// The requested model, then the caller's `fallback_models`.
pub(super) fn candidates(model: String, body: Bytes) -> Result<Vec<Candidate>, Box<Response>> {
    // Nested values are kept byte for byte: reordering a tool schema changes the prompt.
    let Ok(mut fields) = serde_json::from_slice::<BTreeMap<String, Box<RawValue>>>(&body) else {
        return Ok(vec![Candidate { model, body }]);
    };
    let Some(list) = fields.remove(FALLBACK_FIELD) else {
        return Ok(vec![Candidate { model, body }]);
    };
    let invalid = || {
        Box::new(api_error(
            StatusCode::BAD_REQUEST,
            "invalid_fallback_models",
            "fallback_models must list up to 8 different model IDs, none equal to model",
        ))
    };
    let fallbacks = serde_json::from_str::<Option<Vec<String>>>(list.get())
        .map_err(|_| invalid())?
        .unwrap_or_default();
    let mut seen = HashSet::from([model.as_str()]);
    if fallbacks.len() > MAX_FALLBACKS
        || !fallbacks
            .iter()
            .all(|id| !id.trim().is_empty() && seen.insert(id))
    {
        return Err(invalid());
    }
    std::iter::once(model)
        .chain(fallbacks)
        .map(|model| {
            let name = serde_json::value::to_raw_value(&model).map_err(|_| invalid())?;
            fields.insert("model".into(), name);
            let body = serde_json::to_vec(&fields).map_err(|_| invalid())?.into();
            Ok(Candidate { model, body })
        })
        .collect()
}

/// Statuses that say this place could not serve the request, not that the request is wrong.
fn try_elsewhere(status: StatusCode) -> bool {
    status.is_server_error() || matches!(status.as_u16(), 401 | 403 | 404 | 408 | 409 | 413 | 429)
}

fn background(headers: &HeaderMap) -> bool {
    headers
        .get("x-rune-priority")
        .or_else(|| headers.get("x-priority"))
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| {
            value.eq_ignore_ascii_case("background") || value.eq_ignore_ascii_case("low")
        })
}

fn background_refused() -> Response {
    let mut response = api_error(
        StatusCode::SERVICE_UNAVAILABLE,
        "background_unsupported",
        "Cloud chat does not support background requests",
    );
    response
        .headers_mut()
        .insert(RETRY_AFTER, HeaderValue::from_static("1"));
    response
}

fn placed(mut response: Response, placement: &'static str) -> Response {
    response
        .headers_mut()
        .insert(PLACEMENT_HEADER, HeaderValue::from_static(placement));
    response
}

pub(super) async fn place(
    master: &Master,
    operation: &str,
    uri: &Uri,
    headers: &HeaderMap,
    candidates: Vec<Candidate>,
    sensitive: bool,
) -> Response {
    let cloud_allowed =
        operation == CHAT && !sensitive && !headers.contains_key(resolve::WORKER_ONLY_HEADER);
    let background = background(headers);
    let mut headers = headers.clone();
    // The worker then also refuses to proxy a protected chat upstream.
    if sensitive && operation == CHAT {
        headers.insert(LOCAL_ONLY_HEADER, HeaderValue::from_static("1"));
    }
    let requested = candidates
        .first()
        .map(|candidate| candidate.model.clone())
        .unwrap_or_default();
    let mut failure = None;
    let mut attempts = 0;
    let mut unreachable = false;

    for Candidate { model, body } in candidates {
        crate::telemetry::set_request_model(&model);
        let mut tried = HashSet::new();
        loop {
            let next = worker_for(master, &model, false, &|url| {
                !tried.contains(url) && (!sensitive || master.is_private(url))
            });
            let Some(worker) = next else { break };
            tried.insert(worker.url.clone());
            let placement = if master.is_private(&worker.url) {
                "personal-device"
            } else {
                "worker"
            };
            attempts += 1;
            match forward(master, worker, operation, uri, &headers, body.clone()).await {
                Ok(response)
                    if !try_elsewhere(response.status())
                        || response.extensions().get::<Delivered>().is_some() =>
                {
                    log_moved(master, &requested, &model, placement, attempts);
                    return placed(response, placement);
                }
                Ok(response) => failure = Some(placed(response, placement)),
                Err(_) => unreachable = true,
            }
        }
        if cloud_allowed
            && let Some(cloud) = master.cloud.models.iter().find(|entry| entry.id == model)
        {
            // Cloud chat cannot be cancelled, so it takes no background work.
            if background {
                failure.get_or_insert_with(background_refused);
                continue;
            }
            attempts += 1;
            let response = cloud_chat(master, cloud, &body).await;
            if !try_elsewhere(response.status()) {
                log_moved(master, &requested, &model, "cloud", attempts);
                return placed(response, "cloud");
            }
            failure = Some(placed(response, "cloud"));
        }
    }

    // The last place's own answer says more than a summary would.
    if let Some(response) = failure {
        return response;
    }
    if unreachable {
        return super::unavailable();
    }
    if sensitive {
        return api_error(
            StatusCode::FORBIDDEN,
            "private_placement_unavailable",
            "No owner-approved personal device can serve this request",
        );
    }
    // A worker can still serve it for another operation, so check it is blocked everywhere.
    if !available_models(master).contains_key(&requested)
        && let Some(reason) = blocked_reason(master, &requested)
    {
        return crate::api::model_unavailable(&requested, &reason);
    }
    api_error(
        StatusCode::NOT_FOUND,
        "model_not_found",
        "No worker or cloud provider can serve this model and operation",
    )
}

fn log_moved(master: &Master, requested: &str, served: &str, placement: &str, attempts: usize) {
    if attempts > 1 || requested != served {
        let place = match placement {
            "cloud" => "the cloud",
            "personal-device" => "your own device",
            _ => "a worker",
        };
        let instead = if requested == served {
            String::new()
        } else {
            format!(", instead of {requested}")
        };
        master.logs.push(
            "WARN",
            "master::router",
            format!("{served} answered on {place}, on attempt {attempts}{instead}"),
        );
    }
}

async fn cloud_chat(master: &Master, cloud: &ModelConfig, body: &Bytes) -> Response {
    let Ok(request) = serde_json::from_slice::<ChatCompletionRequest>(body) else {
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
    response
}

#[cfg(test)]
mod tests;
