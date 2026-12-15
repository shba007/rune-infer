use std::collections::BTreeMap;
use std::sync::{Arc, LazyLock};

use axum::Json;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use serde_json::{Value, json};

use super::{Master, api_error, available_models, has_key, unauthorized};

pub(super) const WORKER_ONLY_HEADER: &str = "x-rune-worker-only";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ResolveRequest {
    operation: String,
    max_estimated_latency_ms: Option<u64>,
}

#[derive(Deserialize)]
struct Profile {
    model: String,
    engine: String,
    evidence: String,
    warm_ms: Option<u64>,
    cold_ms: Option<u64>,
}

#[derive(Deserialize)]
struct Operation {
    task: String,
    path: String,
    request_schema: Value,
    response_content_type: String,
    profiles: Vec<Profile>,
}

static OPERATIONS: LazyLock<BTreeMap<String, Operation>> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../../config/routes.json"))
        .expect("invalid bundled route contracts")
});

pub(super) async fn handler(
    State(master): State<Arc<Master>>,
    headers: HeaderMap,
    Json(request): Json<ResolveRequest>,
) -> Response {
    if !has_key(&headers, &master.api_key) {
        return unauthorized();
    }
    let Some(operation) = OPERATIONS.get(&request.operation) else {
        return api_error(
            StatusCode::BAD_REQUEST,
            "unsupported_route_operation",
            "Choose a supported routing operation.",
        );
    };

    let models = available_models(&master);
    let selected = operation
        .profiles
        .iter()
        .filter_map(|profile| {
            let model = models.get(&profile.model)?;
            if model.installed != Some(true)
                || model.locality.as_deref() != Some("worker")
                || model
                    .engine
                    .as_deref()
                    .map(crate::engine_inventory::engine_id)
                    != Some(crate::engine_inventory::engine_id(&profile.engine))
                || !model.tasks.contains(&operation.task)
            {
                return None;
            }
            let estimate = if model.resident == Some(true) {
                profile.warm_ms
            } else {
                profile.cold_ms
            };
            if let Some(limit) = request.max_estimated_latency_ms
                && estimate.is_none_or(|ms| ms > limit)
            {
                return None;
            }
            Some((profile, estimate))
        })
        .min_by_key(|(profile, estimate)| (estimate.unwrap_or(u64::MAX), &profile.model));

    let Some((profile, estimate)) = selected else {
        let message = if request.max_estimated_latency_ms.is_some() {
            "No registered worker advertises a reviewed model matching this operation and latency constraint."
        } else {
            "No registered worker advertises an installed, reviewed model for this operation."
        };
        return api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "no_eligible_route",
            message,
        );
    };

    Json(json!({
        "operation": request.operation,
        "model": profile.model,
        "engine": profile.engine,
        "quality_evidence": profile.evidence,
        "estimated_latency_ms": estimate,
        "call": {
            "method": "POST",
            "path": operation.path,
            "headers": { WORKER_ONLY_HEADER: "true", "Content-Type": "application/json" },
            "request_schema": operation.request_schema,
            "response_content_type": operation.response_content_type,
        }
    }))
    .into_response()
}
