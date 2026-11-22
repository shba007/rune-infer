use super::{AppState, ModelExecutionGate};
use crate::inference::types::{InferenceTaskRequest, InferenceTaskResponse};
use crate::types::{ApiError, ErrorResponse, RerankRequest};
use axum::{
    Json,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
};
use std::sync::Arc;

pub(super) async fn handler(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(request): Json<RerankRequest>,
) -> Response {
    let model = request.model.trim();
    let invalid = if model.is_empty() {
        Some(("model", "Provide a reranker model ID"))
    } else if request.query.trim().is_empty() {
        Some(("query", "Provide a nonempty query"))
    } else if request.documents.is_empty() || request.documents.iter().any(|d| d.trim().is_empty())
    {
        Some((
            "documents",
            "Provide a nonempty array of nonempty documents",
        ))
    } else if request.top_n == Some(0) {
        Some(("top_n", "Provide a positive result limit"))
    } else {
        None
    };
    if let Some((param, message)) = invalid {
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: ApiError::new(message)
                    .with_type("invalid_request_error")
                    .with_param(param),
            }),
        )
            .into_response();
    }
    let gate = match ModelExecutionGate::enter(&state, &headers, model) {
        Ok(gate) => gate,
        Err(response) => return response,
    };
    let task = InferenceTaskRequest::Rerank {
        query: request.query,
        documents: request.documents,
        top_n: request.top_n,
    };
    let engine = match gate.load_task_engine(&state, &task).await {
        Ok(engine) => engine,
        Err(response) => return response,
    };
    let response = match gate.execute_task(&state, engine, task).await {
        Ok(output) => match output.response {
            InferenceTaskResponse::Rerank(result) => Json(result).into_response(),
            _ => (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorResponse {
                    error: ApiError::new("Unexpected response from reranking engine")
                        .with_type("server_error"),
                }),
            )
                .into_response(),
        },
        Err(response) => return response,
    };
    gate.attach_headers(&state, response)
}
