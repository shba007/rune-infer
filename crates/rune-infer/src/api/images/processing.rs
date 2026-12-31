use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use std::sync::Arc;

use crate::api::AppState;
use crate::inference::types::{InferenceTaskRequest, InferenceTaskResponse};
use crate::media::decode_media;
use crate::types::{ImageRestorationRequest, ImageStyleTransferRequest, ImageUpscaleRequest};

#[axum::debug_handler]
pub async fn image_upscale_handler(
    State(state): State<Arc<AppState>>,
    headers: axum::http::HeaderMap,
    Json(request): Json<ImageUpscaleRequest>,
) -> Response {
    let invalid = |message: &str| {
        (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"error":{
                "message":message, "type":"invalid_request_error"
            }})),
        )
            .into_response()
    };
    let scale = request.scale.unwrap_or(4);
    if !matches!(scale, 2 | 4)
        || request
            .response_format
            .as_deref()
            .is_some_and(|f| f != "b64_json")
    {
        return invalid("Use scale 2 or 4 and response_format b64_json");
    }
    let Some(uri) = request
        .image
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return invalid("An image is required");
    };
    let image_bytes = match crate::media::image_source_bytes(uri) {
        Ok(bytes) => bytes,
        Err(error) => return (StatusCode::BAD_REQUEST, Json(error)).into_response(),
    };
    let Ok((width, height)) = image::ImageReader::new(std::io::Cursor::new(&image_bytes))
        .with_guessed_format()
        .map_err(image::ImageError::IoError)
        .and_then(|reader| reader.into_dimensions())
    else {
        return invalid("Invalid image");
    };
    if let Err(message) =
        crate::inference::engines::sd_server::upscale::dimensions(width, height, scale)
    {
        return invalid(message);
    }
    let model_id = request
        .model
        .filter(|m| !m.trim().is_empty())
        .unwrap_or_else(|| "real-esrgan-x4plus".to_string());

    let task = InferenceTaskRequest::ImageUpscale {
        model: Some(model_id.clone()),
        image_bytes,
        scale,
        response_format: request.response_format,
    };

    let gate = match crate::api::ModelExecutionGate::enter(&state, &headers, &model_id) {
        Ok(gate) => gate,
        Err(resp) => return resp,
    };
    let output = match gate.run_task(&state, task).await {
        Ok(output) => output,
        Err(resp) => return resp,
    };
    gate.attach_headers(
        &state,
        match output.response {
            InferenceTaskResponse::Upscale(up) => Json(up).into_response(),
            _ => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
        },
    )
}

#[axum::debug_handler]
pub async fn image_restoration_handler(
    State(state): State<Arc<AppState>>,
    headers: axum::http::HeaderMap,
    Json(request): Json<ImageRestorationRequest>,
) -> Response {
    let image_uri = match request.image {
        Some(ref img) if !img.trim().is_empty() => img.trim().to_string(),
        _ => return StatusCode::BAD_REQUEST.into_response(),
    };

    let model_id = request
        .model
        .filter(|m| !m.trim().is_empty())
        .unwrap_or_else(|| "codeformer-v0.1".to_string());

    let decoded_frames = match decode_media(&image_uri, (2048, 2048)) {
        Ok(frames) if !frames.is_empty() => frames,
        _ => return StatusCode::BAD_REQUEST.into_response(),
    };

    let (image_bytes, _, _) = decoded_frames.into_iter().next().unwrap();
    let task = InferenceTaskRequest::ImageRestoration {
        model: Some(model_id.clone()),
        image_bytes,
        fidelity_weight: request.fidelity_weight.unwrap_or(0.7),
        face_upsample: request.face_upsample.unwrap_or(true),
        response_format: request.response_format,
    };

    let gate = match crate::api::ModelExecutionGate::enter(&state, &headers, &model_id) {
        Ok(gate) => gate,
        Err(resp) => return resp,
    };
    let output = match gate.run_task(&state, task).await {
        Ok(output) => output,
        Err(resp) => return resp,
    };
    gate.attach_headers(
        &state,
        match output.response {
            InferenceTaskResponse::Restoration(rest) => Json(rest).into_response(),
            _ => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
        },
    )
}

#[axum::debug_handler]
pub async fn image_style_transfer_handler(
    State(state): State<Arc<AppState>>,
    headers: axum::http::HeaderMap,
    Json(request): Json<ImageStyleTransferRequest>,
) -> Response {
    let content_uri = match request.content_image {
        Some(ref img) if !img.trim().is_empty() => img.trim().to_string(),
        _ => return StatusCode::BAD_REQUEST.into_response(),
    };
    let style_uri = match request.style_image {
        Some(ref img) if !img.trim().is_empty() => img.trim().to_string(),
        _ => return StatusCode::BAD_REQUEST.into_response(),
    };

    let model_id = request
        .model
        .filter(|m| !m.trim().is_empty())
        .unwrap_or_else(|| "neural-style-v2".to_string());

    let c_frames = match decode_media(&content_uri, (2048, 2048)) {
        Ok(f) if !f.is_empty() => f,
        _ => return StatusCode::BAD_REQUEST.into_response(),
    };
    let s_frames = match decode_media(&style_uri, (2048, 2048)) {
        Ok(f) if !f.is_empty() => f,
        _ => return StatusCode::BAD_REQUEST.into_response(),
    };

    let (content_bytes, _, _) = c_frames.into_iter().next().unwrap();
    let (style_bytes, _, _) = s_frames.into_iter().next().unwrap();

    let task = InferenceTaskRequest::ImageStyleTransfer {
        model: Some(model_id.clone()),
        content_bytes,
        style_bytes,
        strength: request.strength.unwrap_or(0.85),
        response_format: request.response_format,
    };

    let gate = match crate::api::ModelExecutionGate::enter(&state, &headers, &model_id) {
        Ok(gate) => gate,
        Err(resp) => return resp,
    };
    let output = match gate.run_task(&state, task).await {
        Ok(output) => output,
        Err(resp) => return resp,
    };
    gate.attach_headers(
        &state,
        match output.response {
            InferenceTaskResponse::StyleTransfer(st) => Json(st).into_response(),
            _ => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
        },
    )
}
