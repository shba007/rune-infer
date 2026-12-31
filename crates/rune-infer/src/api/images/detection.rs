use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use std::sync::Arc;

use crate::api::AppState;
use crate::inference::types::{InferenceTaskRequest, InferenceTaskResponse};
use crate::media::decode_media;
use crate::types::{
    ApiError, DetectObjectsRequest, ErrorResponse, ImageEmbeddingsRequest, ImageGroundingRequest,
    RecognizeObjectsRequest,
};

#[axum::debug_handler]
pub async fn portrait_matting_handler(
    State(state): State<Arc<AppState>>,
    headers: axum::http::HeaderMap,
    Json(request): Json<crate::types::ImageSegmentationRequest>,
) -> Response {
    use base64::Engine as _;
    let invalid = |code, message: String| {
        (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: ApiError::new(message)
                    .with_type("invalid_request_error")
                    .with_code(code),
            }),
        )
            .into_response()
    };
    let model_id = request.model.trim().to_owned();
    if model_id.is_empty() {
        return invalid(
            "missing_model",
            "A portrait matting model is required".into(),
        );
    }
    let image = request.image.trim();
    let Some((header, data)) = image.split_once(',') else {
        return invalid(
            "invalid_image",
            "Provide an image as a base64 data URI".into(),
        );
    };
    if !matches!(
        header.to_ascii_lowercase().as_str(),
        "data:image/png;base64" | "data:image/jpeg;base64" | "data:image/webp;base64"
    ) || data.len() > 32 * 1024 * 1024 * 4 / 3 + 4
    {
        return invalid(
            "invalid_image",
            "Expected a PNG, JPEG or WebP data URI up to 32 MiB".into(),
        );
    }
    let bytes = match base64::engine::general_purpose::STANDARD.decode(data) {
        Ok(bytes) if bytes.len() <= 32 * 1024 * 1024 => bytes,
        _ => return invalid("invalid_image", "Invalid or oversized base64 image".into()),
    };
    if let Err(error) = crate::inference::engines::onnx::validate_matting_image(&bytes) {
        return invalid(
            "invalid_image",
            format!("Cannot process portrait image: {error}"),
        );
    }
    let task = InferenceTaskRequest::PortraitMatting {
        model: Some(model_id.clone()),
        image_bytes: bytes,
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
            InferenceTaskResponse::PortraitMatting(result) => Json(result).into_response(),
            _ => (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorResponse {
                    error: ApiError::new("Model did not produce an alpha matte")
                        .with_type("server_error")
                        .with_code("invalid_matte"),
                }),
            )
                .into_response(),
        },
    )
}

#[axum::debug_handler]
pub async fn image_segmentation_handler(
    State(state): State<Arc<AppState>>,
    headers: axum::http::HeaderMap,
    Json(request): Json<crate::types::ImageSegmentationRequest>,
) -> Response {
    let model_id = request.model.trim().to_string();
    let image_uri = request.image.trim().to_string();
    if model_id.is_empty() || image_uri.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: ApiError::new("'model' and 'image' must be non-empty strings.")
                    .with_type("invalid_request_error"),
            }),
        )
            .into_response();
    }
    let prompted = state.config().models.iter().any(|m| {
        m.id == model_id
            && m.capabilities
                .as_ref()
                .is_some_and(|c| c.iter().any(|v| v == "Prompted Segmentation"))
    });
    let prompt = match (prompted, request.point, request.bbox) {
        (true, Some([x, y]), None) => Some([x, y, 0., 0., 1., -1.]),
        (true, None, Some([x, y, r, b])) if x < r && y < b => Some([x, y, r, b, 2., 3.]),
        (false, None, None) => None,
        _ => return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: ApiError::new(if prompted {
                    "Supply exactly one point [x,y] or box [left,top,right,bottom] in image pixels"
                } else {
                    "This model does not accept a point or box"
                })
                .with_type("invalid_request_error"),
            }),
        )
            .into_response(),
    };
    let decoded = tokio::task::spawn_blocking(move || {
        if prompted {
            use base64::Engine as _;
            let (mime, data) = image_uri.split_once(',')?;
            if !matches!(
                mime,
                "data:image/jpeg;base64" | "data:image/png;base64" | "data:image/webp;base64"
            ) {
                return None;
            }
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(data)
                .ok()?;
            let (w, h) = crate::inference::engines::onnx::validate_matting_image(&bytes).ok()?;
            Some((bytes, w, h))
        } else {
            decode_media(&image_uri, (2048, 2048))
                .ok()?
                .into_iter()
                .next()
        }
    })
    .await;
    let Ok(Some((image_bytes, width, height))) = decoded else {
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: ApiError::new("Invalid image. For SAM use a PNG, JPEG or WebP data URI.")
                    .with_type("invalid_request_error"),
            }),
        )
            .into_response();
    };
    if let Some([x, y, r, b, _, _]) = prompt
        && (x < 0.
            || y < 0.
            || x >= width as f32
            || y >= height as f32
            || r > width as f32
            || b > height as f32)
    {
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: ApiError::new("Prompt outside image").with_type("invalid_request_error"),
            }),
        )
            .into_response();
    }
    let task = InferenceTaskRequest::ImageSegmentation {
        prompt,
        model: Some(model_id.clone()),
        image_bytes,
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
            InferenceTaskResponse::Segmentation(result) => Json(result).into_response(),
            _ => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
        },
    )
}

#[axum::debug_handler]
pub async fn image_classification_handler(
    State(state): State<Arc<AppState>>,
    headers: axum::http::HeaderMap,
    Json(request): Json<crate::types::ImageClassificationRequest>,
) -> Response {
    let model_id = request.model.trim().to_string();
    let image_uri = request.image.trim().to_string();
    if model_id.is_empty() || image_uri.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: ApiError::new("'model' and 'image' must be non-empty strings.")
                    .with_type("invalid_request_error"),
            }),
        )
            .into_response();
    }
    if request.top_k.is_some_and(|k| k == 0 || k > 100) {
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: ApiError::new("'top_k' must be between 1 and 100.")
                    .with_type("invalid_request_error")
                    .with_param("top_k"),
            }),
        )
            .into_response();
    }
    let decoded = tokio::task::spawn_blocking(move || decode_media(&image_uri, (2048, 2048))).await;
    let (image_bytes, _, _) = match decoded {
        Ok(Ok(frames)) if !frames.is_empty() => frames.into_iter().next().unwrap(),
        _ => return StatusCode::BAD_REQUEST.into_response(),
    };
    let task = InferenceTaskRequest::ImageClassification {
        model: Some(model_id.clone()),
        image_bytes,
        top_k: request.top_k,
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
            InferenceTaskResponse::Classification(result) => Json(result).into_response(),
            _ => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
        },
    )
}

#[axum::debug_handler]
pub async fn detect_objects_handler(
    State(state): State<Arc<AppState>>,
    headers: axum::http::HeaderMap,
    Json(request): Json<DetectObjectsRequest>,
) -> Response {
    let image_uri = match request.image {
        Some(ref img) if !img.trim().is_empty() => img.trim().to_string(),
        _ => {
            return (
                StatusCode::BAD_REQUEST,
                Json(ErrorResponse {
                    error: ApiError::new(
                        "'image' is a required string field containing a URL or base64 data URI.",
                    )
                    .with_type("invalid_request_error")
                    .with_param("image")
                    .with_code("missing_required_image"),
                }),
            )
                .into_response();
        }
    };

    let model_id = request
        .model
        .filter(|m| !m.trim().is_empty())
        .unwrap_or_else(|| "yolo-11x-detection".to_string());

    let uri_for_decode = image_uri.clone();
    let decoded_frames = match tokio::task::spawn_blocking(move || {
        decode_media(&uri_for_decode, (2048, 2048))
    })
    .await
    {
        Ok(Ok(frames)) if !frames.is_empty() => frames,
        _ => return StatusCode::BAD_REQUEST.into_response(),
    };

    let (image_bytes, _, _) = decoded_frames.into_iter().next().unwrap();
    let task = InferenceTaskRequest::DetectObjects {
        model: Some(model_id.clone()),
        image_bytes,
        face_box: request.face_box,
        body_box: request.body_box,
        prompt: request.prompt,
        categories: request.categories,
        confidence_threshold: request.confidence_threshold,
        iou_threshold: request.iou_threshold,
        features: request.features.unwrap_or_default(),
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
            InferenceTaskResponse::Detection(det) => Json(det).into_response(),
            _ => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
        },
    )
}

#[axum::debug_handler]
pub async fn image_embeddings_handler(
    State(state): State<Arc<AppState>>,
    headers: axum::http::HeaderMap,
    Json(request): Json<ImageEmbeddingsRequest>,
) -> Response {
    let image_uri = match request.image {
        Some(ref img) if !img.trim().is_empty() => img.trim().to_string(),
        _ => {
            return (
                StatusCode::BAD_REQUEST,
                Json(ErrorResponse {
                    error: ApiError::new("'image' is a required string field.")
                        .with_type("invalid_request_error")
                        .with_param("image")
                        .with_code("missing_required_image"),
                }),
            )
                .into_response();
        }
    };

    if let Some(ref regs) = request.regions {
        for (idx, reg) in regs.iter().enumerate() {
            for &coord in &reg.box_ {
                if coord < 0.0 || coord > 1.0 {
                    return (
                        StatusCode::BAD_REQUEST,
                        Json(ErrorResponse {
                            error: ApiError::new("Region bounding box coordinates must be normalized between 0.0 and 1.0.")
                                .with_type("invalid_request_error")
                                .with_param(format!("regions[{}].box", idx))
                                .with_code("invalid_box_coordinates"),
                        }),
                    )
                        .into_response();
                }
            }
        }
    }

    let model_id = request
        .model
        .filter(|m| !m.trim().is_empty())
        .unwrap_or_else(|| "clip-vit-large-patch14".to_string());

    let decoded_frames = match decode_media(&image_uri, (2048, 2048)) {
        Ok(frames) if !frames.is_empty() => frames,
        _ => return StatusCode::BAD_REQUEST.into_response(),
    };

    let (image_bytes, _, _) = decoded_frames.into_iter().next().unwrap();
    let task = InferenceTaskRequest::ImageEmbedding {
        model: Some(model_id.clone()),
        image_bytes,
        regions: request.regions,
        face_landmarks: request.face_landmarks,
        encoding_format: request.encoding_format,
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
            InferenceTaskResponse::ImageEmbedding(emb) => Json(emb).into_response(),
            _ => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
        },
    )
}

#[axum::debug_handler]
pub async fn recognize_objects_handler(
    State(state): State<Arc<AppState>>,
    headers: axum::http::HeaderMap,
    Json(request): Json<RecognizeObjectsRequest>,
) -> Response {
    let image_uri = match request.image {
        Some(ref img) if !img.trim().is_empty() => img.trim().to_string(),
        _ => return StatusCode::BAD_REQUEST.into_response(),
    };

    let model_id = request
        .model
        .filter(|m| !m.trim().is_empty())
        .unwrap_or_else(|| "clip-vit-large-patch14".to_string());

    let decoded_frames = match decode_media(&image_uri, (2048, 2048)) {
        Ok(frames) if !frames.is_empty() => frames,
        _ => return StatusCode::BAD_REQUEST.into_response(),
    };

    let (image_bytes, _, _) = decoded_frames.into_iter().next().unwrap();
    let task = InferenceTaskRequest::RecognizeObjects {
        model: Some(model_id.clone()),
        image_bytes,
        top_k: request.top_k.unwrap_or(3),
        targets: request.targets,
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
            InferenceTaskResponse::Recognition(rec) => Json(rec).into_response(),
            _ => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
        },
    )
}

#[axum::debug_handler]
pub async fn image_grounding_handler(
    State(state): State<Arc<AppState>>,
    headers: axum::http::HeaderMap,
    Json(request): Json<ImageGroundingRequest>,
) -> Response {
    if request.query.trim().is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: ApiError::new(
                    "'query' (or 'target') is a required non-empty string parameter specifying what UI element or object to locate.",
                )
                .with_type("invalid_request_error")
                .with_param("query")
                .with_code("missing_query"),
            }),
        )
            .into_response();
    }

    let image_uri = match request.image {
        Some(ref img) if !img.trim().is_empty() => img.trim().to_string(),
        _ => {
            return (
                StatusCode::BAD_REQUEST,
                Json(ErrorResponse {
                    error: ApiError::new(
                        "'image' is a required string field containing an image URL or base64 data URI.",
                    )
                    .with_type("invalid_request_error")
                    .with_param("image")
                    .with_code("missing_required_image"),
                }),
            )
                .into_response();
        }
    };

    let model_id = match request.model {
        Some(ref m) if !m.trim().is_empty() => m.trim().to_string(),
        _ => match state.config().models.iter().find(|m| m.is_vision()) {
            Some(m) => m.id.clone(),
            None => "qwen3.8-27b-ud-iq3-s".to_string(),
        },
    };

    let gate = match crate::api::ModelExecutionGate::enter(&state, &headers, &model_id) {
        Ok(g) => g,
        Err(resp) => return resp,
    };

    let max_dims = gate.model_config.max_dimensions();

    let uri_for_decode = image_uri.clone();
    let decoded_frames =
        match tokio::task::spawn_blocking(move || decode_media(&uri_for_decode, max_dims)).await {
            Ok(Ok(frames)) if !frames.is_empty() => frames,
            Ok(Err(err_resp)) => {
                return gate.attach_headers(
                    &state,
                    (StatusCode::BAD_REQUEST, Json(err_resp)).into_response(),
                );
            }
            _ => {
                return gate.attach_headers(
                    &state,
                    (
                        StatusCode::BAD_REQUEST,
                        Json(ErrorResponse {
                            error: ApiError::new(
                                "Failed to decode provided image for visual grounding.",
                            )
                            .with_type("invalid_request_error"),
                        }),
                    )
                        .into_response(),
                );
            }
        };

    let (image_bytes, w, h) = decoded_frames.into_iter().next().unwrap();
    let task = InferenceTaskRequest::ImageGrounding {
        model: Some(gate.model_config.id.clone()),
        image_bytes,
        query: request.query,
        width: w,
        height: h,
    };

    let output = match gate.run_task(&state, task).await {
        Ok(out) => out,
        Err(err_resp) => return err_resp,
    };

    match output.response {
        InferenceTaskResponse::Grounding(grounding) => {
            gate.attach_headers(&state, Json(grounding).into_response())
        }
        _ => gate.attach_headers(
            &state,
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorResponse {
                    error: ApiError::new("Unexpected response type from vision grounding engine"),
                }),
            )
                .into_response(),
        ),
    }
}
