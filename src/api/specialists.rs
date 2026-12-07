use super::{
    AppState, MeshRequest, ModelExecutionGate, audio, images, local_execution,
    mesh_generation_handler, nlu, videos,
};
use crate::inference::types::{InferenceTaskRequest, InferenceTaskResponse, MattingVideoFormat};
use crate::types::{
    DetectObjectsRequest, ImageClassificationRequest, ImageEmbeddingsRequest,
    ImageGroundingRequest, ImageRestorationRequest, ImageSegmentationRequest,
    ImageStyleTransferRequest, ImageUpscaleRequest, NluIntentRequest, RecognizeObjectsRequest,
    VideoGenerationRequest,
};
use axum::Json;
use axum::extract::{FromRequest, Multipart, Request, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use std::sync::Arc;

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum SpecialistRequest {
    DetectObjects(DetectObjectsRequest),
    ImageSegmentation(ImageSegmentationRequest),
    ImageClassification(ImageClassificationRequest),
    PortraitMatting(ImageSegmentationRequest),
    VideoMatting(VideoMattingRequest),
    ImageEmbedding(ImageEmbeddingsRequest),
    RecognizeObjects(RecognizeObjectsRequest),
    ImageGrounding(ImageGroundingRequest),
    ImageUpscale(ImageUpscaleRequest),
    ImageRestoration(ImageRestorationRequest),
    ImageStyleTransfer(ImageStyleTransferRequest),
    VideoGeneration(VideoGenerationRequest),
    MeshGeneration(MeshRequest),
    NluIntent(NluIntentRequest),
}

impl SpecialistRequest {
    async fn execute(self, state: Arc<AppState>, headers: HeaderMap) -> Response {
        let state = State(state);
        match self {
            Self::DetectObjects(body) => {
                images::detect_objects_handler(state, headers, Json(body)).await
            }
            Self::ImageSegmentation(body) => {
                images::image_segmentation_handler(state, headers, Json(body)).await
            }
            Self::ImageClassification(body) => {
                images::image_classification_handler(state, headers, Json(body)).await
            }
            Self::PortraitMatting(body) => {
                images::portrait_matting_handler(state, headers, Json(body)).await
            }
            Self::VideoMatting(body) => body.execute(state.0, headers).await,
            Self::ImageEmbedding(body) => {
                images::image_embeddings_handler(state, headers, Json(body)).await
            }
            Self::RecognizeObjects(body) => {
                images::recognize_objects_handler(state, headers, Json(body)).await
            }
            Self::ImageGrounding(body) => {
                images::image_grounding_handler(state, headers, Json(body)).await
            }
            Self::ImageUpscale(body) => {
                images::image_upscale_handler(state, headers, Json(body)).await
            }
            Self::ImageRestoration(body) => {
                images::image_restoration_handler(state, headers, Json(body)).await
            }
            Self::ImageStyleTransfer(body) => {
                images::image_style_transfer_handler(state, headers, Json(body)).await
            }
            Self::VideoGeneration(body) => {
                videos::video_generation_handler(state, headers, Json(body)).await
            }
            Self::MeshGeneration(body) => mesh_generation_handler(state, headers, Json(body)).await,
            Self::NluIntent(body) => nlu::nlu_intents_handler(state, headers, Json(body)).await,
        }
    }
}

#[derive(Deserialize)]
struct VideoMattingRequest {
    model: String,
    video: String,
}

impl VideoMattingRequest {
    async fn execute(self, state: Arc<AppState>, headers: HeaderMap) -> Response {
        use crate::inference::engines::onnx::video_matting::MAX_INPUT_BYTES;
        use base64::Engine as _;

        let invalid = || {
            local_execution::error(
                StatusCode::BAD_REQUEST,
                "invalid_video",
                "Provide a base64 MP4 or WebM data URI up to 16 MiB",
            )
        };
        let (format, payload) = match self.video.split_once(',') {
            Some(("data:video/mp4;base64", payload)) => (MattingVideoFormat::Mp4, payload),
            Some(("data:video/webm;base64", payload)) => (MattingVideoFormat::Webm, payload),
            _ => return invalid(),
        };
        if payload.len() > MAX_INPUT_BYTES.div_ceil(3) * 4 {
            return invalid();
        }
        let video_bytes = match base64::engine::general_purpose::STANDARD.decode(payload) {
            Ok(bytes) if !bytes.is_empty() && bytes.len() <= MAX_INPUT_BYTES => bytes,
            _ => return invalid(),
        };
        let model = self.model.trim();
        if model.is_empty() {
            return local_execution::error(
                StatusCode::BAD_REQUEST,
                "model_required",
                "A model ID is required",
            );
        }
        let task = InferenceTaskRequest::VideoMatting {
            video_bytes,
            format,
        };
        let gate = match ModelExecutionGate::enter(&state, &headers, model) {
            Ok(gate) => gate,
            Err(response) => return response,
        };
        let engine = match gate.load_task_engine(&state, &task).await {
            Ok(engine) => engine,
            Err(response) => return response,
        };
        match gate.execute_task(&state, engine, task).await {
            Ok(output) => match output.response {
                InferenceTaskResponse::VideoMatting(result) => {
                    gate.attach_headers(&state, Json(result).into_response())
                }
                _ => local_execution::error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "invalid_matte",
                    "Model did not produce a transparent video",
                ),
            },
            Err(response) => response,
        }
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum MultipartTask {
    SpeechToSpeech,
}

pub(super) async fn multipart(
    task: MultipartTask,
    state: Arc<AppState>,
    request: Request,
) -> Response {
    let headers = request.headers().clone();
    let form = match Multipart::from_request(request, &state).await {
        Ok(form) => form,
        Err(error) => return error.into_response(),
    };
    match task {
        MultipartTask::SpeechToSpeech => {
            audio::speech_to_speech_handler(State(state), headers, form).await
        }
    }
}

pub(super) async fn json(state: Arc<AppState>, request: Request) -> Response {
    let headers = request.headers().clone();
    let Json(body) = match Json::<serde_json::Value>::from_request(request, &state).await {
        Ok(body) => body,
        Err(error) => return error.into_response(),
    };
    if let Ok(specialist) = SpecialistRequest::deserialize(&body) {
        return specialist.execute(state, headers).await;
    }
    let Some(model) = body
        .get("model")
        .and_then(serde_json::Value::as_str)
        .filter(|id| !id.trim().is_empty())
    else {
        return local_execution::error(
            StatusCode::BAD_REQUEST,
            "model_required",
            "A model ID is required",
        );
    };
    let task = match InferenceTaskRequest::deserialize(&body) {
        Ok(task) => task,
        Err(error) => {
            return local_execution::error(
                StatusCode::BAD_REQUEST,
                "invalid_specialist_request",
                &error.to_string(),
            );
        }
    };
    let gate = match ModelExecutionGate::enter(&state, &headers, model) {
        Ok(gate) => gate,
        Err(response) => return response,
    };
    let engine = match gate.load_task_engine(&state, &task).await {
        Ok(engine) => engine,
        Err(response) => return response,
    };
    match gate.execute_task(&state, engine, task).await {
        Ok(output) => gate.attach_headers(&state, Json(output).into_response()),
        Err(response) => response,
    }
}
