use axum::Json;
use axum::extract::{Multipart, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use std::sync::Arc;

use super::AppState;
use crate::inference::types::{InferenceTaskRequest, InferenceTaskResponse};
use crate::types::{ApiError, AudioSpeechRequest, ErrorResponse};

const MAX_AUDIO_UPLOAD_BYTES: usize = 25 * 1024 * 1024;
const DIARIZED_JSON: &str = "diarized_json";

fn audio_text_response(text: String, format: Option<&str>) -> Response {
    let content_type = match format {
        Some("text") => "text/plain; charset=utf-8",
        Some("srt") => "application/x-subrip; charset=utf-8",
        Some("vtt") => "text/vtt; charset=utf-8",
        _ => return Json(serde_json::json!({ "text": text })).into_response(),
    };
    ([(axum::http::header::CONTENT_TYPE, content_type)], text).into_response()
}

#[cfg(test)]
mod audio_format_tests {
    use super::*;

    #[tokio::test]
    async fn audio_text_response_preserves_raw_bytes_and_json_defaults() {
        let text = "1\r\n00:00:00,000 --> 00:00:01,600\r\nCafé.\r\n";
        for (format, expected_type) in [
            (None, "application/json"),
            (Some("json"), "application/json"),
            (Some("text"), "text/plain; charset=utf-8"),
            (Some("srt"), "application/x-subrip; charset=utf-8"),
            (Some("vtt"), "text/vtt; charset=utf-8"),
        ] {
            let response = audio_text_response(text.into(), format);
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(
                response.headers()[axum::http::header::CONTENT_TYPE],
                expected_type
            );
            let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            if expected_type == "application/json" {
                assert_eq!(
                    serde_json::from_slice::<serde_json::Value>(&bytes).unwrap()["text"],
                    text
                );
            } else {
                assert_eq!(bytes.as_ref(), text.as_bytes());
            }
        }
    }
}

async fn read_limited_field_bytes(
    field: &mut axum::extract::multipart::Field<'_>,
    limit: usize,
) -> Result<Vec<u8>, (StatusCode, Json<ErrorResponse>)> {
    let mut bytes = Vec::new();
    loop {
        match field.chunk().await {
            Ok(Some(chunk)) => {
                if bytes.len() + chunk.len() > limit {
                    return Err((
                        StatusCode::PAYLOAD_TOO_LARGE,
                        Json(ErrorResponse {
                            error: ApiError::new(
                                "Maximum audio file upload size is 25 MB. The uploaded file exceeds this limit.",
                            )
                            .with_type("invalid_request_error")
                            .with_param("file")
                            .with_code("file_too_large"),
                        }),
                    ));
                }
                bytes.extend_from_slice(&chunk);
            }
            Ok(None) => break,
            Err(err) => {
                return Err((
                    StatusCode::BAD_REQUEST,
                    Json(ErrorResponse {
                        error: ApiError::new(format!("Failed reading audio upload stream: {err}"))
                            .with_type("invalid_request_error")
                            .with_param("file"),
                    }),
                ));
            }
        }
    }
    Ok(bytes)
}

fn sanitize_filename(raw: &str) -> String {
    let path = std::path::Path::new(raw);
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("audio.wav");

    let sanitized: String = name
        .chars()
        .filter(|c| c.is_alphanumeric() || *c == '.' || *c == '-' || *c == '_')
        .collect();

    if sanitized.is_empty() || sanitized == "." || sanitized == ".." {
        "audio.wav".to_string()
    } else {
        sanitized
    }
}

#[axum::debug_handler]
pub async fn audio_transcriptions_handler(
    State(state): State<Arc<AppState>>,
    headers: axum::http::HeaderMap,
    mut multipart: Multipart,
) -> Response {
    let mut file_bytes = Vec::new();
    let mut filename = "audio.wav".to_string();
    let mut model_id: Option<String> = None;
    let mut prompt: Option<String> = None;
    let mut language: Option<String> = None;
    let mut temperature: Option<f32> = None;
    let mut response_format: Option<String> = None;
    let mut diarize = false;
    let mut diarization_model: Option<String> = None;
    let mut speaker_threshold: Option<f32> = None;
    let mut max_speakers: Option<usize> = None;

    while let Ok(Some(mut field)) = multipart.next_field().await {
        let name = field.name().unwrap_or("").to_string();
        match name.as_str() {
            "file" => {
                if let Some(fname) = field.file_name() {
                    filename = sanitize_filename(fname);
                }
                match read_limited_field_bytes(&mut field, MAX_AUDIO_UPLOAD_BYTES).await {
                    Ok(bytes) => file_bytes = bytes,
                    Err(err_resp) => return err_resp.into_response(),
                }
            }
            "model" => {
                if let Ok(text) = field.text().await {
                    model_id = Some(text.trim().to_string());
                }
            }
            "prompt" => {
                if let Ok(text) = field.text().await {
                    prompt = Some(text);
                }
            }
            "language" => {
                if let Ok(text) = field.text().await {
                    language = Some(text);
                }
            }
            "temperature" => {
                if let Ok(text) = field.text().await {
                    temperature = text.parse().ok();
                }
            }
            "response_format" => {
                if let Ok(text) = field.text().await {
                    response_format = Some(text);
                }
            }
            "diarize" | "diarization" => {
                if let Ok(text) = field.text().await {
                    let val = text.trim().to_lowercase();
                    diarize = val == "true" || val == "1" || val == "yes";
                }
            }
            "diarization_model" => {
                if let Ok(text) = field.text().await {
                    diarization_model = Some(text.trim().to_string()).filter(|id| !id.is_empty());
                }
            }
            "speaker_threshold" | "threshold" => {
                if let Ok(text) = field.text().await {
                    speaker_threshold = text.trim().parse().ok();
                }
            }
            "max_speakers" => {
                if let Ok(text) = field.text().await {
                    max_speakers = text.trim().parse().ok();
                }
            }
            _ => {}
        }
    }

    if file_bytes.len() > MAX_AUDIO_UPLOAD_BYTES {
        return (
            StatusCode::PAYLOAD_TOO_LARGE,
            Json(ErrorResponse {
                error: ApiError::new(
                    "Maximum audio file upload size is 25 MB. The uploaded file exceeds this limit.",
                )
                .with_type("invalid_request_error")
                .with_param("file")
                .with_code("file_too_large"),
            }),
        )
            .into_response();
    }

    if file_bytes.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: ApiError::new("'file' is a required multipart/form-data field.")
                    .with_type("invalid_request_error")
                    .with_param("file")
                    .with_code("missing_required_file"),
            }),
        )
            .into_response();
    }

    let target_model = match model_id {
        Some(ref m) if !m.is_empty() => m.clone(),
        _ => match state
            .config()
            .models
            .iter()
            .find(|m| m.modality == crate::config::Modality::SpeechToText)
        {
            Some(m) => m.id.clone(),
            None => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(ErrorResponse {
                        error: ApiError::new(
                            "No speech-to-text model specified and none found in catalog",
                        )
                        .with_type("invalid_request_error"),
                    }),
                )
                    .into_response();
            }
        },
    };

    let gate = match crate::api::ModelExecutionGate::enter(&state, &headers, &target_model) {
        Ok(g) => g,
        Err(resp) => return resp,
    };

    let diarized_json = response_format.as_deref() == Some(DIARIZED_JSON);
    let diar_audio_bytes = if diarize || diarized_json {
        Some(file_bytes.clone())
    } else {
        None
    };
    let diar_filename = filename.clone();

    let task = InferenceTaskRequest::AudioTranscription {
        audio_bytes: file_bytes,
        filename,
        prompt,
        language,
        temperature,
        response_format: if diarized_json {
            Some("verbose_json".into())
        } else {
            response_format.clone()
        },
    };

    let engine = match gate.load_task_engine(&state, &task).await {
        Ok(engine) => engine,
        Err(resp) => return resp,
    };

    let mut output = match gate.execute_task(&state, engine, task).await {
        Ok(out) => out,
        Err(resp) => return resp,
    };

    if diarized_json && !matches!(output.response, InferenceTaskResponse::Transcription(_)) {
        return diarized_response_error("The ASR engine did not return a structured transcript.");
    }

    if diarize || diarized_json {
        if let InferenceTaskResponse::Transcription(ref mut trans) = output.response {
            let diar_model_id = if diarized_json {
                diarization_model
            } else {
                None
            }
            .or_else(|| {
                state
                    .config()
                    .models
                    .iter()
                    .find(|model| {
                        if diarized_json {
                            model.is_local()
                                && model
                                    .tasks
                                    .iter()
                                    .any(|task| task == "audio-to-diarization")
                        } else {
                            model.modality == crate::config::Modality::SpeechAnalysis
                        }
                    })
                    .map(|model| model.id.clone())
            });
            let diar_model_id = match diar_model_id {
                Some(id) => id,
                None if diarized_json => {
                    return super::local_execution::error(
                        StatusCode::BAD_REQUEST,
                        "diarization_model_missing",
                        "Select a configured speaker diarization model with diarization_model.",
                    );
                }
                None => "nemotron-3-diarization-100m-q8-0".to_string(),
            };

            let auxiliary_gate =
                match crate::api::ModelExecutionGate::enter(&state, &headers, &diar_model_id) {
                    Ok(gate) => gate,
                    Err(resp) => return resp,
                };

            let diar_task = InferenceTaskRequest::AudioDiarization {
                audio_bytes: diar_audio_bytes.unwrap_or_default(),
                filename: diar_filename.clone(),
                speaker_threshold: if diarized_json {
                    speaker_threshold
                } else {
                    None
                },
                max_speakers: if diarized_json { max_speakers } else { None },
            };

            let diar_engine = match auxiliary_gate.load_task_engine(&state, &diar_task).await {
                Ok(engine) => engine,
                Err(resp) => return resp,
            };
            let diar_output = match auxiliary_gate
                .execute_task(&state, diar_engine, diar_task)
                .await
            {
                Ok(output) => output,
                Err(resp) => return resp,
            };
            if diarized_json {
                let InferenceTaskResponse::Diarization(mut diarization) = diar_output.response
                else {
                    return diarized_response_error(
                        "The diarization engine did not return speaker segments.",
                    );
                };
                attach_transcription_to_diarization(&mut diarization, trans);
                let mut response = diarized_transcription_response(diarization);
                if response.status().is_success() {
                    super::provenance::insert_diarization_headers(
                        response.headers_mut(),
                        &auxiliary_gate.model_config,
                    );
                }
                return gate.attach_headers(&state, response);
            }
            {
                if let InferenceTaskResponse::Diarization(diar) = diar_output.response {
                    trans.speakers = Some(diar.speakers.clone());
                    trans.speaker_activity = Some(diar.speaker_activity);
                    if trans.duration.is_none() || trans.duration == Some(0.0) {
                        trans.duration = Some(diar.duration);
                    }

                    if let Some(serde_json::Value::Array(ref mut segs)) = trans.segments {
                        for seg in segs.iter_mut() {
                            if let serde_json::Value::Object(obj) = seg {
                                let seg_start =
                                    obj.get("start").and_then(|v| v.as_f64()).unwrap_or(0.0);
                                let seg_end =
                                    obj.get("end").and_then(|v| v.as_f64()).unwrap_or(seg_start);

                                let mut best_speaker = None;
                                let mut max_overlap = 0.0;
                                for d in &diar.segments {
                                    let overlap =
                                        (seg_end.min(d.end) - seg_start.max(d.start)).max(0.0);
                                    if overlap > max_overlap {
                                        max_overlap = overlap;
                                        best_speaker = Some(d.speaker.clone());
                                    }
                                }

                                if let Some(spk) = best_speaker {
                                    obj.insert(
                                        "speaker".to_string(),
                                        serde_json::Value::String(spk),
                                    );
                                } else if let Some(first_spk) = diar.speakers.first() {
                                    obj.insert(
                                        "speaker".to_string(),
                                        serde_json::Value::String(first_spk.clone()),
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    match output.response {
        InferenceTaskResponse::Transcription(transcription) => {
            gate.attach_headers(&state, Json(transcription).into_response())
        }
        InferenceTaskResponse::Text(raw) => {
            gate.attach_headers(&state, audio_text_response(raw, response_format.as_deref()))
        }
        InferenceTaskResponse::Error(e) => gate.attach_headers(
            &state,
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorResponse {
                    error: ApiError::new(e).with_type("server_error"),
                }),
            )
                .into_response(),
        ),
        _ => gate.attach_headers(
            &state,
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorResponse {
                    error: ApiError::new("Unexpected response type from ASR engine"),
                }),
            )
                .into_response(),
        ),
    }
}

#[axum::debug_handler]
pub async fn audio_translations_handler(
    State(state): State<Arc<AppState>>,
    headers: axum::http::HeaderMap,
    mut multipart: Multipart,
) -> Response {
    let mut file_bytes = Vec::new();
    let mut filename = "audio.wav".to_string();
    let mut model_id: Option<String> = None;
    let mut prompt: Option<String> = None;
    let mut temperature: Option<f32> = None;
    let mut response_format: Option<String> = None;

    while let Ok(Some(mut field)) = multipart.next_field().await {
        let name = field.name().unwrap_or("").to_string();
        match name.as_str() {
            "file" => {
                if let Some(fname) = field.file_name() {
                    filename = sanitize_filename(fname);
                }
                match read_limited_field_bytes(&mut field, MAX_AUDIO_UPLOAD_BYTES).await {
                    Ok(bytes) => file_bytes = bytes,
                    Err(err_resp) => return err_resp.into_response(),
                }
            }
            "model" => {
                if let Ok(text) = field.text().await {
                    model_id = Some(text.trim().to_string());
                }
            }
            "prompt" => {
                if let Ok(text) = field.text().await {
                    prompt = Some(text);
                }
            }
            "temperature" => {
                if let Ok(text) = field.text().await {
                    temperature = text.parse().ok();
                }
            }
            "response_format" => {
                if let Ok(text) = field.text().await {
                    response_format = Some(text);
                }
            }
            _ => {}
        }
    }

    if file_bytes.len() > MAX_AUDIO_UPLOAD_BYTES {
        return (
            StatusCode::PAYLOAD_TOO_LARGE,
            Json(ErrorResponse {
                error: ApiError::new(
                    "Maximum audio file upload size is 25 MB. The uploaded file exceeds this limit.",
                )
                .with_type("invalid_request_error")
                .with_param("file")
                .with_code("file_too_large"),
            }),
        )
            .into_response();
    }

    if file_bytes.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: ApiError::new("'file' is a required multipart/form-data field.")
                    .with_type("invalid_request_error")
                    .with_param("file")
                    .with_code("missing_required_file"),
            }),
        )
            .into_response();
    }

    let target_model = match model_id {
        Some(ref m) if !m.is_empty() => m.clone(),
        _ => match state
            .config()
            .models
            .iter()
            .find(|m| m.modality == crate::config::Modality::SpeechToText)
        {
            Some(m) => m.id.clone(),
            None => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(ErrorResponse {
                        error: ApiError::new(
                            "No speech-to-text model specified and none found in catalog",
                        )
                        .with_type("invalid_request_error"),
                    }),
                )
                    .into_response();
            }
        },
    };

    let gate = match crate::api::ModelExecutionGate::enter(&state, &headers, &target_model) {
        Ok(g) => g,
        Err(resp) => return resp,
    };

    let task = InferenceTaskRequest::AudioTranslation {
        audio_bytes: file_bytes,
        filename,
        prompt,
        temperature,
        response_format: response_format.clone(),
    };

    let engine = match gate.load_task_engine(&state, &task).await {
        Ok(engine) => engine,
        Err(resp) => return resp,
    };

    let output = match gate.execute_task(&state, engine, task).await {
        Ok(out) => out,
        Err(resp) => return resp,
    };

    match output.response {
        InferenceTaskResponse::Translation(trans) => {
            gate.attach_headers(&state, Json(trans).into_response())
        }
        InferenceTaskResponse::Text(raw) => {
            gate.attach_headers(&state, audio_text_response(raw, response_format.as_deref()))
        }
        InferenceTaskResponse::Error(e) => gate.attach_headers(
            &state,
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorResponse {
                    error: ApiError::new(e).with_type("server_error"),
                }),
            )
                .into_response(),
        ),
        _ => gate.attach_headers(
            &state,
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorResponse {
                    error: ApiError::new("Unexpected response type from ASR translation engine"),
                }),
            )
                .into_response(),
        ),
    }
}

#[axum::debug_handler]
pub async fn audio_speech_handler(
    State(state): State<Arc<AppState>>,
    headers: axum::http::HeaderMap,
    Json(request): Json<AudioSpeechRequest>,
) -> Response {
    if request.input.trim().is_empty() || request.input.len() > 4096 {
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: ApiError::new(
                    "'input' field must be a non-empty string under 4096 characters.",
                )
                .with_type("invalid_request_error")
                .with_param("input")
                .with_code("invalid_payload"),
            }),
        )
            .into_response();
    }

    let model_id = match &request.model {
        Some(m) if !m.is_empty() => m.clone(),
        _ => match state
            .config()
            .models
            .iter()
            .find(|m| m.modality == crate::config::Modality::TextToSpeech)
        {
            Some(m) => m.id.clone(),
            None => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(ErrorResponse {
                        error: ApiError::new(
                            "No text-to-speech model specified and none found in config",
                        )
                        .with_type("invalid_request_error"),
                    }),
                )
                    .into_response();
            }
        },
    };

    let gate = match crate::api::ModelExecutionGate::enter(&state, &headers, &model_id) {
        Ok(g) => g,
        Err(resp) => return resp,
    };

    let format_str = request
        .response_format
        .clone()
        .unwrap_or_else(|| "wav".to_string());
    let task = InferenceTaskRequest::AudioSpeech {
        input: request.input,
        voice: request.voice,
        response_format: Some(format_str.clone()),
        speed: request.speed,
    };

    let engine = match gate.load_task_engine(&state, &task).await {
        Ok(engine) => engine,
        Err(resp) => return resp,
    };

    let output = match gate.execute_task(&state, engine, task).await {
        Ok(out) => out,
        Err(resp) => return resp,
    };

    match output.response {
        InferenceTaskResponse::Audio(bytes) => {
            let content_type = match format_str.as_str() {
                "mp3" => "audio/mpeg",
                "opus" => "audio/opus",
                "flac" => "audio/flac",
                _ => "audio/wav",
            };
            gate.attach_headers(
                &state,
                Response::builder()
                    .header("Content-Type", content_type)
                    .body(axum::body::Body::from(bytes))
                    .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response()),
            )
        }
        InferenceTaskResponse::Error(e) => gate.attach_headers(
            &state,
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorResponse {
                    error: ApiError::new(e).with_type("server_error"),
                }),
            )
                .into_response(),
        ),
        _ => gate.attach_headers(
            &state,
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorResponse {
                    error: ApiError::new("Unexpected response type from TTS engine"),
                }),
            )
                .into_response(),
        ),
    }
}

#[axum::debug_handler]
pub async fn speech_to_speech_handler(
    State(state): State<Arc<AppState>>,
    headers: axum::http::HeaderMap,
    mut multipart: Multipart,
) -> Response {
    let mut file_bytes = Vec::new();
    let mut model_id: Option<String> = None;
    let mut target_language = "fra".to_string();
    let mut source_language = Some("auto".to_string());
    let mut response_format = Some("wav".to_string());

    while let Ok(Some(mut field)) = multipart.next_field().await {
        let name = field.name().unwrap_or("").to_string();
        match name.as_str() {
            "file" => match read_limited_field_bytes(&mut field, MAX_AUDIO_UPLOAD_BYTES).await {
                Ok(bytes) => file_bytes = bytes,
                Err(err_resp) => return err_resp.into_response(),
            },
            "model" => {
                if let Ok(text) = field.text().await {
                    model_id = Some(text.trim().to_string());
                }
            }
            "target_language" => {
                if let Ok(text) = field.text().await {
                    target_language = text.trim().to_string();
                }
            }
            "source_language" => {
                if let Ok(text) = field.text().await {
                    source_language = Some(text.trim().to_string());
                }
            }
            "response_format" => {
                if let Ok(text) = field.text().await {
                    response_format = Some(text.trim().to_string());
                }
            }
            _ => {}
        }
    }

    if file_bytes.len() > MAX_AUDIO_UPLOAD_BYTES {
        return (
            StatusCode::PAYLOAD_TOO_LARGE,
            Json(ErrorResponse {
                error: ApiError::new(
                    "Maximum audio file upload size is 25 MB. The uploaded file exceeds this limit.",
                )
                .with_type("invalid_request_error")
                .with_param("file")
                .with_code("file_too_large"),
            }),
        )
            .into_response();
    }

    if file_bytes.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: ApiError::new("'file' is a required multipart/form-data field.")
                    .with_type("invalid_request_error")
                    .with_param("file")
                    .with_code("missing_required_file"),
            }),
        )
            .into_response();
    }

    let target_model = match model_id {
        Some(ref m) if !m.is_empty() => m.clone(),
        _ => match state.config().models.iter().find(|m| {
            m.engine_plan() != [crate::config::EngineKind::SpeechCpp]
                && (m.modality == crate::config::Modality::SpeechToSpeech
                    || m.id.contains("seamless")
                    || m.id.contains("s2st"))
        }) {
            Some(m) => m.id.clone(),
            None => "seamless-m4t-v2-large".to_string(),
        },
    };

    let gate = match crate::api::ModelExecutionGate::enter(&state, &headers, &target_model) {
        Ok(gate) => gate,
        Err(resp) => return resp,
    };

    let task = InferenceTaskRequest::SpeechToSpeech {
        audio_bytes: file_bytes,
        target_language,
        source_language,
        response_format: response_format.clone(),
    };

    let engine = match gate.load_task_engine(&state, &task).await {
        Ok(engine) => engine,
        Err(resp) => return resp,
    };

    let exec_res = gate.execute_task(&state, engine, task).await;
    gate.attach_headers(
        &state,
        match exec_res {
            Ok(output) => match output.response {
                InferenceTaskResponse::Audio(bytes) => Response::builder()
                    .header("Content-Type", "audio/wav")
                    .body(axum::body::Body::from(bytes))
                    .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response()),
                InferenceTaskResponse::Error(e) => (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ErrorResponse {
                        error: ApiError::new(e).with_type("server_error"),
                    }),
                )
                    .into_response(),
                _ => (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ErrorResponse {
                        error: ApiError::new("Unexpected response type from S2ST engine"),
                    }),
                )
                    .into_response(),
            },
            Err(resp) => resp,
        },
    )
}

fn diarized_response_error(message: &str) -> Response {
    (
        StatusCode::BAD_GATEWAY,
        Json(ErrorResponse {
            error: ApiError::new(message)
                .with_type("server_error")
                .with_code("diarized_transcription_unavailable"),
        }),
    )
        .into_response()
}

fn diarized_transcription_response(
    diarization: crate::types::AudioDiarizationResponse,
) -> Response {
    let text = diarization.text.unwrap_or_default();
    if !text.trim().is_empty()
        && diarization.segments.iter().all(|segment| {
            segment
                .text
                .as_deref()
                .is_none_or(|text| text.trim().is_empty())
        })
    {
        return diarized_response_error(
            "The transcript could not be aligned to speaker segments. Choose an ASR model that returns speech timestamps.",
        );
    }
    let segments: Vec<_> = diarization
        .segments
        .into_iter()
        .map(|segment| {
            serde_json::json!({
                "id": segment.id.to_string(),
                "type": "transcript.text.segment",
                "speaker": segment.speaker,
                "start": segment.start,
                "end": segment.end,
                "text": segment.text.unwrap_or_default(),
            })
        })
        .collect();
    Json(serde_json::json!({
        "task": "transcribe", "duration": diarization.duration, "text": text, "segments": segments,
    }))
    .into_response()
}

fn attach_transcription_to_diarization(
    diar: &mut crate::types::AudioDiarizationResponse,
    asr_resp: &crate::types::AudioTranscriptionResponse,
) {
    if diar.text.is_none() && !asr_resp.text.is_empty() {
        diar.text = Some(asr_resp.text.clone());
    }

    struct WordItem {
        word: String,
        start: f64,
        end: f64,
    }

    let mut words: Vec<WordItem> = Vec::new();

    if let Some(serde_json::Value::Array(word_arr)) = &asr_resp.words {
        for w in word_arr {
            if let serde_json::Value::Object(obj) = w {
                let word_str = obj.get("word").and_then(|v| v.as_str()).unwrap_or("");
                let start = obj.get("start").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let end = obj.get("end").and_then(|v| v.as_f64()).unwrap_or(start);
                if !word_str.is_empty() {
                    words.push(WordItem {
                        word: word_str.to_string(),
                        start,
                        end,
                    });
                }
            }
        }
    }

    if words.is_empty() {
        if let Some(serde_json::Value::Array(segs)) = &asr_resp.segments {
            for seg in segs {
                if let serde_json::Value::Object(seg_obj) = seg {
                    if let Some(serde_json::Value::Array(word_arr)) = seg_obj.get("words") {
                        for w in word_arr {
                            if let serde_json::Value::Object(obj) = w {
                                let word_str =
                                    obj.get("word").and_then(|v| v.as_str()).unwrap_or("");
                                let start =
                                    obj.get("start").and_then(|v| v.as_f64()).unwrap_or(0.0);
                                let end = obj.get("end").and_then(|v| v.as_f64()).unwrap_or(start);
                                if !word_str.is_empty() {
                                    words.push(WordItem {
                                        word: word_str.to_string(),
                                        start,
                                        end,
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if !words.is_empty() && !diar.segments.is_empty() {
        let mut turn_words: Vec<Vec<String>> = vec![Vec::new(); diar.segments.len()];

        for w in &words {
            let mid = (w.start + w.end) / 2.0;
            let mut best_turn = None;
            let mut best_dist = f64::MAX;

            for (idx, seg) in diar.segments.iter().enumerate() {
                if mid >= seg.start && mid <= seg.end {
                    best_turn = Some(idx);
                    break;
                }
                let dist = if mid < seg.start {
                    seg.start - mid
                } else {
                    mid - seg.end
                };
                if dist < best_dist {
                    best_dist = dist;
                    best_turn = Some(idx);
                }
            }

            if let Some(turn_idx) = best_turn {
                turn_words[turn_idx].push(w.word.clone());
            }
        }

        for (idx, seg) in diar.segments.iter_mut().enumerate() {
            if !turn_words[idx].is_empty() {
                let joined = turn_words[idx].join("");
                let trimmed = joined.trim();
                let clean = trimmed.trim_matches(|c: char| {
                    c.is_ascii_punctuation()
                        || c == '।'
                        || c == '?'
                        || c == '!'
                        || c.is_whitespace()
                });
                if !clean.is_empty() {
                    seg.text = Some(trimmed.to_string());
                }
            }
        }
        return;
    }

    if let Some(serde_json::Value::Array(segs)) = &asr_resp.segments {
        let mut turn_texts: Vec<Vec<String>> = vec![Vec::new(); diar.segments.len()];

        for seg in segs {
            if let serde_json::Value::Object(seg_obj) = seg {
                let seg_text = seg_obj.get("text").and_then(|v| v.as_str()).unwrap_or("");
                let seg_start = seg_obj.get("start").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let seg_end = seg_obj
                    .get("end")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(seg_start);

                if seg_text.trim().is_empty() {
                    continue;
                }

                let mut best_turn = None;
                let mut max_overlap = 0.0;

                for (idx, d) in diar.segments.iter().enumerate() {
                    let overlap = (seg_end.min(d.end) - seg_start.max(d.start)).max(0.0);
                    if overlap > max_overlap {
                        max_overlap = overlap;
                        best_turn = Some(idx);
                    }
                }

                if let Some(idx) = best_turn {
                    turn_texts[idx].push(seg_text.trim().to_string());
                }
            }
        }

        for (idx, seg) in diar.segments.iter_mut().enumerate() {
            if !turn_texts[idx].is_empty() {
                let joined = turn_texts[idx].join(" ");
                let trimmed = joined.trim();
                let clean = trimmed.trim_matches(|c: char| {
                    c.is_ascii_punctuation()
                        || c == '।'
                        || c == '?'
                        || c == '!'
                        || c.is_whitespace()
                });
                if !clean.is_empty() {
                    seg.text = Some(trimmed.to_string());
                }
            }
        }
    }
}

#[axum::debug_handler]
pub async fn audio_diarization_handler(
    State(state): State<Arc<AppState>>,
    headers: axum::http::HeaderMap,
    mut multipart: Multipart,
) -> Response {
    let mut file_bytes = Vec::new();
    let mut filename = "audio.wav".to_string();
    let mut model_id: Option<String> = None;
    let mut asr_model: Option<String> = None;
    let mut language: Option<String> = None;
    let mut prompt: Option<String> = None;
    let mut speaker_threshold: Option<f32> = None;
    let mut max_speakers: Option<usize> = None;

    while let Ok(Some(mut field)) = multipart.next_field().await {
        let name = field.name().unwrap_or("").to_string();
        match name.as_str() {
            "file" => {
                if let Some(fname) = field.file_name() {
                    filename = sanitize_filename(fname);
                }
                match read_limited_field_bytes(&mut field, MAX_AUDIO_UPLOAD_BYTES).await {
                    Ok(bytes) => file_bytes = bytes,
                    Err(err_resp) => return err_resp.into_response(),
                }
            }
            "model" => {
                if let Ok(text) = field.text().await {
                    model_id = Some(text.trim().to_string());
                }
            }
            "asr_model" => {
                if let Ok(text) = field.text().await {
                    let t = text.trim();
                    if !t.is_empty() {
                        asr_model = Some(t.to_string());
                    }
                }
            }
            "language" => {
                if let Ok(text) = field.text().await {
                    let t = text.trim();
                    if !t.is_empty() {
                        language = Some(t.to_string());
                    }
                }
            }
            "prompt" => {
                if let Ok(text) = field.text().await {
                    let t = text.trim();
                    if !t.is_empty() {
                        prompt = Some(t.to_string());
                    }
                }
            }
            "speaker_threshold" | "threshold" => {
                if let Ok(text) = field.text().await {
                    speaker_threshold = text.trim().parse().ok();
                }
            }
            "max_speakers" => {
                if let Ok(text) = field.text().await {
                    max_speakers = text.trim().parse().ok();
                }
            }
            _ => {}
        }
    }

    if file_bytes.len() > MAX_AUDIO_UPLOAD_BYTES {
        return (
            StatusCode::PAYLOAD_TOO_LARGE,
            Json(ErrorResponse {
                error: ApiError::new(
                    "Maximum audio file upload size is 25 MB. The uploaded file exceeds this limit.",
                )
                .with_type("invalid_request_error")
                .with_param("file")
                .with_code("file_too_large"),
            }),
        )
            .into_response();
    }

    if file_bytes.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: ApiError::new("'file' is a required multipart/form-data field.")
                    .with_type("invalid_request_error")
                    .with_param("file")
                    .with_code("missing_required_file"),
            }),
        )
            .into_response();
    }

    let target_model = match model_id {
        Some(ref m) if !m.is_empty() => m.clone(),
        _ => match state
            .config()
            .models
            .iter()
            .find(|m| m.modality == crate::config::Modality::SpeechAnalysis)
        {
            Some(m) => m.id.clone(),
            None => "nemotron-3-diarization-100m-q8-0".to_string(),
        },
    };

    let gate = match crate::api::ModelExecutionGate::enter(&state, &headers, &target_model) {
        Ok(gate) => gate,
        Err(resp) => return resp,
    };

    let asr_audio_bytes = file_bytes.clone();
    let asr_filename = filename.clone();

    let task = InferenceTaskRequest::AudioDiarization {
        audio_bytes: file_bytes,
        filename,
        speaker_threshold,
        max_speakers,
    };

    let engine = match gate.load_task_engine(&state, &task).await {
        Ok(engine) => engine,
        Err(resp) => return resp,
    };

    let exec_res = gate.execute_task(&state, engine, task).await;
    gate.attach_headers(
        &state,
        match exec_res {
            Ok(mut output) => {
                let mut asr_headers = axum::http::HeaderMap::new();
                if let InferenceTaskResponse::Diarization(ref mut diarization) = output.response {
                    let target_asr_model = asr_model.unwrap_or_else(|| {
                        let cfg = state.config();
                        cfg.models
                            .iter()
                            .find(|m| {
                                m.modality == crate::config::Modality::SpeechToText
                                    && (m.id.contains("whisper")
                                        || m.name.to_lowercase().contains("whisper"))
                            })
                            .or_else(|| {
                                cfg.models
                                    .iter()
                                    .find(|m| m.modality == crate::config::Modality::SpeechToText)
                            })
                            .map(|m| m.id.clone())
                            .unwrap_or_else(|| "whisper-large-v3".to_string())
                    });

                    let auxiliary_gate = match crate::api::ModelExecutionGate::enter(
                        &state,
                        &headers,
                        &target_asr_model,
                    ) {
                        Ok(gate) => gate,
                        Err(resp) => return resp,
                    };

                    let asr_task = InferenceTaskRequest::AudioTranscription {
                        audio_bytes: asr_audio_bytes,
                        filename: asr_filename,
                        prompt,
                        language,
                        temperature: None,
                        response_format: Some("verbose_json".to_string()),
                    };

                    let asr_engine = match auxiliary_gate.load_task_engine(&state, &asr_task).await
                    {
                        Ok(engine) => engine,
                        Err(resp) => return resp,
                    };

                    let asr_output = match auxiliary_gate
                        .execute_task(&state, asr_engine, asr_task)
                        .await
                    {
                        Ok(output) => output,
                        Err(resp) => return resp,
                    };
                    {
                        if let InferenceTaskResponse::Transcription(asr_resp) = asr_output.response
                        {
                            attach_transcription_to_diarization(diarization, &asr_resp);
                            super::provenance::insert_asr_headers(
                                &mut asr_headers,
                                &auxiliary_gate.model_config,
                            );
                        }
                    }
                }

                match output.response {
                    InferenceTaskResponse::Diarization(diarization) => {
                        (asr_headers, Json(diarization)).into_response()
                    }
                    InferenceTaskResponse::Error(e) => (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(ErrorResponse {
                            error: ApiError::new(e).with_type("server_error"),
                        }),
                    )
                        .into_response(),
                    _ => (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(ErrorResponse {
                            error: ApiError::new(
                                "Unexpected response type from diarization engine",
                            ),
                        }),
                    )
                        .into_response(),
                }
            }
            Err(resp) => resp,
        },
    )
}
