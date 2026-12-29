use crate::config::{EngineKind, ModelConfig};
use crate::inference::types::InferenceTaskRequest;
use crate::types::{ApiError, ChatCompletionRequest, ErrorResponse, MediaItem};
use axum::{
    Json,
    http::StatusCode,
    response::{IntoResponse, Response},
};

pub(super) struct Requirements {
    inputs: Vec<&'static str>,
    output: &'static str,
    operation: &'static str,
    llama_audio_error: Option<&'static str>,
    audiocpp_error: Option<&'static str>,
    woof_error: Option<&'static str>,
    sd_edit_error: Option<&'static str>,
    onnx_detection_error: Option<&'static str>,
    onnx_pose_error: Option<&'static str>,
    onnx_segmentation_error: Option<&'static str>,
    onnx_oriented_error: Option<&'static str>,
    detection_boxes: Option<Result<bool, &'static str>>,
    face_alignment: Option<Result<(), &'static str>>,
    mesh_error: Option<String>,
    audio_detection_error: Option<(&'static str, &'static str)>,
    image_references: Option<(usize, bool)>,
}

impl Requirements {
    #[allow(clippy::result_large_err)]
    pub(super) fn check(
        &self,
        state: &super::AppState,
        model: &ModelConfig,
        engine: Option<&std::sync::Arc<dyn crate::inference::traits::InferenceEngine>>,
    ) -> Result<(), Response> {
        let registry = state
            .inference
            .registry
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let resident = registry.engines.get(&model.id);
        let selected = engine.or(resident);
        let kind = if let Some(selected) = selected {
            registry.engine_leases.iter().find_map(|(kind, lease)| {
                lease
                    .upgrade()
                    .filter(|actual| std::sync::Arc::ptr_eq(actual, selected))
                    .map(|_| *kind)
            })
        } else {
            model.engine_plan().first().copied()
        };
        drop(registry);
        self.validate(model, kind)
    }
    pub(super) fn chat(request: &ChatCompletionRequest) -> Self {
        let mut result = Self::new(&[], "text", "chat");
        result.messages(&request.messages);
        result
    }

    pub(super) fn embedding() -> Self {
        Self::new(&["text"], "embedding", "embedding")
    }

    pub(super) fn reranking() -> Self {
        Self::new(&["text"], "ranking", "reranking")
    }

    pub(super) fn caption() -> Self {
        Self::new(&["image"], "text", "caption")
    }

    fn messages(&mut self, messages: &[crate::types::ChatMessage]) {
        for message in messages {
            let (text, media) = message.split_text_and_media();
            if !text.trim().is_empty() || message.tool_calls.is_some() {
                self.add("text");
            }
            for media in media {
                self.add(match media {
                    MediaItem::Image(_) => "image",
                    MediaItem::Audio { .. } => "audio",
                    MediaItem::Video(_) => "video",
                });
            }
        }
        if self.inputs.is_empty() {
            self.add("text");
        }
    }

    pub(super) fn new(
        inputs: &[&'static str],
        output: &'static str,
        operation: &'static str,
    ) -> Self {
        Self {
            inputs: inputs.to_vec(),
            output,
            operation,
            llama_audio_error: None,
            audiocpp_error: None,
            woof_error: None,
            sd_edit_error: None,
            onnx_detection_error: None,
            onnx_pose_error: None,
            onnx_segmentation_error: None,
            onnx_oriented_error: None,
            detection_boxes: None,
            face_alignment: None,
            mesh_error: None,
            audio_detection_error: None,
            image_references: None,
        }
    }

    fn add(&mut self, input: &'static str) {
        if !self.inputs.contains(&input) {
            self.inputs.push(input);
        }
    }

    pub(super) fn task(task: &InferenceTaskRequest) -> Self {
        use InferenceTaskRequest::*;
        let mut requirements = match task {
            MeshGeneration { .. } => Self::new(&["parameters"], "mesh", "mesh-generation"),
            ImageMeshGeneration { .. } => Self::new(&["image"], "mesh", "image-mesh-generation"),
            ImageDepth { .. } => Self::new(&["image"], "depth", "depth"),
            ImageSegmentation { .. } => Self::new(&["image"], "segmentation", "segmentation"),
            ImageClassification { .. } => Self::new(&["image"], "classification", "classification"),
            PortraitMatting { .. } => Self::new(&["image"], "matting", "matting"),
            VideoMatting { .. } => Self::new(&["video"], "video", "video-matting"),
            ToolCall {
                prompt,
                images,
                audios,
                messages,
                ..
            } => {
                let mut result = Self::new(&[], "text", "chat");
                if !prompt.trim().is_empty() {
                    result.add("text");
                }
                if !images.is_empty() {
                    result.add("image");
                }
                if !audios.is_empty() {
                    result.add("audio");
                }
                result.messages(messages);
                result
            }
            ImageGeneration { .. } => Self::new(&["text"], "image", "generation"),
            VideoGeneration {
                image, end_image, ..
            } => Self::new(
                if image.is_some() || end_image.is_some() {
                    &["text", "image"]
                } else {
                    &["text"]
                },
                "video",
                "generation",
            ),
            ImageEdit { .. } => Self::new(&["text", "image"], "image", "edit"),
            AudioTranscription { .. } => Self::new(&["audio"], "text", "transcription"),
            AudioTranslation { .. } => Self::new(&["audio"], "text", "translation"),
            AudioSpeech { .. } => Self::new(&["text"], "audio", "speech"),
            SpeechToSpeech { .. } => Self::new(&["audio"], "audio", "speech-to-speech"),
            AudioDiarization { .. } => Self::new(&["audio"], "diarization", "diarization"),
            VoiceActivity { .. } => Self::new(&["audio"], "vad", "voice-activity"),
            WakeWord { .. } => Self::new(&["audio"], "wakeword", "wake-word"),
            Embedding { .. } => Self::embedding(),
            Rerank { .. } => Self::reranking(),
            Moderation { .. } => Self::new(&["text"], "moderation", "moderation"),
            NluIntent { .. } => Self::new(&["text"], "intent", "nlu"),
            DocumentOcr { .. } => Self::new(&["image"], "text", "ocr"),
            ImageCaption { .. } => Self::caption(),
            DetectObjects {
                prompt, categories, ..
            } => {
                let text = prompt.as_ref().is_some_and(|p| !p.trim().is_empty())
                    || categories.as_ref().is_some_and(|c| !c.is_empty());
                Self::new(
                    if text { &["text", "image"] } else { &["image"] },
                    "detection",
                    "detection",
                )
            }
            ImageEmbedding { .. } => Self::new(&["image"], "embedding", "image-embedding"),
            RecognizeObjects { .. } => Self::new(&["text", "image"], "detection", "recognition"),
            ImageUpscale { .. } => Self::new(&["image"], "image", "upscale"),
            ImageRestoration { .. } => Self::new(&["image"], "image", "processing"),
            ImageStyleTransfer { .. } => Self::new(&["image"], "image", "processing"),
            ImageGrounding { .. } => Self::new(&["text", "image"], "detection", "grounding"),
            Decision { images, text, .. } => Self::new(
                if !images.is_empty() && text.trim().is_empty() {
                    &["image"]
                } else if images.is_empty() {
                    &["text"]
                } else {
                    &["text", "image"]
                },
                "decision",
                "decision",
            ),
        };
        requirements.llama_audio_error =
            crate::inference::engines::llama_server::audio::validate_task(task).err();
        requirements.audiocpp_error = crate::inference::engines::audio::validate_task(task).err();
        requirements.woof_error = crate::inference::engines::woof::validate_task(task).err();
        requirements.sd_edit_error =
            crate::inference::engines::sd_server::edit::validate_task(task).err();
        requirements.onnx_detection_error =
            crate::inference::engines::onnx::validate_task(task, false).err();
        requirements.onnx_pose_error =
            crate::inference::engines::onnx::validate_task(task, true).err();
        requirements.onnx_segmentation_error =
            crate::inference::engines::onnx::validate_segmentation_task(task).err();
        requirements.onnx_oriented_error =
            crate::inference::engines::onnx::validate_oriented_task(task).err();
        requirements.detection_boxes =
            crate::inference::engines::onnx::validate_detection_boxes(task);
        if let MeshGeneration { parameters } = task {
            requirements.mesh_error = crate::inference::engines::gnm::validate(parameters)
                .err()
                .map(|error| error.to_string());
        }
        use crate::inference::engines::{onnx::vad, sherpa_onnx};
        requirements.audio_detection_error = match task {
            VoiceActivity {
                samples,
                sample_rate,
                threshold,
            } => vad::validate(samples, *sample_rate, *threshold)
                .err()
                .map(|error| ("invalid_voice_activity_input", error)),
            WakeWord {
                samples,
                sample_rate,
                threshold,
                keywords: _,
            } => sherpa_onnx::validate(samples, *sample_rate, *threshold)
                .err()
                .map(|error| ("invalid_wake_word_input", error)),
            _ => None,
        };
        if let ImageEmbedding {
            face_landmarks: Some(points),
            regions,
            ..
        } = task
        {
            requirements.face_alignment =
                Some(if regions.as_ref().is_some_and(|r| !r.is_empty()) {
                    Err("face_landmarks and regions cannot be combined")
                } else if points
                    .iter()
                    .flatten()
                    .any(|coordinate| !(0.0..=1.0).contains(coordinate))
                {
                    Err("face_landmarks must use normalized image coordinates between 0 and 1")
                } else {
                    Ok(())
                });
        }
        if let ImageEdit { images, mask, .. } = task {
            requirements.image_references = Some((images.len(), mask.is_some()));
        }
        requirements
    }

    #[allow(clippy::result_large_err)]
    pub(super) fn validate(
        &self,
        model: &ModelConfig,
        engine: Option<EngineKind>,
    ) -> Result<(), Response> {
        self.validate_with_projector(model, engine, true)
    }

    pub(super) fn supports_configured_model(&self, model: &ModelConfig) -> bool {
        model.is_local()
            && model.engine_plan().first().is_some_and(|engine| {
                self.validate_with_projector(model, Some(*engine), false)
                    .is_ok()
            })
    }

    #[allow(clippy::result_large_err)]
    fn validate_with_projector(
        &self,
        model: &ModelConfig,
        engine: Option<EngineKind>,
        verify_projector_on_disk: bool,
    ) -> Result<(), Response> {
        let refuse = |status, code, message| {
            Err((
                status,
                Json(ErrorResponse {
                    error: ApiError::new(message)
                        .with_type("invalid_request_error")
                        .with_code(code),
                }),
            )
                .into_response())
        };
        if let Some(error) = &self.mesh_error {
            return refuse(
                StatusCode::BAD_REQUEST,
                "invalid_mesh_parameters",
                error.clone(),
            );
        }
        if self.operation == "mesh-generation"
            && (!model.is_local() || !model.engine_plan().contains(&EngineKind::Gnm))
        {
            return refuse(
                StatusCode::BAD_REQUEST,
                "model_operation_unsupported",
                "Mesh generation requires a local GNM model".into(),
            );
        }
        if self.operation == "image-mesh-generation"
            && (!model.is_local() || !model.engine_plan().contains(&EngineKind::TrellisCpp))
        {
            return refuse(
                StatusCode::BAD_REQUEST,
                "model_operation_unsupported",
                "Image-to-mesh requires a local TRELLIS.2 model".into(),
            );
        }
        if let Some(result) = self.face_alignment {
            let error = result.err().or_else(|| {
                (engine != Some(EngineKind::Onnx)
                    || !crate::inference::engines::onnx::supports_arcface_alignment(model))
                .then_some("This model does not support face_landmarks")
            });
            if let Some(message) = error {
                return refuse(
                    StatusCode::BAD_REQUEST,
                    "invalid_face_landmarks",
                    message.into(),
                );
            }
        }
        if let Some(result) = self.detection_boxes {
            let required = crate::inference::engines::onnx::requires_face_and_body(model);
            let error = match result {
                Err(message) => Some(message),
                Ok(false) if required => Some("This model requires face_box and body_box"),
                Ok(true) if !required => Some("This model does not accept face_box or body_box"),
                _ => None,
            };
            if let Some(message) = error {
                return refuse(
                    StatusCode::BAD_REQUEST,
                    "invalid_detection_boxes",
                    message.into(),
                );
            }
        }
        if self.operation == "voice-activity"
            && (!model.is_local() || engine != Some(EngineKind::Onnx))
        {
            return refuse(
                StatusCode::BAD_REQUEST,
                "model_operation_unsupported",
                "Voice activity detection requires a local ONNX model".into(),
            );
        }
        if self.operation == "wake-word"
            && (!model.is_local() || !matches!(engine, Some(EngineKind::SherpaOnnx)))
        {
            return refuse(
                StatusCode::BAD_REQUEST,
                "model_operation_unsupported",
                "Wake word detection requires a local sherpa-onnx model".into(),
            );
        }
        if let Some((code, error)) = self.audio_detection_error {
            return refuse(StatusCode::BAD_REQUEST, code, error.into());
        }
        if self.operation == "reranking" && !model.is_local() {
            return refuse(
                StatusCode::BAD_REQUEST,
                "model_operation_unsupported",
                "Reranking requires a local llama-server reranker".into(),
            );
        }
        if let Some((count, masked)) = self.image_references {
            let maximum = model.image_reference_limit(engine, masked);
            if count > maximum {
                return refuse(
                    StatusCode::BAD_REQUEST,
                    "model_image_references_unverified",
                    format!(
                        "Model '{}' supports at most {maximum} verified {}reference images with the selected engine.",
                        model.id,
                        if masked { "masked " } else { "" }
                    ),
                );
            }
        }
        let audio_operation = match self.operation {
            "transcription" => Some(crate::audio_operations::AudioOperation::Transcription),
            "translation" => Some(crate::audio_operations::AudioOperation::SpeechTranslation),
            "speech" => Some(crate::audio_operations::AudioOperation::SpeechGeneration),
            _ => None,
        };
        if let Some(operation) = audio_operation {
            use crate::audio_operations::SupportStatus;
            let support = model.resolved_audio_operation(operation, engine);
            if support.status != SupportStatus::Supported {
                let (status, code) = if support.status == SupportStatus::Unsupported {
                    (StatusCode::BAD_REQUEST, "model_operation_unsupported")
                } else {
                    (
                        StatusCode::SERVICE_UNAVAILABLE,
                        "model_operation_unverified",
                    )
                };
                return refuse(
                    status,
                    code,
                    format!(
                        "Model '{}' cannot execute {}: {}",
                        model.id,
                        operation.as_str(),
                        support
                            .reason
                            .unwrap_or_else(|| "Operation support is not established".into())
                    ),
                );
            }
        }
        if model.tasks.is_empty() {
            return refuse(
                StatusCode::SERVICE_UNAVAILABLE,
                "model_tasks_unverified",
                format!("Model '{}' has no verified input/output tasks", model.id),
            );
        }
        let supported = model.tasks.iter().any(|task| {
            task.split_once("-to-").is_some_and(|(inputs, outputs)| {
                outputs == self.output
                    && self
                        .inputs
                        .iter()
                        .all(|input| inputs.split('-').any(|value| value == *input))
            })
        });
        if !supported {
            return refuse(
                StatusCode::BAD_REQUEST,
                "model_task_unsupported",
                format!(
                    "Model '{}' does not support {}-to-{}",
                    model.id,
                    self.inputs.join("-"),
                    self.output
                ),
            );
        }
        if let Some(engine) = engine {
            use EngineKind::*;
            let implemented = match engine {
                Gnm => self.operation == "mesh-generation",
                TrellisCpp => self.operation == "image-mesh-generation",
                LlamaServer if matches!(self.operation, "reranking" | "detection") => true,
                Keyhole => matches!(self.operation, "chat" | "caption"),
                LlamaServer | LlamaServerPrism => matches!(
                    self.operation,
                    "chat"
                        | "caption"
                        | "embedding"
                        | "grounding"
                        | "decision"
                        | "transcription"
                        | "speech"
                ),
                SdServer if model.modality == crate::config::Modality::ImageUpscale => {
                    self.operation == "upscale"
                }
                SdServer => matches!(self.operation, "generation" | "edit"),
                AudioCpp => matches!(self.operation, "transcription" | "speech" | "diarization"),
                NemoSpeech | WhisperCpp => {
                    matches!(self.operation, "transcription" | "translation")
                }
                Crispasr => matches!(
                    self.operation,
                    "transcription" | "translation" | "speech" | "speech-to-speech"
                ),
                Basalt => {
                    self.operation == "chat"
                        && self.inputs.iter().all(|input| {
                            matches!(*input, "text" | "image")
                                || (*input == "video"
                                    && matches!(
                                        model.reasoning_profile(Some(Basalt)),
                                        Some(crate::reasoning::Profile::BasaltMuse)
                                    ))
                        })
                }
                Needle => {
                    self.operation == "chat" && self.inputs.iter().all(|input| *input == "text")
                }
                Woof => self.operation == "speech",
                Encoder => false,
                SpeechCpp => {
                    return refuse(
                        StatusCode::SERVICE_UNAVAILABLE,
                        "engine_task_unsupported",
                        crate::inference::engines::speech::LIVE_ONLY.into(),
                    );
                }
                Onnx => {
                    matches!(
                        self.operation,
                        "nlu" | "moderation" | "voice-activity" | "video-matting"
                    ) || matches!(
                        self.operation,
                        "detection"
                            | "segmentation"
                            | "matting"
                            | "classification"
                            | "image-embedding"
                    ) && self.inputs == ["image"]
                }
                Litert => self.operation == "depth",
                SherpaOnnx => self.operation == "wake-word",
            };
            if !implemented {
                return refuse(
                    StatusCode::BAD_REQUEST,
                    "engine_task_unsupported",
                    format!("Engine '{engine}' does not implement {}", self.operation),
                );
            }
            if engine == Onnx
                && let Some(message) = if crate::inference::engines::onnx::declares_oriented(model)
                {
                    self.onnx_oriented_error
                } else if crate::inference::engines::onnx::declares_segmentation(model) {
                    self.onnx_segmentation_error
                } else if crate::inference::engines::onnx::declares_pose(model) {
                    self.onnx_pose_error
                } else {
                    self.onnx_detection_error
                }
            {
                return refuse(
                    StatusCode::BAD_REQUEST,
                    "onnx_detection_option_unsupported",
                    message.into(),
                );
            }
            if engine == AudioCpp
                && let Some(message) = self.audiocpp_error
            {
                return refuse(
                    StatusCode::BAD_REQUEST,
                    "engine_audio_option_unsupported",
                    message.into(),
                );
            }
            if engine == Woof
                && let Some(message) = self.woof_error
            {
                return refuse(
                    StatusCode::BAD_REQUEST,
                    "engine_audio_option_unsupported",
                    message.into(),
                );
            }
            if matches!(engine, LlamaServer | LlamaServerPrism) {
                if let Some(message) = self.llama_audio_error {
                    return refuse(
                        StatusCode::BAD_REQUEST,
                        "engine_audio_option_unsupported",
                        message.into(),
                    );
                }
            }
            let needs_projector = matches!(engine, Keyhole | LlamaServer | LlamaServerPrism)
                && (self.output == "audio"
                    || self
                        .inputs
                        .iter()
                        .any(|input| matches!(*input, "image" | "audio" | "video")));
            if needs_projector
                && !model.mmproj_path.as_deref().is_some_and(|path| {
                    !path.is_empty()
                        && (!verify_projector_on_disk || std::path::Path::new(path).is_file())
                })
            {
                return refuse(
                    StatusCode::BAD_REQUEST,
                    "model_projector_missing",
                    format!("Model '{}' requires a usable projector", model.id),
                );
            }
            if needs_projector && verify_projector_on_disk {
                let projector = model
                    .mmproj_path
                    .as_deref()
                    .and_then(|path| crate::detect::read_gguf(std::path::Path::new(path)).ok());
                let supports = projector.is_some_and(|info| {
                    (self.output != "audio" || info.has_gen_audio_encoder == Some(true))
                        && (!self
                            .inputs
                            .iter()
                            .any(|input| matches!(*input, "image" | "video"))
                            || info.has_vision_encoder == Some(true))
                        && (!self.inputs.contains(&"audio") || info.has_audio_encoder == Some(true))
                });
                if !supports {
                    return refuse(
                        StatusCode::BAD_REQUEST,
                        "model_projector_unsupported",
                        format!(
                            "Model '{}' projector does not establish support for the requested inputs/output",
                            model.id
                        ),
                    );
                }
            }
            if engine == SdServer {
                if let Some(message) = self.sd_edit_error {
                    return refuse(
                        StatusCode::BAD_REQUEST,
                        "invalid_image_edit",
                        message.into(),
                    );
                }
                for (field, path) in [
                    ("extra.vae_path", &model.vae_path),
                    ("extra.text_encoder_path", &model.text_encoder_path),
                    ("extra.llm_vision_path", &model.llm_vision_path),
                    (
                        "extra.embeddings_connectors_path",
                        &model.embeddings_connectors_path,
                    ),
                    ("extra.audio_vae_path", &model.audio_vae_path),
                ] {
                    if let Some(path) = path
                        && !crate::inference::engines::sd_server::companion_path_available(
                            std::path::Path::new(path),
                        )
                    {
                        return Err((StatusCode::BAD_REQUEST, Json(ErrorResponse {
                            error: ApiError::new(format!("Model '{}' companion '{field}' is missing or is not a supported model file/directory: {path}", model.id))
                                .with_type("invalid_request_error")
                                .with_param(field)
                                .with_code("model_companion_missing"),
                        })).into_response());
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod companion_tests {
    use super::*;

    #[test]
    fn lfm_speech_requires_explicit_generator_metadata_and_valid_options() {
        let root = std::env::temp_dir().join(format!(
            "rune-speech-projector-{}",
            crate::setup::generate_api_key()
        ));
        std::fs::create_dir(&root).unwrap();
        let path = root.join("projector.gguf");
        let entry: crate::schema::ModelEntry = serde_json::from_value(serde_json::json!({
            "id":"speech-fixture","name":"Speech fixture","tasks":["text-to-audio"],
            "engine":["llama-server"],"local":{"path":"Cargo.toml"},
            "audio_operations":{"speech_generation":{"status":"supported","verified_with":[{"engine":"llama-server","version":"fixture"}]}},
            "extra":{"mmproj_path":path.to_str().unwrap()}
        }))
        .unwrap();
        let model = ModelConfig::try_from(entry).unwrap();
        let task: InferenceTaskRequest =
            serde_json::from_value(serde_json::json!({"type":"audio_speech","input":"Hello"}))
                .unwrap();
        let check = Requirements::task(&task);
        assert!(
            check
                .validate(&model, Some(EngineKind::LlamaServer))
                .is_err()
        );
        for generator in [false, true] {
            let mut bytes = b"GGUF".to_vec();
            bytes.extend(3u32.to_le_bytes());
            bytes.extend(0u64.to_le_bytes());
            bytes.extend(2u64.to_le_bytes());
            for value in ["general.architecture", "clip"] {
                bytes.extend((value.len() as u64).to_le_bytes());
                bytes.extend(value.as_bytes());
                if value == "general.architecture" {
                    bytes.extend(8u32.to_le_bytes());
                }
            }
            let key = "clip.has_gen_audio_encoder";
            bytes.extend((key.len() as u64).to_le_bytes());
            bytes.extend(key.as_bytes());
            bytes.extend(7u32.to_le_bytes());
            bytes.push(u8::from(generator));
            std::fs::write(&path, bytes).unwrap();
            assert_eq!(
                check
                    .validate(&model, Some(EngineKind::LlamaServer))
                    .is_ok(),
                generator
            );
        }
        let bad: InferenceTaskRequest = serde_json::from_value(
            serde_json::json!({"type":"audio_speech","input":"Hello","voice":"alloy"}),
        )
        .unwrap();
        assert!(
            Requirements::task(&bad)
                .validate(&model, Some(EngineKind::LlamaServer))
                .is_err()
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_video_from_a_picture_needs_a_model_that_takes_pictures() {
        let model = |tasks: &[&str]| {
            let entry: crate::schema::ModelEntry = serde_json::from_value(serde_json::json!({
                "id":"video","name":"Video","tasks":tasks,"capabilities":["Video Generation"],
                "engine":["sd-server"],"local":{"path":"unused.gguf"}
            }))
            .unwrap();
            ModelConfig::try_from(entry).unwrap()
        };
        let task = |image: Option<Vec<u8>>| {
            serde_json::from_value::<InferenceTaskRequest>(
                serde_json::json!({"type":"video_generation","prompt":"Wave","image":image}),
            )
            .unwrap()
        };
        let allowed = |tasks: &[&str], image: Option<Vec<u8>>| {
            Requirements::task(&task(image))
                .validate(&model(tasks), Some(EngineKind::SdServer))
                .is_ok()
        };
        assert!(allowed(&["text-to-video"], None));
        assert!(!allowed(&["text-to-video"], Some(vec![1])));
        assert!(allowed(&["text-to-video", "text-image-to-video"], None));
        assert!(allowed(
            &["text-to-video", "text-image-to-video"],
            Some(vec![1])
        ));
    }

    #[test]
    fn upscale_is_distinct_from_editing() {
        let entry:crate::schema::ModelEntry=serde_json::from_value(serde_json::json!({
            "id":"upscale","name":"Upscale","tasks":["image-to-image"],"capabilities":["Image Upscale"],
            "engine":["sd-server"],"local":{"path":"unused.safetensors"}
        })).unwrap();
        let model = ModelConfig::try_from(entry).unwrap();
        for operation in ["upscale", "edit", "generation"] {
            assert_eq!(
                Requirements::new(&["image"], "image", operation)
                    .validate(&model, Some(EngineKind::SdServer))
                    .is_ok(),
                operation == "upscale"
            );
        }
    }

    #[tokio::test]
    async fn sd_companion_directory_and_actionable_error() {
        let root = std::env::temp_dir().join(format!(
            "rune-task-companion-{}",
            crate::setup::generate_api_key()
        ));
        std::fs::create_dir_all(&root).unwrap();
        let entry: crate::schema::ModelEntry = serde_json::from_value(serde_json::json!({
            "id":"image-fixture", "name":"Image fixture", "tasks":["text-to-image"],
            "engine":["sd-server"], "local":{"path":"unused.gguf"},
            "extra":{"text_encoder_path": root.to_str().unwrap()}
        }))
        .unwrap();
        let model = ModelConfig::try_from(entry).unwrap();
        let requirements = Requirements::new(&["text"], "image", "generation");
        let response = requirements
            .validate(&model, Some(EngineKind::SdServer))
            .unwrap_err();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = axum::body::to_bytes(response.into_body(), 16384)
            .await
            .unwrap();
        let error: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(error["error"]["code"], "model_companion_missing");
        assert_eq!(error["error"]["param"], "extra.text_encoder_path");
        std::fs::write(root.join("model.safetensors.index.json"), b"{}").unwrap();
        assert!(
            requirements
                .validate(&model, Some(EngineKind::SdServer))
                .is_ok()
        );
        std::fs::remove_dir_all(root).unwrap();
    }
}
