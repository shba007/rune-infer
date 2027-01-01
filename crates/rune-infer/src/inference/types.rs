use crate::types::{
    AudioDiarizationResponse, AudioTranscriptionResponse, AudioTranslationResponse, ChatMessage,
    DecisionQuestion, DecisionResponse, DetectObjectsResponse, DetectionBboxPixels,
    DocumentOcrResponse, EmbeddingResponse, ImageCaptionResponse, ImageEmbeddingsResponse,
    ImageGenerationResponse, ImageGroundingResponse, ImageRestorationResponse,
    ImageStyleTransferResponse, ImageUpscaleResponse, ModerationResponse, NluIntentResponse,
    RecognizeObjectsResponse, RecognizeTarget, RegionCrop, Usage, VideoGenerationResponse,
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MattingVideoFormat {
    Mp4,
    Webm,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum InferenceTaskRequest {
    MeshGeneration {
        #[serde(default)]
        parameters: crate::types::MeshGenerationParameters,
    },
    ImageMeshGeneration {
        image_bytes: Vec<u8>,
    },
    PortraitMatting {
        model: Option<String>,
        image_bytes: Vec<u8>,
    },
    VideoMatting {
        video_bytes: Vec<u8>,
        format: MattingVideoFormat,
    },
    ImageSegmentation {
        #[serde(default)]
        prompt: Option<[f32; 6]>,
        model: Option<String>,
        image_bytes: Vec<u8>,
    },
    ImageClassification {
        model: Option<String>,
        image_bytes: Vec<u8>,
        #[serde(default)]
        top_k: Option<usize>,
    },
    ImageDepth {
        model: Option<String>,
        image_bytes: Vec<u8>,
        #[serde(default)]
        preview: bool,
    },
    ToolCall {
        prompt: String,
        schema: serde_json::Value,
        #[serde(default)]
        tool_choice: Option<serde_json::Value>,
        #[serde(default)]
        images: Vec<Vec<u8>>,
        #[serde(default)]
        audios: Vec<Vec<u8>>,
        #[serde(default)]
        messages: Vec<ChatMessage>,
        #[serde(default)]
        max_tokens: Option<usize>,
        #[serde(default)]
        temperature: Option<f64>,
        #[serde(default)]
        top_p: Option<f64>,
        #[serde(default)]
        top_k: Option<u32>,
        #[serde(default)]
        min_p: Option<f64>,
        #[serde(default)]
        presence_penalty: Option<f64>,
        #[serde(default)]
        frequency_penalty: Option<f64>,
        #[serde(default)]
        reasoning_effort: Option<String>,
        #[serde(default)]
        thinking: Option<serde_json::Value>,
        #[serde(default)]
        chat_template_kwargs: Option<serde_json::Value>,
    },
    VideoGeneration {
        prompt: String,
        #[serde(default)]
        image: Option<Vec<u8>>,
        #[serde(default)]
        end_image: Option<Vec<u8>>,
        negative_prompt: Option<String>,
        size: Option<String>,
        frames: Option<u32>,
        fps: Option<u32>,
        steps: Option<u32>,
        cfg_scale: Option<f32>,
        seed: Option<i64>,
        sample_method: Option<String>,
        output_format: Option<String>,
    },
    ImageGeneration {
        prompt: String,
        negative_prompt: Option<String>,
        size: Option<String>,
        response_format: Option<String>,
        steps: Option<u32>,
        cfg_scale: Option<f32>,
        seed: Option<i64>,
        sample_method: Option<String>,
    },
    ImageEdit {
        prompt: String,
        images: Vec<Vec<u8>>,
        mask: Option<Vec<u8>>,
        size: Option<String>,
        response_format: Option<String>,
        n: Option<u32>,
        steps: Option<u32>,
        cfg_scale: Option<f32>,
        seed: Option<i64>,
    },
    AudioTranscription {
        audio_bytes: Vec<u8>,
        filename: String,
        prompt: Option<String>,
        language: Option<String>,
        temperature: Option<f32>,
        response_format: Option<String>,
    },
    AudioTranslation {
        audio_bytes: Vec<u8>,
        filename: String,
        prompt: Option<String>,
        temperature: Option<f32>,
        response_format: Option<String>,
    },
    AudioSpeech {
        input: String,
        voice: Option<String>,
        response_format: Option<String>,
        speed: Option<f32>,
    },
    SpeechToSpeech {
        audio_bytes: Vec<u8>,
        target_language: String,
        source_language: Option<String>,
        response_format: Option<String>,
    },
    AudioDiarization {
        audio_bytes: Vec<u8>,
        filename: String,
        #[serde(default)]
        speaker_threshold: Option<f32>,
        #[serde(default)]
        max_speakers: Option<usize>,
    },
    /// Standalone VAD on mono, signed 16-bit PCM at 16 kHz.
    VoiceActivity {
        samples: Vec<i16>,
        sample_rate: u32,
        threshold: Option<f32>,
    },
    /// Score mono, signed 16-bit PCM audio at 16 kHz for wake-word / keyword spotting.
    WakeWord {
        samples: Vec<i16>,
        sample_rate: u32,
        threshold: Option<f32>,
        #[serde(default)]
        keywords: Option<Vec<String>>,
    },
    Embedding {
        model: Option<String>,
        input: Vec<String>,
        dimensions: Option<usize>,
    },
    Rerank {
        query: String,
        documents: Vec<String>,
        top_n: Option<usize>,
    },
    Moderation {
        model: Option<String>,
        input: Vec<String>,
    },
    NluIntent {
        model: Option<String>,
        text: String,
        candidate_intents: Option<Vec<String>>,
        candidate_entities: Option<Vec<String>>,
    },
    DocumentOcr {
        model: Option<String>,
        image_bytes: Vec<u8>,
        width: u32,
        height: u32,
        features: Vec<String>,
        response_format: Option<String>,
    },
    ImageCaption {
        model: Option<String>,
        image_bytes: Vec<u8>,
        detail: String,
        max_tokens: usize,
    },
    DetectObjects {
        model: Option<String>,
        image_bytes: Vec<u8>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        face_box: Option<DetectionBboxPixels>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        body_box: Option<DetectionBboxPixels>,
        prompt: Option<String>,
        categories: Option<Vec<String>>,
        confidence_threshold: Option<f32>,
        iou_threshold: Option<f32>,
        features: Vec<String>,
    },
    ImageEmbedding {
        model: Option<String>,
        image_bytes: Vec<u8>,
        regions: Option<Vec<RegionCrop>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        face_landmarks: Option<crate::types::FaceLandmarks>,
        encoding_format: Option<String>,
    },
    RecognizeObjects {
        model: Option<String>,
        image_bytes: Vec<u8>,
        top_k: usize,
        targets: Vec<RecognizeTarget>,
    },
    ImageUpscale {
        model: Option<String>,
        image_bytes: Vec<u8>,
        scale: u32,
        response_format: Option<String>,
    },
    ImageRestoration {
        model: Option<String>,
        image_bytes: Vec<u8>,
        fidelity_weight: f32,
        face_upsample: bool,
        response_format: Option<String>,
    },
    ImageStyleTransfer {
        model: Option<String>,
        content_bytes: Vec<u8>,
        style_bytes: Vec<u8>,
        strength: f32,
        response_format: Option<String>,
    },
    ImageGrounding {
        model: Option<String>,
        image_bytes: Vec<u8>,
        query: String,
        width: u32,
        height: u32,
    },
    Decision {
        model: Option<String>,
        text: String,
        images: Vec<Vec<u8>>,
        questions: Vec<DecisionQuestion>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum InferenceTaskResponse {
    Mesh(crate::types::MeshGenerationResponse),
    MeshGlb {
        glb: Vec<u8>,
    },
    PortraitMatting(crate::types::PortraitMattingResponse),
    VideoMatting(crate::types::VideoMattingResponse),
    Segmentation(crate::types::ImageSegmentationResponse),
    Classification(crate::types::ImageClassificationResponse),
    Depth(crate::types::ImageDepthResponse),
    ToolCall {
        content: Option<String>,
        tool_calls: serde_json::Value,
    },
    Text(String),
    TruncatedText {
        partial_text: String,
    },
    /// Structured generation stopped at the completion token limit.
    TruncatedStructuredText {
        partial_json: String,
    },
    Image(ImageGenerationResponse),
    Video(VideoGenerationResponse),
    Audio(Vec<u8>),
    Transcription(AudioTranscriptionResponse),
    Translation(AudioTranslationResponse),
    Diarization(AudioDiarizationResponse),
    VoiceActivity(crate::types::VoiceActivityResponse),
    WakeWord(crate::types::WakeWordResponse),
    Embedding(EmbeddingResponse),
    Rerank(crate::types::RerankResponse),
    Moderation(ModerationResponse),
    NluIntent(NluIntentResponse),
    Ocr(DocumentOcrResponse),
    Caption(ImageCaptionResponse),
    Detection(DetectObjectsResponse),
    ImageEmbedding(ImageEmbeddingsResponse),
    Recognition(RecognizeObjectsResponse),
    Upscale(ImageUpscaleResponse),
    Restoration(ImageRestorationResponse),
    StyleTransfer(ImageStyleTransferResponse),
    Grounding(ImageGroundingResponse),
    Decision(DecisionResponse),
    Error(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InferenceOutput {
    pub response: InferenceTaskResponse,
    pub usage: Usage,
}
