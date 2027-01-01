use std::collections::HashMap;

use axum::response::IntoResponse;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: String,
    #[serde(default)]
    pub stream: bool,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub top_p: Option<f64>,
    #[serde(default, alias = "max_completion_tokens")]
    pub max_tokens: Option<usize>,
    #[serde(
        default,
        deserialize_with = "deserialize_chat_top_k",
        skip_serializing_if = "Option::is_none"
    )]
    pub top_k: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f64>,
    #[serde(default, alias = "functions")]
    pub tools: Option<serde_json::Value>,
    #[serde(default)]
    pub tool_choice: Option<serde_json::Value>,
    #[serde(default)]
    pub response_format: Option<ResponseFormat>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    /// OpenAI penalties. Applied by Basalt models only.
    #[serde(default)]
    pub presence_penalty: Option<f64>,
    #[serde(default)]
    pub frequency_penalty: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat_template_kwargs: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<StreamOptions>,
}

fn deserialize_chat_top_k<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<u32>, D::Error> {
    let value = Option::<serde_json::Value>::deserialize(deserializer)?;
    let normalized = match value {
        None => return Ok(None),
        Some(serde_json::Value::Number(number)) if number.as_i64() == Some(-1) => Some(0),
        Some(serde_json::Value::Number(number)) => {
            number.as_u64().and_then(|value| u32::try_from(value).ok())
        }
        _ => None,
    };
    normalized.map(Some).ok_or_else(|| {
        serde::de::Error::custom("top_k must be -1 (disabled) or an integer from 0 to 4294967295")
    })
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NormalizedThinking {
    Disabled,
    Enabled {
        effort: Option<String>,
        budget_tokens: Option<u32>,
    },
    Unspecified,
}

impl ChatCompletionRequest {
    pub fn normalized_thinking(&self) -> NormalizedThinking {
        if let Some(ref val) = self.thinking {
            if let Some(b) = val.as_bool() {
                if !b {
                    return NormalizedThinking::Disabled;
                } else {
                    return NormalizedThinking::Enabled {
                        effort: self.reasoning_effort.clone(),
                        budget_tokens: None,
                    };
                }
            } else if let Some(obj) = val.as_object() {
                let typ = obj.get("type").and_then(|v| v.as_str());
                if typ == Some("disabled") {
                    return NormalizedThinking::Disabled;
                } else if typ == Some("enabled") {
                    let budget = obj
                        .get("budget_tokens")
                        .and_then(|v| v.as_u64())
                        .map(|b| b as u32);
                    return NormalizedThinking::Enabled {
                        effort: self.reasoning_effort.clone(),
                        budget_tokens: budget,
                    };
                }
            }
        }

        if let Some(ref val) = self.chat_template_kwargs {
            if let Some(obj) = val.as_object() {
                if obj.get("thinking") == Some(&serde_json::Value::Bool(false)) {
                    return NormalizedThinking::Disabled;
                } else if obj.get("thinking") == Some(&serde_json::Value::Bool(true)) {
                    return NormalizedThinking::Enabled {
                        effort: self.reasoning_effort.clone(),
                        budget_tokens: None,
                    };
                }
            }
        }

        if let Some(ref effort) = self.reasoning_effort {
            let eff_lower = effort.to_lowercase();
            if eff_lower == "none" || eff_lower == "disabled" || eff_lower == "off" {
                return NormalizedThinking::Disabled;
            } else {
                return NormalizedThinking::Enabled {
                    effort: Some(eff_lower),
                    budget_tokens: None,
                };
            }
        }

        NormalizedThinking::Unspecified
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResponseFormat {
    pub r#type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub json_schema: Option<JsonSchemaDefinition>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JsonSchemaDefinition {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub schema: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MediaItem {
    Image(String),
    Video(String),
    Audio { data: String, format: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<MessageContent>,
    #[serde(default)]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    /// Thinking the client sends back with an earlier assistant turn. Read only
    /// by the Basalt Qwen4 prompt.
    #[serde(default, alias = "reasoning", skip_serializing)]
    pub reasoning_content: Option<String>,
}

impl ChatMessage {
    pub fn text_content(&self) -> String {
        match &self.content {
            None => String::new(),
            Some(MessageContent::Text(text)) => text.clone(),
            Some(MessageContent::Parts(parts)) => parts
                .iter()
                .filter_map(|p| p.text.clone())
                .collect::<Vec<_>>()
                .join("\n"),
        }
    }

    pub fn split_text_and_media(&self) -> (String, Vec<MediaItem>) {
        match &self.content {
            None => (String::new(), Vec::new()),
            Some(MessageContent::Text(text)) => (text.clone(), Vec::new()),
            Some(MessageContent::Parts(parts)) => {
                let mut text = String::new();
                let mut media_items = Vec::new();
                for p in parts {
                    if let Some(t) = &p.text {
                        if !t.is_empty() {
                            text.push_str(t);
                            text.push('\n');
                        }
                    }
                    if let Some(img) = &p.image_url {
                        media_items.push(MediaItem::Image(img.url.clone()));
                    }
                    if let Some(vid) = &p.video_url {
                        media_items.push(MediaItem::Video(vid.url.clone()));
                    }
                    if let Some(audio) = &p.input_audio {
                        media_items.push(MediaItem::Audio {
                            data: audio.data.clone(),
                            format: audio.format.clone(),
                        });
                    }
                }
                (text.trim().to_string(), media_items)
            }
        }
    }

    pub fn split_text_and_images(&self) -> (String, Vec<String>) {
        let (text, items) = self.split_text_and_media();
        let urls = items
            .into_iter()
            .filter_map(|item| match item {
                MediaItem::Image(url) => Some(url),
                MediaItem::Video(url) => Some(url),
                MediaItem::Audio { .. } => None,
            })
            .collect();
        (text, urls)
    }

    pub fn has_audio(&self) -> bool {
        let (_, items) = self.split_text_and_media();
        items
            .iter()
            .any(|item| matches!(item, MediaItem::Audio { .. }))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContentPart {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub r#type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image_url: Option<ImageUrlContent>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub video_url: Option<VideoUrlContent>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_audio: Option<InputAudioContent>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputAudioContent {
    pub data: String,
    pub format: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageUrlContent {
    pub url: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VideoUrlContent {
    pub url: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub r#type: String,
    pub function: FunctionCall,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionCall {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallChunk {
    pub index: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub r#type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub function: Option<FunctionCallChunk>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionCallChunk {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arguments: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResponseMessage {
    pub role: String,
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    pub refusal: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Choice {
    pub index: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<ResponseMessage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta: Option<ChoiceDelta>,
    #[serde(default)]
    pub logprobs: Option<serde_json::Value>,
    #[serde(default)]
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChoiceDelta {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCallChunk>>,
}

fn default_chat_object() -> String {
    "chat.completion".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    #[serde(default = "default_chat_object")]
    pub object: String,
    #[serde(default)]
    pub created: u64,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_fingerprint: Option<String>,
    #[serde(default)]
    pub choices: Vec<Choice>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageGenerationRequest {
    pub prompt: String,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub n: Option<usize>,
    #[serde(default)]
    pub size: Option<String>,
    #[serde(default)]
    pub response_format: Option<String>,
    #[serde(default)]
    pub negative_prompt: Option<String>,
    #[serde(default)]
    pub steps: Option<u32>,
    #[serde(default, alias = "guidance")]
    pub cfg_scale: Option<f32>,
    #[serde(default)]
    pub seed: Option<i64>,
    #[serde(default)]
    pub aspect_ratio: Option<String>,
    #[serde(default)]
    pub sample_method: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VideoGenerationRequest {
    pub prompt: String,
    #[serde(default)]
    pub model: Option<String>,
    /// The picture the video starts from: a data URI, a URL or an allowed local path.
    #[serde(default)]
    pub image: Option<String>,
    /// The picture the video ends on. Needs `image`.
    #[serde(default)]
    pub end_image: Option<String>,
    #[serde(default)]
    pub size: Option<String>,
    #[serde(default)]
    pub negative_prompt: Option<String>,
    #[serde(default, alias = "video_frames")]
    pub frames: Option<u32>,
    #[serde(default)]
    pub fps: Option<u32>,
    #[serde(default)]
    pub steps: Option<u32>,
    #[serde(default, alias = "guidance")]
    pub cfg_scale: Option<f32>,
    #[serde(default)]
    pub seed: Option<i64>,
    #[serde(default)]
    pub sample_method: Option<String>,
    #[serde(default)]
    pub output_format: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VideoData {
    pub b64_json: String,
    pub mime_type: String,
    pub output_format: String,
    pub fps: u32,
    pub frame_count: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VideoGenerationResponse {
    pub created: u64,
    pub data: Vec<VideoData>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageGenerationResponse {
    pub created: u64,
    pub data: Vec<ImageData>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageDepthResponse {
    pub width: u32,
    pub height: u32,
    pub source_width: u32,
    pub source_height: u32,
    pub units: String,
    pub dtype: String,
    pub layout: String,
    pub values: Vec<f32>,
    pub min: f32,
    pub max: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preview_png_base64: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageData {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub b64_json: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq, Eq)]
pub struct PromptTokensDetails {
    #[serde(default)]
    pub cached_tokens: u32,
    #[serde(default)]
    pub audio_tokens: u32,
    #[serde(default)]
    pub image_tokens: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Usage {
    pub prompt_tokens: u32,
    /// Embedding replies (OpenAI, llama-server) omit it.
    #[serde(default)]
    pub completion_tokens: u32,
    pub total_tokens: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_details: Option<PromptTokensDetails>,
}

impl Usage {
    pub fn new(prompt_tokens: u32, completion_tokens: u32) -> Self {
        Self {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens.saturating_add(completion_tokens),
            prompt_tokens_details: None,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct SseResponse {
    pub choices: Vec<Choice>,
}

impl Default for SseResponse {
    fn default() -> Self {
        Self::new()
    }
}

impl SseResponse {
    pub fn new() -> Self {
        Self {
            choices: Vec::new(),
        }
    }
}

impl IntoResponse for SseResponse {
    fn into_response(self) -> axum::response::Response {
        let body = format!("data: {}\n\n", serde_json::to_string(&self).unwrap());
        axum::response::Response::builder()
            .status(axum::http::StatusCode::OK)
            .header("content-type", "text/event-stream")
            .body(body.into())
            .unwrap()
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ErrorResponse {
    pub error: ApiError,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApiError {
    pub message: String,
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub type_: Option<String>,
    pub param: Option<String>,
    pub code: Option<String>,
}

impl ApiError {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            type_: None,
            param: None,
            code: None,
        }
    }

    pub fn with_type(mut self, t: impl Into<String>) -> Self {
        self.type_ = Some(t.into());
        self
    }

    pub fn with_param(mut self, p: impl Into<String>) -> Self {
        self.param = Some(p.into());
        self
    }

    pub fn with_code(mut self, c: impl Into<String>) -> Self {
        self.code = Some(c.into());
        self
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelsResponse {
    pub object: String,
    pub data: Vec<ModelInfo>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vram_total_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vram_free_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vram_used_bytes: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelPermission {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub allow_create_engine: bool,
    pub allow_sampling: bool,
    pub allow_logprobs: bool,
    pub allow_search_indices: bool,
    pub allow_view: bool,
    pub allow_fine_tuning: bool,
    pub organization: String,
    pub group: Option<String>,
    pub is_blocking: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfo {
    /// Why this node cannot load the model. Only set together with `installed: false`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blocker: Option<String>,
    pub id: String,
    pub object: String,
    pub created: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub owned_by: Option<String>,
    pub permission: Vec<ModelPermission>,
    pub root: String,
    pub parent: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mtp_heads: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub capabilities: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tasks: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub live_speech_to_speech: Option<bool>,
    #[serde(default)]
    pub audio_operations: crate::audio_operations::AudioOperations,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub locality: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub modalities_in: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub modalities_out: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking_control: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reasoning_efforts: Vec<String>,
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub reasoning_effort_aliases: std::collections::BTreeMap<String, String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub default_reasoning_effort: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_image_edge_px: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub portrait_matting: Option<PortraitMattingInfo>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_image_references: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_masked_image_references: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_tokens: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_length: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_model_len: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub engine: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quantization: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vram_mb_estimate: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub load_ms_estimate: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resident: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub installed: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub roles: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aliases: Vec<String>,
}

impl ModelInfo {
    pub fn new(id: &str) -> Self {
        let clean_id = id.trim().to_string();
        let perm_id = format!(
            "modelperm-{}",
            clean_id.split('-').next().unwrap_or(&clean_id)
        );
        Self {
            blocker: None,
            id: clean_id.clone(),
            object: "model".to_string(),
            created: 1727827200,
            owned_by: Some("rune-infer".to_string()),
            permission: vec![ModelPermission {
                id: perm_id,
                object: "model_permission".to_string(),
                created: 1727827200,
                allow_create_engine: false,
                allow_sampling: true,
                allow_logprobs: true,
                allow_search_indices: false,
                allow_view: true,
                allow_fine_tuning: false,
                organization: "*".to_string(),
                group: None,
                is_blocking: false,
            }],
            root: clean_id,
            parent: None,
            mtp_heads: None,
            capabilities: None,
            tasks: Vec::new(),
            live_speech_to_speech: None,
            audio_operations: Default::default(),
            locality: None,
            modalities_in: None,
            modalities_out: None,
            tool_calls: None,
            thinking_control: None,
            reasoning_efforts: Vec::new(),
            reasoning_effort_aliases: Default::default(),
            default_reasoning_effort: None,
            max_image_edge_px: None,
            portrait_matting: None,
            max_image_references: None,
            max_masked_image_references: None,
            context_tokens: None,
            context_length: None,
            max_model_len: None,
            max_output_tokens: None,
            engine: None,
            quantization: None,
            vram_mb_estimate: None,
            load_ms_estimate: None,
            resident: None,
            installed: None,
            status: None,
            roles: Vec::new(),
            aliases: Vec::new(),
        }
    }

    pub fn with_mtp_heads(mut self, heads: Option<u32>) -> Self {
        self.mtp_heads = heads;
        self
    }

    pub fn with_capabilities(mut self, caps: Vec<String>) -> Self {
        self.capabilities = Some(caps);
        self
    }

    pub fn with_locality(mut self, locality: impl Into<String>) -> Self {
        self.locality = Some(locality.into());
        self
    }

    pub fn with_modalities_in(mut self, modalities: Vec<String>) -> Self {
        self.modalities_in = Some(modalities);
        self
    }

    pub fn with_modalities_out(mut self, modalities: Vec<String>) -> Self {
        self.modalities_out = Some(modalities);
        self
    }

    pub fn with_tool_calls(mut self, tool_calls: bool) -> Self {
        self.tool_calls = Some(tool_calls);
        self
    }

    pub fn with_thinking_control(mut self, control: impl Into<String>) -> Self {
        self.thinking_control = Some(control.into());
        self
    }

    pub fn with_max_image_edge_px(mut self, edge: u32) -> Self {
        self.max_image_edge_px = Some(edge);
        self
    }

    pub fn with_context_tokens(mut self, tokens: usize) -> Self {
        self.context_tokens = Some(tokens);
        self.context_length = Some(tokens);
        self.max_model_len = Some(tokens);
        self
    }

    pub fn with_max_output_tokens(mut self, tokens: Option<usize>) -> Self {
        self.max_output_tokens = tokens;
        self
    }

    pub fn with_engine(mut self, engine: Option<String>) -> Self {
        self.engine = engine;
        self
    }

    pub fn with_quantization(mut self, quant: Option<String>) -> Self {
        self.quantization = quant;
        self
    }

    pub fn with_vram_mb_estimate(mut self, vram_mb: Option<u64>) -> Self {
        self.vram_mb_estimate = vram_mb;
        self
    }

    pub fn with_load_ms_estimate(mut self, ms: Option<u64>) -> Self {
        self.load_ms_estimate = ms;
        self
    }

    pub fn with_resident(mut self, resident: bool) -> Self {
        self.resident = Some(resident);
        self
    }

    pub fn with_status(mut self, status: impl Into<String>) -> Self {
        self.status = Some(status.into());
        self
    }

    pub fn with_roles(mut self, roles: Vec<String>) -> Self {
        self.roles = roles;
        self
    }

    pub fn with_aliases(mut self, aliases: Vec<String>) -> Self {
        self.aliases = aliases;
        self
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PortraitMattingInfo {
    pub status: String,
    pub input_width: u32,
    pub input_height: u32,
    pub max_source_edge: u32,
    pub max_source_pixels: u64,
    pub device: String,
    pub platforms: Vec<String>,
    pub min_available_ram_bytes: u64,
    pub min_free_vram_bytes: u64,
    pub output: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthResponse {
    pub status: String,
    pub service: String,
    pub version: String,
    pub backend: String,
    #[serde(default)]
    pub models_configured: usize,
    #[serde(default)]
    pub models_loading: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub loaded_models: Option<Vec<String>>,
    #[serde(default)]
    pub busy: bool,
    #[serde(default)]
    pub active_requests: usize,
}

impl Default for HealthResponse {
    fn default() -> Self {
        Self::new()
    }
}

impl HealthResponse {
    pub fn detect_backend() -> String {
        if let Some(_bytes) = crate::inference::budget::detect_total_gpu_vram() {
            if cfg!(target_os = "macos") {
                "metal".to_string()
            } else {
                "cuda".to_string()
            }
        } else {
            "cpu".to_string()
        }
    }

    pub fn new() -> Self {
        Self {
            status: "ok".to_string(),
            service: "rune-infer".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            backend: Self::detect_backend(),
            models_configured: 0,
            models_loading: Vec::new(),
            loaded_models: None,
            busy: false,
            active_requests: 0,
        }
    }

    pub fn with_loaded_models(mut self, models: Vec<String>) -> Self {
        self.loaded_models = Some(models);
        self
    }

    pub fn with_concurrency(mut self, busy: bool, active_requests: usize) -> Self {
        self.busy = busy;
        self.active_requests = active_requests;
        self
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LivezResponse {
    pub status: String,
    pub service: String,
    pub version: String,
}

impl Default for LivezResponse {
    fn default() -> Self {
        Self::new()
    }
}

impl LivezResponse {
    pub fn new() -> Self {
        Self {
            status: "alive".to_string(),
            service: "rune-infer".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReadyzResponse {
    pub status: String,
    pub service: String,
    pub version: String,
    #[serde(default)]
    pub backend: String,
    pub models_configured: usize,
    pub models_loaded: Vec<String>,
    pub models_loading: Vec<String>,
    #[serde(default)]
    pub busy: bool,
    #[serde(default)]
    pub active_requests: usize,
}

impl ReadyzResponse {
    pub fn new(
        models_configured: usize,
        models_loaded: Vec<String>,
        models_loading: Vec<String>,
    ) -> Self {
        Self {
            status: "ready".to_string(),
            service: "rune-infer".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            backend: HealthResponse::detect_backend(),
            models_configured,
            models_loaded,
            models_loading,
            busy: false,
            active_requests: 0,
        }
    }

    pub fn with_concurrency(mut self, busy: bool, active_requests: usize) -> Self {
        self.busy = busy;
        self.active_requests = active_requests;
        self
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioTranscriptionResponse {
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub segments: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub words: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speakers: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speaker_activity: Option<std::collections::BTreeMap<String, Vec<SpeakerActivityInterval>>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioDiarizationSegment {
    pub id: usize,
    pub speaker: String,
    pub start: f64,
    pub end: f64,
    pub duration: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeakerActivityInterval {
    pub start: f64,
    pub end: f64,
    pub duration: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioDiarizationResponse {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    pub duration: f64,
    pub speakers: Vec<String>,
    pub segments: Vec<AudioDiarizationSegment>,
    pub speaker_activity: std::collections::BTreeMap<String, Vec<SpeakerActivityInterval>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DocumentSource {
    pub r#type: Option<String>,
    pub image_url: Option<String>,
    pub url: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DocumentOcrRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub document: Option<DocumentSource>,
    #[serde(default)]
    pub features: Option<Vec<String>>,
    #[serde(default)]
    pub response_format: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OcrDimensions {
    pub width: u32,
    pub height: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OcrLine {
    pub text: String,
    pub bbox: [u32; 4],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OcrSelectionMark {
    pub id: String,
    pub question_index: u32,
    pub value: u32,
    pub state: String,
    pub confidence: f64,
    pub bbox: [u32; 4],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OcrPage {
    pub page: u32,
    pub dimensions: OcrDimensions,
    pub lines: Vec<OcrLine>,
    pub selection_marks: Vec<OcrSelectionMark>,
    pub tables: Vec<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OcrUsage {
    pub pages_processed: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DocumentOcrResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub text: String,
    pub pages: Vec<OcrPage>,
    pub usage: OcrUsage,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageCaptionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub image: Option<String>,
    #[serde(default)]
    pub detail: Option<String>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageCaptionResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub caption: String,
    pub usage: Usage,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioTranslationResponse {
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioSpeechRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub input: String,
    #[serde(default)]
    pub voice: Option<String>,
    #[serde(default)]
    pub response_format: Option<String>,
    #[serde(default)]
    pub speed: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CreateEmbeddingRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub input: Option<serde_json::Value>,
    #[serde(default)]
    pub encoding_format: Option<String>,
    #[serde(default)]
    pub dimensions: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingObject {
    pub object: String,
    pub index: usize,
    pub embedding: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingResponse {
    pub object: String,
    pub data: Vec<EmbeddingObject>,
    pub model: String,
    pub usage: Usage,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RerankRequest {
    pub model: String,
    pub query: String,
    pub documents: Vec<String>,
    pub top_n: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerankResult {
    pub index: usize,
    pub relevance_score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerankResponse {
    pub model: String,
    pub object: String,
    pub results: Vec<RerankResult>,
    pub usage: Usage,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceActivityResponse {
    pub model: String,
    pub duration_seconds: f64,
    pub segments: Vec<VoiceActivitySegment>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceActivitySegment {
    pub start_seconds: f64,
    pub end_seconds: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WakeWordResponse {
    pub model: String,
    pub score: f32,
    pub detected: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keyword: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModerationRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub input: Option<serde_json::Value>,
}

pub type ModerationCategories = std::collections::BTreeMap<String, bool>;
pub type ModerationCategoryScores = std::collections::BTreeMap<String, f64>;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModerationResult {
    pub flagged: bool,
    pub categories: ModerationCategories,
    pub category_scores: ModerationCategoryScores,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModerationResponse {
    pub id: String,
    pub model: String,
    pub results: Vec<ModerationResult>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NluIntentRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub text: Option<String>,
    #[serde(default)]
    pub candidate_intents: Option<Vec<String>>,
    #[serde(default)]
    pub candidate_entities: Option<Vec<String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NluIntent {
    pub name: String,
    pub confidence: f64,
}

impl NluIntent {
    pub fn new(name: impl Into<String>, confidence: f64) -> Self {
        Self {
            name: name.into(),
            confidence,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NluEntity {
    pub r#type: String,
    pub value: String,
    pub start: usize,
    pub end: usize,
    pub confidence: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NluIntentResponse {
    pub id: String,
    pub object: String,
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub intent: Option<NluIntent>,
    pub entities: Vec<NluEntity>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub state: DecisionState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub images: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screenshot: Option<String>,
    pub questions: DecisionQuestions,
}

impl DecisionRequest {
    pub fn extract_state_and_images(&self) -> (String, Vec<String>) {
        let (text, mut images) = self.state.split_text_and_images();
        if let Some(ref imgs) = self.images {
            images.extend(imgs.clone());
        }
        if let Some(ref img) = self.image {
            images.push(img.clone());
        }
        if let Some(ref sc) = self.screenshot {
            images.push(sc.clone());
        }
        (text, images)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum DecisionQuestions {
    List(Vec<DecisionQuestion>),
    Map(HashMap<String, RawDecisionQuestion>),
}

impl DecisionQuestions {
    pub fn into_vec(self) -> Vec<DecisionQuestion> {
        match self {
            DecisionQuestions::List(list) => list,
            DecisionQuestions::Map(map) => map
                .into_iter()
                .map(|(name, raw)| DecisionQuestion {
                    name,
                    r#type: raw.r#type,
                    instruction: raw.instruction,
                    criteria: raw.criteria,
                })
                .collect(),
        }
    }

    pub fn is_empty(&self) -> bool {
        match self {
            DecisionQuestions::List(list) => list.is_empty(),
            DecisionQuestions::Map(map) => map.is_empty(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RawDecisionQuestion {
    pub r#type: String,
    #[serde(alias = "instructions", alias = "prompt", alias = "description")]
    pub instruction: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub criteria: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum DecisionState {
    Text(String),
    Multimodal {
        #[serde(default)]
        text: Option<String>,
        #[serde(default)]
        images: Option<Vec<String>>,
        #[serde(default)]
        image: Option<String>,
        #[serde(default)]
        screenshot: Option<String>,
    },
    Json(serde_json::Value),
}

impl DecisionState {
    pub fn split_text_and_images(&self) -> (String, Vec<String>) {
        match self {
            DecisionState::Text(t) => (t.clone(), Vec::new()),
            DecisionState::Multimodal {
                text,
                images,
                image,
                screenshot,
            } => {
                let mut img_list = Vec::new();
                if let Some(imgs) = images {
                    img_list.extend(imgs.clone());
                }
                if let Some(img) = image {
                    img_list.push(img.clone());
                }
                if let Some(sc) = screenshot {
                    img_list.push(sc.clone());
                }
                (text.clone().unwrap_or_default(), img_list)
            }
            DecisionState::Json(v) => {
                if let Some(s) = v.as_str() {
                    (s.to_string(), Vec::new())
                } else if let Some(map) = v.as_object() {
                    let mut text_parts = Vec::new();
                    let mut img_list = Vec::new();
                    for (k, val) in map {
                        if k == "images" {
                            if let Some(arr) = val.as_array() {
                                for item in arr {
                                    if let Some(s) = item.as_str() {
                                        img_list.push(s.to_string());
                                    }
                                }
                            }
                        } else if k == "image" || k == "screenshot" {
                            if let Some(s) = val.as_str() {
                                img_list.push(s.to_string());
                            }
                        } else if k == "text" {
                            if let Some(s) = val.as_str() {
                                text_parts.push(s.to_string());
                            }
                        } else {
                            text_parts.push(format!("{}: {}", k, val));
                        }
                    }
                    (text_parts.join("\n"), img_list)
                } else {
                    (
                        serde_json::to_string_pretty(v).unwrap_or_default(),
                        Vec::new(),
                    )
                }
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionQuestion {
    #[serde(default)]
    pub name: String,
    pub r#type: String,
    #[serde(alias = "instructions", alias = "prompt", alias = "description")]
    pub instruction: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub criteria: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub answers: HashMap<String, DecisionAnswer>,
    pub usage: Usage,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum DecisionAnswer {
    Noul {
        decision: bool,
        probability: f64,
    },
    Choice {
        decision: String,
        confidence: f64,
        probabilities: HashMap<String, f64>,
    },
    Score {
        level: String,
        score: f64,
        probabilities: HashMap<String, f64>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegionCrop {
    #[serde(rename = "box")]
    pub box_: [f64; 4],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
}

/// Five normalized image points in SCRFD order: eyes, nose, mouth corners (left then right).
pub type FaceLandmarks = [[f32; 2]; 5];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageEmbeddingsRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub image: Option<String>,
    #[serde(default)]
    pub regions: Option<Vec<RegionCrop>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub face_landmarks: Option<FaceLandmarks>,
    #[serde(default)]
    pub encoding_format: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageRegionEmbeddingObject {
    pub object: String,
    pub index: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    pub embedding: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageEmbeddingsResponse {
    pub object: String,
    pub data: Vec<ImageRegionEmbeddingObject>,
    pub model: String,
    pub usage: ImageEmbeddingsUsage,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageEmbeddingsUsage {
    pub total_regions: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectObjectsRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub image: Option<String>,
    /// Face crop from the detector's `bbox_pixels`, paired with `body_box`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub face_box: Option<DetectionBboxPixels>,
    /// Body crop from the detector's `bbox_pixels`, paired with `face_box`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body_box: Option<DetectionBboxPixels>,
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default)]
    pub categories: Option<Vec<String>>,
    #[serde(default)]
    pub confidence_threshold: Option<f32>,
    #[serde(default)]
    pub iou_threshold: Option<f32>,
    #[serde(default)]
    pub features: Option<Vec<String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageSegmentationRequest {
    pub point: Option<[f32; 2]>,
    #[serde(rename = "box")]
    pub bbox: Option<[f32; 4]>,
    pub model: String,
    pub image: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageClassificationRequest {
    pub model: String,
    pub image: String,
    /// Labels returned per head, highest score first (default 5).
    #[serde(default)]
    pub top_k: Option<usize>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MeshGenerationParameters {
    pub identity: Option<Vec<f32>>,
    pub expression: Option<Vec<f32>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeshGenerationRequest {
    pub model: String,
    #[serde(default)]
    pub parameters: MeshGenerationParameters,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeshGenerationResponse {
    pub model: String,
    pub obj: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassificationScore {
    pub index: usize,
    pub label: String,
    pub score: f32,
}

/// One model output (a classifier may have several, e.g. race, gender, age).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassificationHead {
    pub index: usize,
    pub scores: Vec<ClassificationScore>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageClassificationResponse {
    pub model: String,
    pub execution_provider: String,
    pub width: u32,
    pub height: u32,
    #[serde(default)]
    pub heads: Vec<ClassificationHead>,
    /// Numeric readings for models that estimate quantities (head pose, gaze).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub measurements: Vec<Measurement>,
    /// Model rotation matrix for head pose, in row-major order.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotation_matrix: Option<[[f32; 3]; 3]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Measurement {
    pub name: String,
    pub value: f64,
    pub unit: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PortraitMattingResponse {
    pub model: String,
    pub execution_provider: String,
    pub width: u32,
    pub height: u32,
    pub exif_orientation_applied: bool,
    pub inference_width: u32,
    pub inference_height: u32,
    pub max_source_edge: u32,
    pub max_source_pixels: u64,
    pub alpha_matte: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VideoMattingResponse {
    pub model: String,
    pub execution_provider: String,
    pub width: u32,
    pub height: u32,
    pub frame_count: usize,
    pub video: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SemanticClass {
    pub id: u8,
    pub label: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageSegmentationResponse {
    pub model: String,
    pub execution_provider: String,
    pub width: u32,
    pub height: u32,
    pub class_map: String,
    pub classes: Vec<SemanticClass>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectionBox {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectionBboxPixels {
    pub x_min: u32,
    pub y_min: u32,
    pub x_max: u32,
    pub y_max: u32,
}

impl DetectionBboxPixels {
    pub(crate) fn fits(&self, width: u32, height: u32) -> bool {
        self.x_min < self.x_max
            && self.y_min < self.y_max
            && self.x_max <= width
            && self.y_max <= height
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectionPoseKeypoint {
    pub name: String,
    pub x: f64,
    pub y: f64,
    pub confidence: f64,
    /// Model-relative depth, when the landmark model supplies it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relative_depth: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectionAttributes {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub age: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gender: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expression: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub glasses: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mask: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub liveness: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectionOrientedBox {
    pub corners_pixels: [[f64; 2]; 4],
    pub angle_radians: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectionItem {
    pub object: String,
    pub index: usize,
    pub label: String,
    pub confidence: f64,
    #[serde(rename = "box")]
    pub box_: DetectionBox,
    pub bbox_pixels: DetectionBboxPixels,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub oriented_box: Option<DetectionOrientedBox>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mask: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pose: Option<Vec<DetectionPoseKeypoint>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub attributes: Option<DetectionAttributes>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectObjectsResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub execution_provider: Option<String>,
    pub data: Vec<DetectionItem>,
    pub usage: DetectObjectsUsage,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectObjectsUsage {
    pub image_width: u32,
    pub image_height: u32,
    pub total_objects: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecognizeTarget {
    pub label: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub collection: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecognizeObjectsRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub image: Option<String>,
    #[serde(default)]
    pub top_k: Option<usize>,
    pub targets: Vec<RecognizeTarget>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecognitionMatch {
    pub object: String,
    pub index: usize,
    pub label: String,
    pub similarity: f64,
    pub r#type: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecognizeObjectsResponse {
    pub object: String,
    pub model: String,
    pub data: Vec<RecognitionMatch>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageUpscaleRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub image: Option<String>,
    #[serde(default)]
    pub scale: Option<u32>,
    #[serde(default)]
    pub response_format: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageUpscaleUsage {
    pub input_width: u32,
    pub input_height: u32,
    pub output_width: u32,
    pub output_height: u32,
    pub scale: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageUpscaleResponse {
    pub created: u64,
    pub data: Vec<ImageData>,
    pub usage: ImageUpscaleUsage,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageRestorationRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub image: Option<String>,
    #[serde(default)]
    pub fidelity_weight: Option<f32>,
    #[serde(default)]
    pub face_upsample: Option<bool>,
    #[serde(default)]
    pub response_format: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageRestorationResponse {
    pub created: u64,
    pub data: Vec<ImageData>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageStyleTransferRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub content_image: Option<String>,
    pub style_image: Option<String>,
    #[serde(default)]
    pub strength: Option<f32>,
    #[serde(default)]
    pub response_format: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageStyleTransferResponse {
    pub created: u64,
    pub data: Vec<ImageData>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageGroundingRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub image: Option<String>,
    #[serde(alias = "target", alias = "prompt")]
    pub query: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageGroundingResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub query: String,
    pub point: [u32; 2],
    pub point_pixels: [u32; 2],
    pub box_2d: [u32; 4],
    pub box_normalized: [f64; 4],
    pub image_width: u32,
    pub image_height: u32,
    pub confidence: f64,
}
