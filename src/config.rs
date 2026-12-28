use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Defaults {
    server: ServerConfig,
    listen: ListenDefaults,
    proxy_rate_limits: RateLimitConfig,
    pub(crate) registry: RegistryDefaults,
    pub(crate) downloads: DownloadDefaults,
    pub(crate) llama_kv_cache_type: String,
    pub(crate) voice_activity: VoiceActivityDefaults,
    pub(crate) speech_dialogue: SpeechDialogueDefaults,
    pub(crate) trellis: TrellisDefaults,
    #[cfg_attr(not(any(windows, test)), allow(dead_code))]
    pub(crate) nlu_max_input_tokens: std::num::NonZeroUsize,
    pub(crate) model_wait_seconds: std::num::NonZeroU64,
    pub(crate) llama_startup_timeout_seconds: std::num::NonZeroU64,
    pub(crate) request_log_max_bytes: std::num::NonZeroU64,
    pub(crate) event_stream_keep_alive_seconds: std::num::NonZeroU64,
    pub(crate) config_poll_seconds: std::num::NonZeroU64,
    pub(crate) worker_heartbeat_seconds: std::num::NonZeroU64,
    #[cfg_attr(not(feature = "master"), allow(dead_code))]
    pub(crate) worker_lease_seconds: std::num::NonZeroU64,
    #[cfg_attr(not(feature = "master"), allow(dead_code))]
    pub(crate) dashboard_inventory_seconds: std::num::NonZeroU64,
    #[cfg_attr(not(feature = "master"), allow(dead_code))]
    pub(crate) dashboard_fetch_timeout_seconds: std::num::NonZeroU64,
    #[cfg_attr(not(feature = "master"), allow(dead_code))]
    pub(crate) dashboard_lifecycle_timeout_seconds: std::num::NonZeroU64,
    #[cfg_attr(not(feature = "master"), allow(dead_code))]
    pub(crate) dashboard_session_seconds: std::num::NonZeroU64,
    #[cfg_attr(not(feature = "master"), allow(dead_code))]
    pub(crate) dashboard_max_sessions: std::num::NonZeroUsize,
    #[cfg_attr(not(feature = "master"), allow(dead_code))]
    pub(crate) relay_max_body_bytes: std::num::NonZeroUsize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct RegistryDefaults {
    pub(crate) models_url: String,
    pub(crate) engines_url: String,
    pub(crate) max_bytes: u64,
    pub(crate) connect_timeout_seconds: u64,
    pub(crate) request_timeout_seconds: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct DownloadDefaults {
    pub(crate) connect_timeout_seconds: u64,
    pub(crate) request_timeout_seconds: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct VoiceActivityDefaults {
    pub(crate) max_audio_seconds: usize,
    pub(crate) threshold: f32,
    pub(crate) threshold_margin: f32,
    pub(crate) min_speech_ms: usize,
    pub(crate) min_silence_ms: usize,
    pub(crate) speech_padding_ms: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SpeechDialogueDefaults {
    pub session_seconds: u64,
    pub startup_timeout_seconds: u64,
    pub idle_timeout_seconds: u64,
    pub io_timeout_seconds: u64,
    pub max_pending_frames: usize,
    pub vram_headroom_mib: u64,
    pub language: String,
}

#[derive(Deserialize)]
pub(crate) struct TrellisDefaults {
    pub resolution: u32,
    pub timeout_seconds: u64,
    pub min_free_vram_bytes: u64,
    pub max_image_dimension: u32,
    pub max_input_image_bytes: usize,
    pub max_glb_bytes: u64,
}

#[derive(Deserialize)]
struct ListenDefaults {
    master: ListenAddress,
    worker: ListenAddress,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct ListenAddress {
    pub host: String,
    pub port: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    Master,
    Worker,
}

impl Role {
    /// The address that `setup` writes: the environment, then the bundled defaults.
    pub fn setup_address(self) -> anyhow::Result<ListenAddress> {
        let listen = &defaults().listen;
        let fallback = match self {
            Self::Master => &listen.master,
            Self::Worker => &listen.worker,
        };
        self.resolve(None, None, fallback.clone(), |name| {
            std::env::var(name).ok()
        })
    }

    /// The address to listen on: command line, then the environment, then server.json.
    pub fn listen_address(
        self,
        host: Option<&str>,
        port: Option<u16>,
        server: &ServerConfig,
    ) -> anyhow::Result<ListenAddress> {
        let configured = ListenAddress {
            host: server.host.clone(),
            port: server.port,
        };
        self.resolve(host, port, configured, |name| std::env::var(name).ok())
    }

    fn resolve(
        self,
        host: Option<&str>,
        port: Option<u16>,
        fallback: ListenAddress,
        env: impl Fn(&str) -> Option<String>,
    ) -> anyhow::Result<ListenAddress> {
        let (host_name, port_name) = match self {
            Self::Master => ("RUNE_MASTER_HOST", "RUNE_MASTER_PORT"),
            Self::Worker => ("RUNE_WORKER_HOST", "RUNE_WORKER_PORT"),
        };
        let env = |name| {
            env(name)
                .map(|value| value.trim().to_owned())
                .filter(|value| !value.is_empty())
        };
        let port = match (port, env(port_name)) {
            (Some(port), _) => port,
            (None, Some(value)) => value
                .parse()
                .map_err(|_| anyhow::anyhow!("{port_name} must be a TCP port, not '{value}'"))?,
            (None, None) => fallback.port,
        };
        Ok(ListenAddress {
            host: host
                .map(str::to_owned)
                .or_else(|| env(host_name))
                .unwrap_or(fallback.host),
            port,
        })
    }
}

pub(crate) fn defaults() -> &'static Defaults {
    static DEFAULTS: std::sync::LazyLock<Defaults> = std::sync::LazyLock::new(|| {
        Defaults::deserialize(raw_defaults())
            .expect("bundled defaults must match the configuration schema")
    });
    &DEFAULTS
}

// Serde field defaults read the source directly to avoid reentering the typed initializer.
fn raw_defaults() -> &'static serde_json::Value {
    static JSON: std::sync::LazyLock<serde_json::Value> = std::sync::LazyLock::new(|| {
        serde_json::from_str(include_str!(concat!(
            env!("OUT_DIR"),
            "/bundled-server-defaults.json"
        )))
        .expect("bundled defaults must be valid JSON")
    });
    &JSON
}

fn bundled_field<T: serde::de::DeserializeOwned>(section: &str, name: &str) -> T {
    T::deserialize(&raw_defaults()[section][name])
        .unwrap_or_else(|error| panic!("invalid bundled default {section}.{name}: {error}"))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum ProviderType {
    #[default]
    Local,
    #[serde(alias = "openai")]
    OpenAi,
    #[serde(alias = "anthropic")]
    Anthropic,
    #[serde(alias = "google", alias = "gemini")]
    Google,
    #[serde(alias = "openrouter")]
    OpenRouter,
    #[serde(alias = "custom")]
    Custom,
}

impl ProviderType {
    pub fn is_local(&self) -> bool {
        matches!(self, ProviderType::Local)
    }

    pub fn from_name(name: &str) -> Option<Self> {
        [
            ProviderType::Local,
            ProviderType::OpenAi,
            ProviderType::Anthropic,
            ProviderType::Google,
            ProviderType::OpenRouter,
            ProviderType::Custom,
        ]
        .into_iter()
        .find(|p| p.as_str() == name)
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            ProviderType::Local => "local",
            ProviderType::OpenAi => "openai",
            ProviderType::Anthropic => "anthropic",
            ProviderType::Google => "google",
            ProviderType::OpenRouter => "openrouter",
            ProviderType::Custom => "custom",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RateLimitConfig {
    #[serde(default = "default_rpm")]
    pub requests_per_minute: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens_per_minute: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requests_per_day: Option<u32>,
    #[serde(default = "default_max_concurrent")]
    pub max_concurrent: usize,
    #[serde(default = "default_queue_timeout")]
    pub queue_timeout_seconds: u64,
    #[serde(default = "default_max_retries")]
    pub max_retries: u32,
    #[serde(default = "default_retry_delay_ms")]
    pub retry_delay_ms: u64,
    #[serde(default = "default_retry_timeout")]
    pub retry_timeout_seconds: u64,
}

fn default_rpm() -> u32 {
    bundled_field("proxy_rate_limits", "requests_per_minute")
}

fn default_max_concurrent() -> usize {
    bundled_field("proxy_rate_limits", "max_concurrent")
}

fn default_queue_timeout() -> u64 {
    bundled_field("proxy_rate_limits", "queue_timeout_seconds")
}

fn default_max_retries() -> u32 {
    bundled_field("proxy_rate_limits", "max_retries")
}

fn default_retry_delay_ms() -> u64 {
    bundled_field("proxy_rate_limits", "retry_delay_ms")
}

fn default_retry_timeout() -> u64 {
    bundled_field("proxy_rate_limits", "retry_timeout_seconds")
}

impl RateLimitConfig {
    pub fn effective_retry_delay_ms(&self) -> u64 {
        self.retry_delay_ms
    }
}

impl Default for RateLimitConfig {
    fn default() -> Self {
        defaults().proxy_rate_limits.clone()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "PascalCase")]
pub enum Modality {
    MeshGeneration,
    DepthEstimation,
    Text,
    VisionText,
    #[serde(
        alias = "omni",
        alias = "Omni",
        alias = "multimodal",
        alias = "Multimodal"
    )]
    Omni,
    ImageGeneration,
    #[serde(alias = "video", alias = "video-generation")]
    VideoGeneration,
    #[serde(alias = "AudioToText", alias = "AudioTranscription")]
    SpeechToText,
    #[serde(alias = "TextToAudio", alias = "AudioSpeech")]
    TextToSpeech,
    #[serde(alias = "SpeechToSpeechTranslation", alias = "S2ST")]
    SpeechToSpeech,
    #[serde(alias = "embedding", alias = "embeddings")]
    Embedding,
    #[serde(alias = "moderation", alias = "moderations", alias = "guardrails")]
    Moderation,
    #[serde(alias = "nlu", alias = "intent", alias = "classifier")]
    Nlu,
    #[serde(alias = "ocr", alias = "omr")]
    Ocr,
    #[serde(alias = "detection", alias = "object-detection")]
    ObjectDetection,
    #[serde(alias = "image_embedding", alias = "image-embeddings")]
    ImageEmbedding,
    #[serde(alias = "restoration", alias = "face-restoration")]
    ImageRestoration,
    #[serde(alias = "upscale", alias = "super-resolution")]
    ImageUpscale,
    #[serde(alias = "style_transfer", alias = "style")]
    ImageStyleTransfer,
    #[serde(
        alias = "SpeechAnalysis",
        alias = "diarization",
        alias = "speaker_diarization"
    )]
    SpeechAnalysis,
    #[serde(alias = "vad", alias = "voice-activity")]
    VoiceActivity,
    #[serde(alias = "wakeword", alias = "wake-word")]
    WakeWord,
    #[serde(
        alias = "decision",
        alias = "decisions",
        alias = "system1",
        alias = "system_one"
    )]
    Decision,
}

impl Modality {
    pub fn as_str(&self) -> &'static str {
        match self {
            Modality::MeshGeneration => "mesh-generation",
            Modality::DepthEstimation => "depth-estimation",
            Modality::Text => "text",
            Modality::VisionText => "vision-text",
            Modality::Omni => "omni",
            Modality::ImageGeneration => "image-generation",
            Modality::VideoGeneration => "video-generation",
            Modality::SpeechToText => "speech-to-text",
            Modality::TextToSpeech => "text-to-speech",
            Modality::SpeechToSpeech => "speech-to-speech",
            Modality::Embedding => "embedding",
            Modality::Moderation => "moderation",
            Modality::Nlu => "nlu",
            Modality::Ocr => "ocr",
            Modality::ObjectDetection => "object-detection",
            Modality::ImageEmbedding => "image-embedding",
            Modality::ImageRestoration => "image-restoration",
            Modality::ImageUpscale => "image-upscale",
            Modality::ImageStyleTransfer => "image-style-transfer",
            Modality::SpeechAnalysis => "speech-analysis",
            Modality::VoiceActivity => "voice-activity",
            Modality::WakeWord => "wake-word",
            Modality::Decision => "decision",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub api_key: Option<String>,
    pub max_loaded_models: usize,
    pub idle_unload_seconds: u64,
    #[serde(default = "default_vram_budget_ratio")]
    pub vram_budget_ratio: f64,
    #[serde(default = "default_ram_budget_ratio")]
    pub ram_budget_ratio: f64,
    #[serde(default)]
    pub engine_backend: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub model_storage_roots: Vec<std::path::PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_install_root: Option<std::path::PathBuf>,
    /// Master only: worker URLs that may receive sensitive requests.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub private_workers: Vec<String>,
}

impl ServerConfig {
    pub fn effective_api_key(&self) -> Option<String> {
        self.api_key
            .clone()
            .or_else(|| std::env::var("RUNE_API_KEY").ok())
            .or_else(|| std::env::var("API_KEY").ok())
            .filter(|key| !key.trim().is_empty())
    }
}

impl Default for ServerConfig {
    fn default() -> Self {
        defaults().server.clone()
    }
}

fn default_vram_budget_ratio() -> f64 {
    bundled_field("server", "vram_budget_ratio")
}

fn default_ram_budget_ratio() -> f64 {
    bundled_field("server", "ram_budget_ratio")
}

#[derive(Debug, Clone)]
pub struct ModelRegistry {
    pub schema_version: u32,
    pub server: ServerConfig,
    pub models: Vec<ModelConfig>,
    pub roles: HashMap<String, String>,
    pub aliases: HashMap<String, String>,
}

impl Default for ModelRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl ModelRegistry {
    pub fn new() -> Self {
        Self {
            schema_version: crate::schema::SCHEMA_VERSION,
            server: ServerConfig::default(),
            models: Vec::new(),
            roles: HashMap::new(),
            aliases: HashMap::new(),
        }
    }

    pub fn from_files<P1: AsRef<Path>, P2: AsRef<Path>>(
        server_path: P1,
        catalog_path: P2,
    ) -> Result<Self> {
        Self::from_worker_files(server_path, catalog_path)
    }

    pub fn from_files_with_env<P1: AsRef<Path>, P2: AsRef<Path>>(
        server_path: P1,
        catalog_path: P2,
        overrides: &[(String, String)],
    ) -> Result<Self> {
        Self::load_files(server_path, catalog_path, overrides, None)
    }

    pub fn from_worker_files(
        server_path: impl AsRef<Path>,
        catalog_path: impl AsRef<Path>,
    ) -> Result<Self> {
        Self::load_files(server_path, catalog_path, &[], Some(false))
    }

    pub fn from_master_files(
        server_path: impl AsRef<Path>,
        catalog_path: impl AsRef<Path>,
    ) -> Result<Self> {
        Self::load_files(server_path, catalog_path, &[], Some(true))
    }

    fn load_files(
        server_path: impl AsRef<Path>,
        catalog_path: impl AsRef<Path>,
        overrides: &[(String, String)],
        remote: Option<bool>,
    ) -> Result<Self> {
        let server_path = server_path.as_ref();
        let catalog_path = catalog_path.as_ref();

        let raw_server = std::fs::read_to_string(server_path)
            .with_context(|| format!("Failed to read server config: {}", server_path.display()))?;
        let raw_catalog = std::fs::read_to_string(catalog_path).with_context(|| {
            format!("Failed to read catalog config: {}", catalog_path.display())
        })?;
        let raw_catalog = if let Some(remote) = remote {
            profile_catalog(&raw_catalog, remote)?
        } else {
            raw_catalog
        };

        let lookup = |name: &str| {
            overrides
                .iter()
                .find(|(k, _)| k == name)
                .map(|(_, v)| v.clone())
                .or_else(|| std::env::var(name).ok())
        };

        let interp_server = interpolate_with(&raw_server, &lookup)?;
        let interp_catalog = interpolate_with(&raw_catalog, &lookup)?;

        let server_file: crate::schema::ServerFile = serde_json::from_str(&interp_server)
            .with_context(|| format!("Invalid server config at {}", server_path.display()))?;
        if server_file.schema_version != crate::schema::SCHEMA_VERSION {
            anyhow::bail!(
                "{} uses schema_version {} but rune-infer requires schema_version {}.",
                server_path.display(),
                server_file.schema_version,
                crate::schema::SCHEMA_VERSION
            );
        }

        let catalog_file: crate::schema::CatalogFile = serde_json::from_str(&interp_catalog)
            .with_context(|| format!("Invalid catalog config at {}", catalog_path.display()))?;
        if catalog_file.schema_version != crate::schema::SCHEMA_VERSION {
            anyhow::bail!(
                "{} uses schema_version {} but rune-infer requires schema_version {}.",
                catalog_path.display(),
                catalog_file.schema_version,
                crate::schema::SCHEMA_VERSION
            );
        }

        let models = catalog_file
            .models
            .into_iter()
            .map(ModelConfig::try_from)
            .collect::<Result<Vec<_>>>()?;

        let registry = Self {
            schema_version: crate::schema::SCHEMA_VERSION,
            server: server_file.server,
            models,
            roles: catalog_file.roles,
            aliases: catalog_file.aliases,
        };
        registry.validate()?;
        Ok(registry)
    }

    pub fn from_json(json: &str, origin: Option<&str>) -> Result<Self> {
        #[derive(Deserialize)]
        struct Version {
            #[serde(default)]
            schema_version: u32,
        }
        let version: Version =
            serde_json::from_str(json).context("Failed to parse config as JSON")?;
        if version.schema_version != crate::schema::SCHEMA_VERSION {
            anyhow::bail!(
                "{} uses config schema_version {} but Rune Infer requires schema_version {}",
                origin.unwrap_or("The config"),
                version.schema_version,
                crate::schema::SCHEMA_VERSION
            );
        }
        let file: crate::schema::RegistryFile =
            serde_json::from_str(json).context("Invalid config")?;
        let models = file
            .models
            .into_iter()
            .map(ModelConfig::try_from)
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            schema_version: crate::schema::SCHEMA_VERSION,
            server: file.server,
            models,
            roles: file.roles,
            aliases: file.aliases,
        })
    }

    pub fn validate(&self) -> Result<()> {
        let mut seen_ids = std::collections::HashMap::new();
        for model in &self.models {
            if seen_ids.contains_key(&model.id) {
                anyhow::bail!("Duplicate model id '{}'", model.id);
            }
            seen_ids.insert(model.id.clone(), model.name.clone());
            model.validate()?;
        }
        Ok(())
    }

    pub(crate) fn into_worker(mut self) -> Self {
        self.models.retain(ModelConfig::is_local);
        self.roles
            .retain(|_, id| self.models.iter().any(|m| m.id == *id));
        self.aliases
            .retain(|_, id| self.models.iter().any(|m| m.id == *id));
        self
    }

    fn clean_model_slug(s: &str) -> &str {
        let after_slash = s.split_once('/').map(|(_, r)| r).unwrap_or(s);
        after_slash
            .strip_suffix("-GGUF")
            .or_else(|| after_slash.strip_suffix("-gguf"))
            .or_else(|| after_slash.strip_suffix(".gguf"))
            .unwrap_or(after_slash)
    }

    pub fn find(&self, id: &str) -> Option<&ModelConfig> {
        self.models
            .iter()
            .find(|m| m.id == id)
            .or_else(|| {
                if let Some(target) = self.roles.get(id).or_else(|| self.aliases.get(id)) {
                    self.models.iter().find(|m| m.id == *target)
                } else {
                    None
                }
            })
            .or_else(|| {
                self.models.iter().find(|m| {
                    m.roles.iter().any(|r| r.eq_ignore_ascii_case(id))
                        || m.aliases.iter().any(|a| a.eq_ignore_ascii_case(id))
                })
            })
            .or_else(|| {
                self.models
                    .iter()
                    .find(|m| m.id.eq_ignore_ascii_case(id) || m.name.eq_ignore_ascii_case(id))
            })
            .or_else(|| {
                let canonical = crate::model_registry::canonical_local_model_id(id);
                self.models
                    .iter()
                    .filter(|model| model.is_local())
                    .find(|model| {
                        crate::model_registry::canonical_local_model_id(&model.id)
                            .eq_ignore_ascii_case(canonical)
                    })
            })
            .or_else(|| {
                let req_clean = Self::clean_model_slug(id);
                self.models.iter().find(|m| {
                    let m_clean = Self::clean_model_slug(&m.id);
                    m_clean.eq_ignore_ascii_case(req_clean)
                        || m.name.eq_ignore_ascii_case(req_clean)
                        || id.split_once('/').is_some_and(|(_, short)| {
                            m.id.eq_ignore_ascii_case(short) || m.name.eq_ignore_ascii_case(short)
                        })
                        || m.id
                            .split_once('/')
                            .is_some_and(|(_, short)| short.eq_ignore_ascii_case(id))
                })
            })
            .or_else(|| {
                let lower = id.to_lowercase();
                let has = |words: &[&str]| words.iter().any(|w| lower.contains(w));
                let modality = if has(&["embed"]) {
                    Modality::Embedding
                } else if has(&["moderation"]) {
                    Modality::Moderation
                } else if has(&["intent", "nlu"]) {
                    Modality::Nlu
                } else if has(&["ocr"]) {
                    Modality::Ocr
                } else if has(&["whisper", "transcription", "asr"]) {
                    Modality::SpeechToText
                } else if has(&["tts", "speech"]) {
                    Modality::TextToSpeech
                } else if has(&["s2st"]) {
                    Modality::SpeechToSpeech
                } else if has(&["detection"]) {
                    Modality::ObjectDetection
                } else if has(&["diar", "diariz", "nemotron", "speaker"]) {
                    Modality::SpeechAnalysis
                } else if has(&["decision", "system1", "bison"]) {
                    Modality::Decision
                } else if has(&["omni", "multimodal"]) {
                    Modality::Omni
                } else {
                    return None;
                };
                self.models.iter().find(|m| m.modality == modality)
            })
    }
}

pub fn interpolate_env_vars(raw: &str) -> Result<String> {
    interpolate_with(raw, &|name| std::env::var(name).ok())
}

pub(crate) fn profile_catalog(raw: &str, remote: bool) -> Result<String> {
    let mut catalog: serde_json::Value = serde_json::from_str(raw)?;
    let models = catalog["models"]
        .as_array_mut()
        .context("Catalog models must be an array")?;
    let is_remote = |model: &serde_json::Value| model.get("remote").is_some_and(|v| !v.is_null());
    if models.iter().all(|model| is_remote(model) == remote) {
        return Ok(raw.to_owned());
    }
    models.retain(|model| is_remote(model) == remote);
    let ids: std::collections::HashSet<_> = models
        .iter()
        .filter_map(|model| model["id"].as_str().map(str::to_owned))
        .collect();
    for field in ["roles", "aliases"] {
        if let Some(items) = catalog.get_mut(field).and_then(|v| v.as_object_mut()) {
            items.retain(|_, id| id.as_str().is_some_and(|id| ids.contains(id)));
        }
    }
    Ok(serde_json::to_string_pretty(&catalog)?)
}

pub fn interpolate_with(raw: &str, lookup: &dyn Fn(&str) -> Option<String>) -> Result<String> {
    let mut result = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();

    while let Some(c) = chars.next() {
        if c == '{' && chars.peek() == Some(&'{') {
            chars.next();
            let mut var_name = String::new();
            let mut closed = false;

            while let Some(inner) = chars.next() {
                if inner == '}' && chars.peek() == Some(&'}') {
                    chars.next();
                    closed = true;
                    break;
                }
                var_name.push(inner);
            }

            if !closed {
                anyhow::bail!("Unclosed template parameter '{{{{{var_name}' in config");
            }

            let var_trimmed = var_name.trim();
            match lookup(var_trimmed).ok_or(()) {
                Ok(val) => {
                    let escaped = val.replace('\\', "\\\\").replace('"', "\\\"");
                    result.push_str(&escaped);
                }
                Err(_) => {
                    anyhow::bail!(
                        "Configuration references environment variable '{}' via '{{{{{}}}}}', but it is not set in .env or the system environment",
                        var_trimmed,
                        var_trimmed
                    );
                }
            }
        } else {
            result.push(c);
        }
    }

    Ok(result)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum EngineKind {
    Basalt,
    SpeechCpp,
    TrellisCpp,
    Gnm,
    Onnx,
    Litert,
    #[serde(alias = "llama-cpp")]
    LlamaServer,
    #[serde(alias = "llama-cpp-prism")]
    LlamaServerPrism,
    #[serde(alias = "sd-cpp")]
    SdServer,
    AudioCpp,
    NemoSpeech,
    Crispasr,
    SherpaOnnx,
    WhisperCpp,
    Encoder,
    Keyhole,
    Needle,
    Woof,
}

impl EngineKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            EngineKind::Basalt => "basalt",
            EngineKind::SpeechCpp => "speech-cpp",
            EngineKind::TrellisCpp => "trellis-cpp",
            EngineKind::Gnm => "gnm",
            EngineKind::Onnx => "onnx",
            EngineKind::Litert => "litert",
            EngineKind::LlamaServer => "llama-server",
            EngineKind::LlamaServerPrism => "llama-server-prism",
            EngineKind::SdServer => "sd-server",
            EngineKind::AudioCpp => "audio-cpp",
            EngineKind::NemoSpeech => "nemo-speech",
            EngineKind::Crispasr => "crispasr",
            EngineKind::SherpaOnnx => "sherpa-onnx",
            EngineKind::WhisperCpp => "whisper-cpp",
            EngineKind::Encoder => "encoder",
            EngineKind::Keyhole => "keyhole",
            EngineKind::Needle => "needle",
            EngineKind::Woof => "woof",
        }
    }
}

impl std::fmt::Display for EngineKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(crate::engine_inventory::display_name(self.as_str()))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineConfig {
    pub supported: Vec<EngineKind>,
    pub preferred: Option<EngineKind>,
}

impl Serialize for EngineConfig {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.validate("engine").map_err(serde::ser::Error::custom)?;
        self.plan().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for EngineConfig {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Legacy {
            supported: Vec<EngineKind>,
            #[serde(default)]
            preferred: Option<EngineKind>,
        }
        let raw = serde_json::Value::deserialize(deserializer)?;
        let config = if raw.is_array() {
            Self {
                supported: serde_json::from_value(raw).map_err(serde::de::Error::custom)?,
                preferred: None,
            }
        } else {
            let value: Legacy = serde_json::from_value(raw).map_err(serde::de::Error::custom)?;
            Self {
                supported: value.supported,
                preferred: value.preferred,
            }
        };
        config
            .validate("engine")
            .map_err(serde::de::Error::custom)?;
        Ok(config)
    }
}

impl EngineConfig {
    pub fn validate(&self, model_id: &str) -> Result<()> {
        if self.supported.is_empty() {
            anyhow::bail!("Model '{model_id}': engine.supported must list at least one engine");
        }
        for (i, kind) in self.supported.iter().enumerate() {
            if self.supported[..i].contains(kind) {
                anyhow::bail!("Model '{model_id}': engine.supported lists '{kind}' twice");
            }
        }
        if let Some(pref) = self.preferred {
            if !self.supported.contains(&pref) {
                anyhow::bail!(
                    "Model '{model_id}': engine.preferred '{pref}' is not in engine.supported"
                );
            }
        }
        Ok(())
    }

    pub fn plan(&self) -> Vec<EngineKind> {
        let first = self.preferred.unwrap_or(self.supported[0]);
        std::iter::once(first)
            .chain(self.supported.iter().copied().filter(|k| *k != first))
            .collect()
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SamplingConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
}

impl SamplingConfig {
    pub fn over(&self, defaults: &SamplingConfig) -> SamplingConfig {
        SamplingConfig {
            temperature: self.temperature.or(defaults.temperature),
            top_p: self.top_p.or(defaults.top_p),
            top_k: self.top_k.or(defaults.top_k),
            min_p: self.min_p.or(defaults.min_p),
            max_tokens: self.max_tokens.or(defaults.max_tokens),
            reasoning_effort: self
                .reasoning_effort
                .clone()
                .or_else(|| defaults.reasoning_effort.clone()),
        }
    }

    pub fn validate(&self, model_id: &str) -> Result<()> {
        let bad = |what: &str| anyhow::bail!("Model '{model_id}': invalid sampling.{what}");
        if self.temperature.is_some_and(|t| !(0.0..=5.0).contains(&t)) {
            return bad("temperature (expected 0.0 to 5.0)");
        }
        if self.top_p.is_some_and(|p| !(p > 0.0 && p <= 1.0)) {
            return bad("top_p (expected greater than 0 and at most 1)");
        }
        if self.min_p.is_some_and(|p| !(0.0..=1.0).contains(&p)) {
            return bad("min_p (expected 0.0 to 1.0)");
        }
        if self.max_tokens == Some(0) {
            return bad("max_tokens (must be at least 1)");
        }
        if let Some(ref effort) = self.reasoning_effort {
            let valid = ["none", "low", "medium", "high", "xhigh", "disabled", "off"];
            if !valid.contains(&effort.to_lowercase().as_str()) {
                return bad("reasoning_effort (expected one of: none, low, medium, high, xhigh)");
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RuntimeConfig {
    pub context_length: i64,
    pub gpu_layers: u32,
    pub extra_args: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LoraConfig {
    pub name: String,
    pub path: String,
    #[serde(default = "default_lora_scale")]
    pub scale: f32,
}

fn default_lora_scale() -> f32 {
    1.0
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImageReferenceVerification {
    pub engine: EngineKind,
    pub version: String,
    pub counts: Vec<u8>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub masked_counts: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LlamaBackend {
    Vulkan,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    pub id: String,
    pub name: String,
    pub provider: ProviderType,
    pub modality: Modality,
    pub model_path: String,
    pub upstream_model: Option<String>,
    pub api_key: Option<String>,
    pub base_url: Option<String>,
    pub rate_limit: Option<RateLimitConfig>,
    pub llama_backend: Option<LlamaBackend>,
    pub mmproj_path: Option<String>,
    pub mtp_path: Option<String>,
    pub vae_path: Option<String>,
    pub text_encoder_path: Option<String>,
    pub tokenizer_path: Option<String>,
    pub llm_vision_path: Option<String>,
    pub embeddings_connectors_path: Option<String>,
    pub audio_vae_path: Option<String>,
    /// ONNX: how to preprocess and read a catalog-declared model (`extra.onnx_recipe`).
    pub onnx_recipe: Option<serde_json::Value>,
    pub default_steps: Option<u32>,
    pub default_cfg_scale: Option<f32>,
    pub default_sample_method: Option<String>,
    pub default_image_size: Option<(u32, u32)>,
    pub description: String,
    pub bits_per_weight: Option<f64>,
    pub total_params: Option<u64>,
    pub max_context_length: Option<u32>,
    pub max_resolution: Option<String>,
    /// Pinned SHA-256 of the main weights file (`extra.sha256`), checked before every first load.
    pub sha256: Option<String>,
    /// Pinned byte size of the main weights file (`extra.size_bytes`).
    pub size_bytes: Option<u64>,
    pub mtp_heads: Option<u32>,
    pub capabilities: Option<Vec<String>>,
    pub tasks: Vec<String>,
    pub audio_operations: crate::audio_operations::AudioOperations,
    pub tool_call_support: Option<crate::audio_operations::OperationSupport>,
    pub structured_output_support: Option<crate::audio_operations::OperationSupport>,
    pub image_reference_checks: Vec<ImageReferenceVerification>,
    pub sampling: Option<SamplingConfig>,
    pub engine: Option<EngineConfig>,
    pub lora: Vec<LoraConfig>,
    pub runtime: Option<RuntimeConfig>,
    pub aliases: Vec<String>,
    pub roles: Vec<String>,
    pub benchmarks: Option<crate::schema::BenchmarkMetrics>,
}

impl ModelConfig {
    pub fn image_reference_limit(&self, engine: Option<EngineKind>, masked: bool) -> usize {
        let Some(engine) = engine else { return 2 };
        if !self.is_local()
            || !Path::new(&self.model_path).is_file()
            || self
                .text_encoder_path
                .as_deref()
                .is_some_and(|path| !Path::new(path).exists())
            || self
                .vae_path
                .as_deref()
                .is_some_and(|path| !Path::new(path).exists())
        {
            return 2;
        }
        let mut limit = 2;
        while limit < 10
            && self.image_reference_checks.iter().any(|check| {
                check.engine == engine
                    && if masked {
                        &check.masked_counts
                    } else {
                        &check.counts
                    }
                    .contains(&((limit + 1) as u8))
            })
        {
            limit += 1;
        }
        limit
    }

    pub fn validate_image_reference_checks(&self) -> anyhow::Result<()> {
        for check in &self.image_reference_checks {
            anyhow::ensure!(
                self.is_local()
                    && check.engine == EngineKind::SdServer
                    && self.engine_plan().contains(&check.engine)
                    && !check.version.trim().is_empty()
                    && self.tasks.iter().any(|t| t == "text-image-to-image"),
                "Model '{}': invalid image reference engine verification",
                self.id
            );
            anyhow::ensure!(
                !check.counts.is_empty()
                    && check
                        .counts
                        .iter()
                        .chain(&check.masked_counts)
                        .all(|n| (3..=10).contains(n)),
                "Model '{}': image reference verification counts must be from 3 to 10",
                self.id
            );
            anyhow::ensure!(
                check.masked_counts.iter().all(|n| check.counts.contains(n)),
                "Model '{}': masked image checks require matching unmasked checks",
                self.id
            );
        }
        Ok(())
    }
    pub fn is_local(&self) -> bool {
        self.provider == ProviderType::Local
    }

    pub fn locality(&self) -> &'static str {
        if self.is_local() { "local" } else { "cloud" }
    }

    pub fn modalities_in(&self) -> Vec<String> {
        self.task_modalities(true)
    }

    pub fn modalities_out(&self) -> Vec<String> {
        self.task_modalities(false)
    }

    fn task_modalities(&self, input: bool) -> Vec<String> {
        let mut result = Vec::new();
        for task in &self.tasks {
            if let Some((inputs, outputs)) = task.split_once("-to-") {
                for value in if input { inputs } else { outputs }.split('-') {
                    if !result.iter().any(|item| item == value) {
                        result.push(value.to_owned());
                    }
                }
            }
        }
        result
    }

    pub fn supports_tool_calls(&self) -> bool {
        self.supports_tool_calls_with_engine(None)
    }

    pub fn supports_tool_calls_with_engine(&self, engine: Option<EngineKind>) -> bool {
        if let Some(support) = &self.tool_call_support {
            let engine = engine.or_else(|| self.engine_plan().first().copied());
            return support.status == crate::audio_operations::SupportStatus::Supported
                && self.is_local()
                && std::path::Path::new(&self.model_path).is_file()
                && self.tasks.iter().any(|task| task == "text-to-text")
                && engine.is_some_and(|engine| {
                    support.verified_with.iter().any(|v| v.engine == engine)
                });
        }
        self.capabilities
            .as_ref()
            .map(|caps| {
                caps.iter().any(|c| {
                    c.eq_ignore_ascii_case("tool call")
                        || c.eq_ignore_ascii_case("tool_calls")
                        || c.eq_ignore_ascii_case("tools")
                })
            })
            .unwrap_or(false)
    }

    pub fn validate_tool_call_support(&self) -> anyhow::Result<()> {
        use crate::audio_operations::SupportStatus;
        let Some(support) = &self.tool_call_support else {
            return Ok(());
        };
        let legacy = self.capabilities.as_ref().is_some_and(|caps| {
            caps.iter().any(|c| {
                c.eq_ignore_ascii_case("tool call")
                    || c.eq_ignore_ascii_case("tool_calls")
                    || c.eq_ignore_ascii_case("tools")
            })
        });
        anyhow::ensure!(
            !(legacy && support.status != SupportStatus::Supported),
            "Model '{}': tool call metadata conflicts with legacy capabilities",
            self.id
        );
        anyhow::ensure!(
            support.status != SupportStatus::Supported || !support.verified_with.is_empty(),
            "Model '{}': tool calls need live engine verification",
            self.id
        );
        anyhow::ensure!(
            support.status == SupportStatus::Supported || support.verified_with.is_empty(),
            "Model '{}': only supported tool calls may have successful checks",
            self.id
        );
        anyhow::ensure!(
            support.status != SupportStatus::Unsupported
                || support
                    .reason
                    .as_deref()
                    .is_some_and(|s| !s.trim().is_empty()),
            "Model '{}': unsupported tool calls need a reason",
            self.id
        );
        for check in &support.verified_with {
            anyhow::ensure!(
                self.is_local()
                    && !check.version.trim().is_empty()
                    && self.engine_plan().contains(&check.engine)
                    && matches!(
                        check.engine,
                        EngineKind::LlamaServer | EngineKind::LlamaServerPrism | EngineKind::Basalt
                    ),
                "Model '{}': invalid tool call engine verification",
                self.id
            );
        }
        Ok(())
    }

    pub fn thinking_control(&self) -> &'static str {
        if let Some(profile) = self.reasoning_profile(None) {
            return profile.control();
        }
        let name_lower = self.name.to_lowercase();
        let id_lower = self.id.to_lowercase();
        if id_lower.contains("qwen")
            || name_lower.contains("qwen")
            || id_lower.contains("deepseek")
            || name_lower.contains("deepseek")
            || id_lower.contains("gemma")
            || name_lower.contains("gemma")
            || id_lower.contains("thinking")
            || name_lower.contains("thinking")
            || id_lower.contains("reasoning")
            || name_lower.contains("reasoning")
        {
            "thinking"
        } else if self.is_local() {
            "chat_template_kwargs"
        } else {
            "reasoning_effort"
        }
    }

    pub fn quantization(&self) -> Option<String> {
        let path_or_id = format!("{} {}", self.model_path, self.id);
        let path_upper = path_or_id.to_uppercase();
        for q in &[
            "Q4_K_M", "Q4_K_S", "Q4_0", "Q4_1", "Q5_K_M", "Q5_K_S", "Q5_0", "Q5_1", "Q8_0", "Q8_K",
            "IQ4_XS", "IQ4_NL", "IQ3_M", "IQ3_S", "IQ2_XS", "IQ2_XXS", "BF16", "FP16", "F16",
            "FP32", "F32",
        ] {
            if path_upper.contains(q) {
                return Some(q.to_string());
            }
        }
        if let Some(bpw) = self.bits_per_weight {
            return Some(format!("{:.1}bpw", bpw));
        }
        None
    }

    pub fn vram_mb_estimate(&self) -> Option<u64> {
        if !self.is_local() {
            return None;
        }
        let plan = crate::inference::budget::calculate_budget(self, &ServerConfig::default());
        Some(plan.total_estimated_vram_bytes() / (1024 * 1024))
    }

    pub fn validate(&self) -> Result<()> {
        if self.id.trim().is_empty() {
            anyhow::bail!("Model '{}' has empty id", self.name);
        }

        if let Some(sampling) = &self.sampling {
            sampling.validate(&self.id)?;
            if let (Some(profile), Some(effort)) =
                (self.reasoning_profile(None), &sampling.reasoning_effort)
            {
                profile
                    .resolve(effort)
                    .map_err(|e| anyhow::anyhow!("Model '{}': {e}", self.id))?;
            }
        }
        if let Some(engine) = &self.engine {
            engine.validate(&self.id)?;
        }

        if self.is_local() {
            if self.model_path.trim().is_empty() {
                anyhow::bail!(
                    "Local model '{}' must specify a valid 'model_path'",
                    self.id
                );
            }
        } else {
            if self
                .upstream_model
                .as_deref()
                .unwrap_or("")
                .trim()
                .is_empty()
            {
                anyhow::bail!(
                    "Remote model '{}' (provider: {:?}) must specify 'upstream_model'",
                    self.id,
                    self.provider
                );
            }
            if self.api_key.as_deref().unwrap_or("").trim().is_empty() {
                anyhow::bail!(
                    "Remote model '{}' (provider: {:?}) must provide an 'api_key'",
                    self.id,
                    self.provider
                );
            }
        }
        Ok(())
    }

    pub fn engine_plan(&self) -> Vec<EngineKind> {
        self.engine
            .as_ref()
            .map(EngineConfig::plan)
            .unwrap_or_default()
    }

    pub fn is_vision(&self) -> bool {
        if !self.tasks.is_empty() {
            return self.modalities_in().iter().any(|v| v == "image");
        }
        self.modality == Modality::VisionText
            || self.modality == Modality::Omni
            || (self.modality == Modality::Decision
                && self
                    .capabilities
                    .as_ref()
                    .map(|caps| caps.iter().any(|c| c.eq_ignore_ascii_case("vision")))
                    .unwrap_or(false))
    }

    pub fn missing_projector(&self) -> bool {
        let llama = matches!(
            self.engine_plan().first(),
            Some(EngineKind::LlamaServer | EngineKind::LlamaServerPrism)
        );
        llama
            && !self
                .mmproj_path
                .as_deref()
                .is_some_and(|p| !p.trim().is_empty() && Path::new(p).exists())
    }

    pub fn supports_audio(&self) -> bool {
        if !self.tasks.is_empty() {
            return self.modalities_in().iter().any(|v| v == "audio");
        }
        self.modality == Modality::Omni
            || self.modality == Modality::SpeechToText
            || self.modality == Modality::SpeechAnalysis
            || self.modality == Modality::SpeechToSpeech
            || self
                .capabilities
                .as_ref()
                .map(|caps| {
                    caps.iter().any(|c| {
                        let lc = c.to_ascii_lowercase();
                        lc == "audio"
                            || lc == "speech"
                            || lc == "speech-to-text"
                            || lc == "audio-input"
                            || lc == "omni"
                            || lc == "multimodal"
                    })
                })
                .unwrap_or(false)
    }

    pub fn is_omni(&self) -> bool {
        if !self.tasks.is_empty() {
            let inputs = self.modalities_in();
            return ["text", "image", "audio", "video"]
                .iter()
                .all(|kind| inputs.iter().any(|v| v == kind));
        }
        self.modality == Modality::Omni
            || self
                .capabilities
                .as_ref()
                .map(|caps| {
                    caps.iter().any(|c| {
                        let lc = c.to_ascii_lowercase();
                        lc == "omni" || lc == "multimodal"
                    })
                })
                .unwrap_or(false)
    }

    pub fn is_decision(&self) -> bool {
        if !self.tasks.is_empty() {
            return self.modalities_out().iter().any(|v| v == "decision");
        }
        self.modality == Modality::Decision
    }

    pub fn effective_sampling(&self, request: &SamplingConfig) -> SamplingConfig {
        match &self.sampling {
            Some(defaults) => request.over(defaults),
            None => request.clone(),
        }
    }

    pub fn mtp_heads(&self) -> Option<u32> {
        self.mtp_heads
    }

    pub fn has_mtp(&self) -> bool {
        if self.mtp_path.as_ref().is_some_and(|p| !p.trim().is_empty()) {
            return true;
        }
        self.mtp_heads().is_some_and(|h| h > 0)
    }

    pub fn resolved_capabilities(&self) -> Vec<String> {
        self.resolved_capabilities_with_engine(self.engine_plan().first().copied())
    }

    pub fn resolved_capabilities_with_engine(&self, engine: Option<EngineKind>) -> Vec<String> {
        let mut caps = self.base_capabilities();
        if self.structured_output_support.is_some() {
            caps.retain(|c| !Self::is_structured_capability(c));
            if self.supports_structured_output_with_engine(engine) {
                caps.push("Structured Output".into());
            }
        }
        caps
    }

    fn base_capabilities(&self) -> Vec<String> {
        if !self.tasks.is_empty() {
            let redundant = [
                "chat",
                "vision",
                "audio",
                "video",
                "omni",
                "text-to-image",
                "image-to-image",
                "text-to-speech",
                "speech-to-text",
                "text embeddings",
                "embeddings",
                "decision",
                "system1",
            ];
            let mut caps: Vec<String> = self
                .capabilities
                .clone()
                .unwrap_or_default()
                .into_iter()
                .filter(|cap| !redundant.contains(&cap.to_ascii_lowercase().as_str()))
                .collect();
            for task in &self.tasks {
                if !caps.contains(task) {
                    caps.push(task.clone());
                }
            }
            if self.has_mtp() && !caps.iter().any(|v| v.eq_ignore_ascii_case("mtp")) {
                caps.push("MTP".into());
            }
            return caps;
        }
        if let Some(ref caps) = self.capabilities {
            if !caps.is_empty() {
                return caps.clone();
            }
        }
        let mut caps = Vec::new();
        if self.is_vision() {
            caps.push("Vision".to_string());
        }
        if self.is_omni() {
            if !caps.iter().any(|c| c.eq_ignore_ascii_case("audio")) {
                caps.push("Audio".to_string());
            }
            if !caps.iter().any(|c| c.eq_ignore_ascii_case("video")) {
                caps.push("Video".to_string());
            }
            if !caps.iter().any(|c| c.eq_ignore_ascii_case("omni")) {
                caps.push("Omni".to_string());
            }
        }
        if self.has_mtp() && !caps.iter().any(|c| c.eq_ignore_ascii_case("mtp")) {
            caps.push("MTP".to_string());
        }
        if self.modality == Modality::ImageGeneration
            && !caps.iter().any(|c| c.eq_ignore_ascii_case("text-to-image"))
        {
            caps.push("Text-to-Image".to_string());
        }
        if self.modality == Modality::SpeechToText
            && !caps
                .iter()
                .any(|c| c.eq_ignore_ascii_case("speech-to-text") || c.eq_ignore_ascii_case("asr"))
        {
            caps.push("Speech-to-Text".to_string());
        }
        if self.modality == Modality::TextToSpeech
            && !caps
                .iter()
                .any(|c| c.eq_ignore_ascii_case("text-to-speech") || c.eq_ignore_ascii_case("tts"))
        {
            caps.push("Text-to-Speech".to_string());
        }
        if self.modality == Modality::Embedding
            && !caps.iter().any(|c| c.eq_ignore_ascii_case("embeddings"))
        {
            caps.push("Embeddings".to_string());
        }
        if self.modality == Modality::Moderation
            && !caps.iter().any(|c| c.eq_ignore_ascii_case("moderations"))
        {
            caps.push("Moderations".to_string());
        }
        if self.modality == Modality::Nlu && !caps.iter().any(|c| c.eq_ignore_ascii_case("nlu")) {
            caps.push("NLU".to_string());
        }
        if self.modality == Modality::Ocr && !caps.iter().any(|c| c.eq_ignore_ascii_case("ocr")) {
            caps.push("OCR".to_string());
        }
        if self.modality == Modality::SpeechToSpeech
            && !caps
                .iter()
                .any(|c| c.eq_ignore_ascii_case("speech-to-speech"))
        {
            caps.push("Speech-to-Speech".to_string());
        }
        if self.modality == Modality::ObjectDetection
            && !caps
                .iter()
                .any(|c| c.eq_ignore_ascii_case("object-detection"))
        {
            caps.push("Object Detection".to_string());
        }
        if self.modality == Modality::ImageEmbedding
            && !caps
                .iter()
                .any(|c| c.eq_ignore_ascii_case("image-embeddings"))
        {
            caps.push("Image Embeddings".to_string());
        }
        if self.modality == Modality::ImageRestoration
            && !caps
                .iter()
                .any(|c| c.eq_ignore_ascii_case("image-restoration"))
        {
            caps.push("Image Restoration".to_string());
        }
        if self.modality == Modality::ImageUpscale
            && !caps.iter().any(|c| c.eq_ignore_ascii_case("image-upscale"))
        {
            caps.push("Image Upscale".to_string());
        }
        if self.modality == Modality::ImageStyleTransfer
            && !caps
                .iter()
                .any(|c| c.eq_ignore_ascii_case("style-transfer"))
        {
            caps.push("Style Transfer".to_string());
        }
        caps
    }

    pub fn supports_structured_output(&self) -> bool {
        self.supports_structured_output_with_engine(self.engine_plan().first().copied())
    }

    fn is_structured_capability(c: &str) -> bool {
        c.eq_ignore_ascii_case("Structured Output")
            || c.eq_ignore_ascii_case("Structured JSON")
            || c.eq_ignore_ascii_case("Structured Output Mode")
            || c.eq_ignore_ascii_case("Structured Extraction")
    }

    pub fn supports_structured_output_with_engine(&self, engine: Option<EngineKind>) -> bool {
        if let Some(support) = &self.structured_output_support {
            return support.status == crate::audio_operations::SupportStatus::Supported
                && self.is_local()
                && std::path::Path::new(&self.model_path).is_file()
                && self.tasks.iter().any(|task| task == "text-to-text")
                && engine.is_some_and(|engine| {
                    support.verified_with.iter().any(|v| v.engine == engine)
                });
        }
        self.base_capabilities()
            .iter()
            .any(|c| Self::is_structured_capability(c))
    }

    pub fn validate_structured_output_support(&self) -> anyhow::Result<()> {
        use crate::audio_operations::SupportStatus;
        let Some(support) = &self.structured_output_support else {
            return Ok(());
        };
        let legacy = self
            .capabilities
            .as_ref()
            .is_some_and(|caps| caps.iter().any(|c| Self::is_structured_capability(c)));
        anyhow::ensure!(
            !(legacy && support.status != SupportStatus::Supported),
            "Model '{}': structured output metadata conflicts with legacy capabilities",
            self.id
        );
        anyhow::ensure!(
            support.status != SupportStatus::Supported || !support.verified_with.is_empty(),
            "Model '{}': structured output needs live engine verification",
            self.id
        );
        anyhow::ensure!(
            support.status == SupportStatus::Supported || support.verified_with.is_empty(),
            "Model '{}': only supported structured output may have successful checks",
            self.id
        );
        anyhow::ensure!(
            support.status != SupportStatus::Unsupported
                || support
                    .reason
                    .as_deref()
                    .is_some_and(|s| !s.trim().is_empty()),
            "Model '{}': unsupported structured output needs a reason",
            self.id
        );
        for check in &support.verified_with {
            anyhow::ensure!(
                self.is_local()
                    && !check.version.trim().is_empty()
                    && self.engine_plan().contains(&check.engine)
                    && matches!(
                        check.engine,
                        EngineKind::LlamaServer | EngineKind::LlamaServerPrism | EngineKind::Basalt
                    ),
                "Model '{}': invalid structured output engine verification",
                self.id
            );
        }
        Ok(())
    }

    pub(crate) fn parse_image_size(size: &str) -> Option<(u32, u32)> {
        let parse = |part: &str| {
            part.bytes()
                .all(|byte| byte.is_ascii_digit())
                .then(|| part.parse::<u32>().ok())
                .flatten()
        };
        let mut parts = size.split(['x', 'X', '×', '*']).map(str::trim);
        let width = parse(parts.next()?)?;
        let height = parse(parts.next()?)?;
        (parts.next().is_none() && (64..=4096).contains(&width) && (64..=4096).contains(&height))
            .then_some((width, height))
    }

    pub fn max_dimensions(&self) -> (u32, u32) {
        if let Some(ref res_str) = self.max_resolution {
            let clean = res_str.split('(').next().unwrap_or(res_str).trim();
            let parts: Vec<&str> = if clean.contains('×') {
                clean.split('×').collect()
            } else if clean.contains('x') {
                clean.split('x').collect()
            } else if clean.contains('*') {
                clean.split('*').collect()
            } else {
                Vec::new()
            };
            if parts.len() == 2 {
                if let (Ok(w), Ok(h)) = (
                    parts[0].trim().parse::<u32>(),
                    parts[1].trim().parse::<u32>(),
                ) {
                    return (w, h);
                }
            }
        }
        (2048, 2048)
    }

    pub fn effective_context_limit(&self) -> u32 {
        self.configured_context_length()
            .or(self.max_context_length)
            .unwrap_or(8192)
    }

    pub(crate) fn configured_context_length(&self) -> Option<u32> {
        self.runtime
            .as_ref()
            .and_then(|runtime| u32::try_from(runtime.context_length).ok())
            .filter(|&tokens| tokens > 0)
    }
    pub(crate) fn uses_llama_context(&self) -> bool {
        self.engine_plan()
            .iter()
            .any(|kind| matches!(kind, EngineKind::LlamaServer | EngineKind::LlamaServerPrism))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::ModelEntry;

    #[test]
    fn listen_address_prefers_command_line_then_environment_then_config() {
        let file = ListenAddress {
            host: "file".into(),
            port: 1,
        };
        let env = |name: &str| match name {
            "RUNE_MASTER_HOST" => Some("env".to_owned()),
            "RUNE_MASTER_PORT" => Some(" 2 ".to_owned()),
            "RUNE_WORKER_PORT" => Some(String::new()),
            _ => None,
        };
        let master = |host, port| Role::Master.resolve(host, port, file.clone(), env).unwrap();
        assert_eq!(
            (master(None, None).host.as_str(), master(None, None).port),
            ("env", 2)
        );
        let flags = master(Some("flag"), Some(3));
        assert_eq!((flags.host.as_str(), flags.port), ("flag", 3));
        assert_eq!(
            Role::Worker.resolve(None, None, file.clone(), env).unwrap(),
            file
        );
        let error = Role::Master
            .resolve(None, None, file.clone(), |_| Some("http".into()))
            .unwrap_err();
        assert!(error.to_string().contains("RUNE_MASTER_PORT"));
    }

    #[test]
    fn local_context_is_the_exact_configured_value() {
        for (configured, advertised) in [(65536, 8192), (8192, 65536)] {
            let entry = serde_json::from_value::<ModelEntry>(serde_json::json!({
                "id": "context-test",
                "name": "Context test",
                "tasks": ["text-to-text"],
                "engine": ["llama-server"],
                "local": {"path": "fixture.gguf", "context_length": configured},
                "max_context_length": advertised
            }))
            .unwrap();
            let model = ModelConfig::try_from(entry).unwrap();
            assert_eq!(model.effective_context_limit(), configured);
            let plan = crate::inference::budget::calculate_budget_for_load(&model, None);
            assert_eq!(plan.n_ctx, configured);
        }
    }

    #[test]
    fn server_file_round_trips_its_bundled_policy() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("config/server.json");
        let server_file: crate::schema::ServerFile =
            serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        assert_eq!(server_file.bundled_defaults.as_ref(), Some(raw_defaults()));
        assert_ne!(defaults().listen.master, defaults().listen.worker);
        let encoded = serde_json::to_value(server_file).unwrap();
        assert_eq!(&encoded["bundled_defaults"], raw_defaults());
        assert_eq!(
            Some(u64::from(defaults().server.port)),
            raw_defaults()["server"]["port"].as_u64()
        );
    }

    fn try_model(json: &str) -> Result<ModelConfig> {
        ModelConfig::try_from(serde_json::from_str::<ModelEntry>(json)?)
    }

    fn local(more: &str) -> Result<ModelConfig> {
        try_model(&format!(
            r#"{{"id":"m","name":"M","modality":"Text",
                "engine":{{"supported":["llama-server"]}},
                "local":{{"path":"m.gguf"}}{more}}}"#
        ))
    }

    fn err(r: Result<ModelConfig>) -> String {
        format!("{:#}", r.unwrap_err())
    }

    #[test]
    fn request_overrides_config_which_overrides_nothing() {
        let m =
            local(r#","sampling":{"temperature":0.2,"top_p":0.9,"top_k":20,"max_tokens":2048}"#)
                .unwrap();
        let eff = m.effective_sampling(&SamplingConfig {
            temperature: Some(1.1),
            ..Default::default()
        });
        assert_eq!(eff.temperature, Some(1.1), "request wins");
        assert_eq!(eff.top_p, Some(0.9), "config fills the gap");
        assert_eq!(
            (eff.top_k, eff.max_tokens, eff.min_p),
            (Some(20), Some(2048), None)
        );

        let bare = local("").unwrap();
        assert!(
            bare.sampling.is_none(),
            "an empty sampling block means no defaults"
        );
        assert_eq!(
            bare.effective_sampling(&SamplingConfig::default()),
            SamplingConfig::default()
        );
    }

    #[test]
    fn nonsense_sampling_values_are_rejected_at_load() {
        for bad in [
            r#"{"temperature":-1.0}"#,
            r#"{"top_p":0.0}"#,
            r#"{"top_p":1.5}"#,
            r#"{"min_p":2.0}"#,
            r#"{"max_tokens":0}"#,
        ] {
            assert!(local(&format!(r#","sampling":{bad}"#)).is_err(), "{bad}");
        }
        assert!(local(r#","sampling":{"temperature":0.0,"top_p":1.0}"#).is_ok());
    }

    #[test]
    fn engine_object_orders_the_fallbacks() {
        let m = try_model(
            r#"{"id":"p","name":"n","modality":"SpeechToText","local":{"path":"m"},
                "engine":{"supported":["crispasr","nemo-speech","audio-cpp"],"preferred":"nemo-speech"}}"#,
        )
        .unwrap();
        assert_eq!(
            m.engine_plan(),
            vec![
                EngineKind::NemoSpeech,
                EngineKind::Crispasr,
                EngineKind::AudioCpp
            ],
            "preferred first, then the rest in listed order"
        );
        let no_pref = try_model(
            r#"{"id":"m","name":"n","modality":"Text","local":{"path":"m"},
                "engine":{"supported":["llama-cpp-prism","llama-server"]}}"#,
        )
        .unwrap();
        assert_eq!(
            no_pref.engine_plan()[0],
            EngineKind::LlamaServerPrism,
            "defaults to first supported"
        );
    }

    #[test]
    fn invalid_engine_objects_are_rejected_at_load() {
        let bad = |engine: &str| {
            err(try_model(&format!(
                r#"{{"id":"m","name":"n","modality":"Text","local":{{"path":"m"}},"engine":{engine}}}"#
            )))
        };
        assert!(bad(r#"{"supported":[]}"#).contains("at least one"));
        assert!(bad(r#"{"supported":["crispasr","crispasr"]}"#).contains("twice"));
        assert!(
            bad(r#"{"supported":["crispasr"],"preferred":"nemo-speech"}"#)
                .contains("not in engine.supported")
        );
        let unknown = bad(r#"{"supported":["fast-engine"]}"#);
        assert!(
            unknown.contains("fast-engine") && unknown.contains("llama-server"),
            "{unknown}"
        );
    }

    #[test]
    fn local_models_must_name_their_engine() {
        let e = err(try_model(
            r#"{"id":"m","name":"n","modality":"Text","local":{"path":"m"}}"#,
        ));
        assert!(e.contains("'engine' is required"), "{e}");
    }

    const REMOTE: &str = r#""remote":{"provider":"google","upstream_model":"x","api_key":"k"}"#;

    #[test]
    fn exactly_one_of_local_or_remote() {
        let both = err(try_model(&format!(
            r#"{{"id":"m","name":"n","modality":"Text","engine":{{"supported":["llama-server"]}},"local":{{"path":"p"}},{REMOTE}}}"#
        )));
        assert!(both.contains("not both"), "{both}");
        let neither = err(try_model(r#"{"id":"m","name":"n","modality":"Text"}"#));
        assert!(neither.contains("needs a 'local' block"), "{neither}");
    }

    #[test]
    fn cloud_models_take_no_engine_and_no_extra() {
        let ok = try_model(&format!(
            r#"{{"id":"g","name":"n","modality":"Text",{REMOTE}}}"#
        ))
        .unwrap();
        assert!(!ok.is_local() && ok.engine.is_none() && ok.engine_plan().is_empty());
        let with_engine = err(try_model(&format!(
            r#"{{"id":"g","name":"n","modality":"Text","engine":{{"supported":["encoder"]}},{REMOTE}}}"#
        )));
        assert!(
            with_engine.contains("only applies to local"),
            "{with_engine}"
        );
        let with_extra = err(try_model(&format!(
            r#"{{"id":"g","name":"n","modality":"Text",{REMOTE},"extra":{{"mmproj_path":"x"}}}}"#
        )));
        assert!(
            with_extra.contains("not supported on cloud"),
            "{with_extra}"
        );
    }

    #[test]
    fn remote_blocks_reject_local_provider_and_blank_keys() {
        let e = err(try_model(
            r#"{"id":"g","name":"n","modality":"Text","remote":{"provider":"local","upstream_model":"x","api_key":"k"}}"#,
        ));
        assert!(e.contains("cannot be 'local'"), "{e}");
        let blank = err(try_model(
            r#"{"id":"g","name":"n","modality":"Text","remote":{"provider":"google","upstream_model":"x","api_key":" "}}"#,
        ));
        assert!(blank.contains("api_key"), "{blank}");
    }

    #[test]
    fn unknown_keys_are_errors_not_silently_ignored() {
        let top = err(local(r#","vison":true"#));
        assert!(top.contains("vison"), "{top}");
        let block = err(try_model(
            r#"{"id":"m","name":"n","modality":"Text","engine":{"supported":["encoder"]},"local":{"path":"p","gpu_layer":1}}"#,
        ));
        assert!(block.contains("gpu_layer"), "{block}");
    }

    #[test]
    fn extra_is_validated_against_the_models_engines() {
        let m = local(r#","extra":{"mmproj_path":"mm.gguf","mtp_heads":2}"#).unwrap();
        assert_eq!(
            (m.mmproj_path.as_deref(), m.mtp_heads()),
            (Some("mm.gguf"), Some(2))
        );

        let wrong_engine = err(local(r#","extra":{"vae_path":"v.safetensors"}"#));
        assert!(
            wrong_engine.contains("extra.vae_path") && wrong_engine.contains("mmproj_path"),
            "{wrong_engine}"
        );

        let sd = try_model(
            r#"{"id":"z","name":"n","modality":"ImageGeneration","engine":{"supported":["sd-server"]},
                "local":{"path":"z"},"extra":{"vae_path":"v","default_steps":8,
                "lora":[{"name":"a","path":"a.safetensors","scale":0.5}]}}"#,
        )
        .unwrap();
        assert_eq!(
            (sd.default_steps, sd.lora.len(), sd.lora[0].scale),
            (Some(8), 1, 0.5)
        );

        let none_allowed = err(try_model(
            r#"{"id":"w","name":"n","modality":"SpeechToText","engine":{"supported":["crispasr"]},
                "local":{"path":"w"},"extra":{"mmproj_path":"x"}}"#,
        ));
        assert!(
            none_allowed.contains("Allowed keys: none"),
            "{none_allowed}"
        );

        let bad_type = err(local(r#","extra":{"mtp_heads":"two"}"#));
        assert!(bad_type.contains("invalid extra"), "{bad_type}");

        assert_eq!(
            local(r#","extra":{"llama_backend":"vulkan"}"#)
                .unwrap()
                .llama_backend,
            Some(LlamaBackend::Vulkan)
        );
        assert!(local(r#","extra":{"llama_backend":"custom.exe"}"#).is_err());
    }

    #[test]
    fn local_block_defaults_are_explicit_and_sane() {
        let m = local("").unwrap();
        let rt = m.runtime.unwrap();
        assert_eq!((rt.context_length, rt.gpu_layers), (-1, 99));
        assert!(
            rt.extra_args.is_none(),
            "empty args are not passed to the engine"
        );
        let with_args = try_model(
            r#"{"id":"m","name":"n","modality":"Text","engine":{"supported":["llama-server"]},
                "local":{"path":"p","args":"-fa on","context_length":4096,"gpu_layers":0}}"#,
        )
        .unwrap();
        let rt = with_args.runtime.unwrap();
        assert_eq!(
            (rt.context_length, rt.gpu_layers, rt.extra_args.as_deref()),
            (4096, 0, Some("-fa on"))
        );
    }

    #[test]
    fn vision_comes_from_the_modality_only() {
        let v = try_model(
            r#"{"id":"v","name":"n","modality":"VisionText","engine":{"supported":["llama-server"]},"local":{"path":"p"}}"#,
        )
        .unwrap();
        assert!(v.is_vision() && v.resolved_capabilities().contains(&"Vision".to_string()));
        assert!(!local("").unwrap().is_vision());
    }

    fn registry(models: &[(&str, &str, &str)]) -> ModelRegistry {
        let mut r = ModelRegistry::new();
        for (id, name, modality) in models {
            r.models.push(
                try_model(&format!(
                    r#"{{"id":"{id}","name":"{name}","modality":"{modality}",
                        "engine":{{"supported":["encoder"]}},"local":{{"path":"p"}}}}"#
                ))
                .unwrap(),
            );
        }
        r
    }

    #[test]
    fn find_uses_ids_and_names_and_no_model_specific_shortcuts() {
        let r = registry(&[
            ("qwen-9b", "Qwen 9B", "Text"),
            ("bge-small", "BGE Small", "Embedding"),
            ("gemini-flash", "Gemini Flash", "Text"),
        ]);
        assert_eq!(r.find("qwen-9b").unwrap().id, "qwen-9b");
        assert_eq!(
            r.find("QWEN-9B").unwrap().id,
            "qwen-9b",
            "case-insensitive id"
        );
        assert_eq!(r.find("Qwen 9B").unwrap().id, "qwen-9b", "display name");
        assert!(r.find("claude-3-opus").is_none(), "no vendor shortcuts");
        assert!(r.find("gemini").is_none(), "partial names do not match");
        assert!(r.find("gpt-4o").is_none());
    }

    #[test]
    fn find_keeps_only_generic_modality_fallbacks_for_sdk_default_names() {
        let r = registry(&[
            ("a", "A", "Text"),
            ("emb", "E", "Embedding"),
            ("stt", "S", "SpeechToText"),
            ("tts", "T", "TextToSpeech"),
        ]);
        assert_eq!(r.find("text-embedding-3-small").unwrap().id, "emb");
        assert_eq!(r.find("whisper-1").unwrap().id, "stt");
        assert_eq!(r.find("tts-1").unwrap().id, "tts");
        assert!(
            r.find("moderation-latest").is_none(),
            "no model of that modality configured"
        );
    }

    #[test]
    fn omni_modality_capabilities_and_find_resolution() {
        let r = registry(&[("gemma-4-12b-it", "Gemma 4 12B IT", "Omni")]);
        let m = r.find("gemma-4-12b-it").expect("finds by exact id");
        assert!(m.is_omni());
        assert!(m.is_vision());
        assert!(m.supports_audio());
        let caps = m.resolved_capabilities();
        assert!(caps.contains(&"Vision".to_string()));
        assert!(caps.contains(&"Audio".to_string()));
        assert!(caps.contains(&"Video".to_string()));
        assert!(caps.contains(&"Omni".to_string()));

        assert_eq!(
            r.find("unsloth/gemma-4-12b-it-GGUF").unwrap().id,
            "gemma-4-12b-it"
        );
        assert_eq!(
            r.find("unsloth/gemma-4-12b-it").unwrap().id,
            "gemma-4-12b-it"
        );
        assert_eq!(r.find("gemma-4-12b-it-GGUF").unwrap().id, "gemma-4-12b-it");
    }

    #[test]
    fn rate_limit_blocks_reject_the_removed_seconds_key() {
        let e = err(try_model(
            r#"{"id":"g","name":"n","modality":"Text","remote":{"provider":"google","upstream_model":"x",
                "api_key":"k","rate_limit":{"retry_delay_seconds":2}}}"#,
        ));
        assert!(e.contains("retry_delay_seconds"), "{e}");
    }

    #[test]
    fn the_repo_config_loads() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("config");
        let server_path = dir.join("server.json");
        let catalog_path = dir.join("catalog.json");
        let reg = ModelRegistry::from_files_with_env(
            &server_path,
            &catalog_path,
            &[
                ("GEMINI_API_KEY".into(), "x".into()),
                ("OPENROUTER_API_KEY".into(), "x".into()),
            ],
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        assert!(
            reg.models
                .iter()
                .filter(|m| m.is_local())
                .all(|m| !m.engine_plan().is_empty())
        );
        let installed = "qwen3.5-4b-q4-k-m";
        assert_eq!(reg.find("qwen3.5-4b-q4").unwrap().id, installed);
        assert_eq!(reg.find(installed).unwrap().id, installed);
        let models = crate::model_registry::bundled().unwrap();
        assert_eq!(
            crate::model_registry::resolve_installable_model(&models, "qwen3.5-0.8b")
                .unwrap()
                .id,
            "qwen3.5-0.8b-bf16"
        );
    }
}
