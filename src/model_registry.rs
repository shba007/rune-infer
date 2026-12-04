use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashSet},
    io::{Read, Write},
    path::{Path, PathBuf},
};

pub use crate::inference::budget::{MachineSweetSpotVerdict, evaluate_machine_sweet_spot};

pub(crate) const WAKE_WORD_MEL_ROLE: &str = "mel_spectrogram";
pub(crate) const WAKE_WORD_EMBEDDING_ROLE: &str = "speech_embedding";

pub(crate) fn canonical_local_model_id(id: &str) -> &str {
    static ALIASES: std::sync::LazyLock<BTreeMap<String, String>> =
        std::sync::LazyLock::new(|| {
            let registry: serde_json::Value =
                serde_json::from_str(crate::registry_document::MODELS)
                    .expect("bundled model registry must be valid JSON");
            serde_json::from_value(registry["extensions"]["model_id_aliases"].clone())
                .expect("bundled model ID aliases must be a string map")
        });
    ALIASES
        .get(id)
        .or_else(|| ALIASES.get(&id.to_ascii_lowercase()))
        .map_or(id, String::as_str)
}

#[derive(Deserialize)]
struct RawRegistry {
    schema_version: u32,
    #[serde(default, deserialize_with = "deserialize_local_models")]
    local_models: Vec<serde_json::Value>,
}

fn deserialize_local_models<'de, D>(
    deserializer: D,
) -> std::result::Result<Vec<serde_json::Value>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = serde_json::Value::deserialize(deserializer)?;
    match value {
        serde_json::Value::Array(vec) => Ok(vec),
        serde_json::Value::Object(map) => {
            let mut entries: Vec<(usize, serde_json::Value)> = map
                .into_iter()
                .filter_map(|(k, v)| k.parse::<usize>().ok().map(|idx| (idx, v)))
                .collect();
            entries.sort_by_key(|(idx, _)| *idx);
            Ok(entries.into_iter().map(|(_, v)| v).collect())
        }
        _ => Ok(Vec::new()),
    }
}
#[derive(Clone, Debug, Deserialize, Serialize, Default, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ScoreRange {
    pub min: f64,
    pub max: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize, Default, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ThinkingEffortOption {
    pub effort: String,
    pub score: f64,
    #[serde(default)]
    pub index_name: Option<String>,
    #[serde(default)]
    pub tokens_per_second: Option<f64>,
    #[serde(default)]
    pub budget_tokens: Option<u32>,
}

#[derive(Clone, Debug, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct QuantizationOption {
    pub name: String,
    #[serde(default)]
    pub bits_per_weight: Option<f64>,
    #[serde(default)]
    pub size_bytes: Option<u64>,
    #[serde(default)]
    pub filename: Option<String>,
    #[serde(default)]
    pub url: Option<String>,
    #[serde(default)]
    pub sha256: Option<String>,
    #[serde(default)]
    pub recommended: Option<bool>,
    #[serde(default)]
    pub note: Option<String>,
    #[serde(default)]
    pub supported_thinking: Vec<ThinkingEffortOption>,
}

#[derive(Clone, Debug, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct ParamVariant {
    pub param_count: String,
    pub id: String,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub install_dir: Option<String>,
    #[serde(default)]
    pub params: Option<u64>,
    #[serde(default)]
    pub default_context: Option<u32>,
    #[serde(default)]
    pub quantizations: Vec<QuantizationOption>,
    #[serde(default)]
    pub score_range: Option<ScoreRange>,
    #[serde(default)]
    pub latest: Option<String>,
    #[serde(default)]
    pub versions: Option<BTreeMap<String, Version>>,
    #[serde(default)]
    pub catalog: Option<CatalogDefaults>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LocalModel {
    pub id: String,
    #[serde(default)]
    pub install_dir: Option<String>,
    pub name: String,
    pub description: String,
    #[serde(default)]
    pub release_date: Option<String>,
    pub license: String,
    pub source_url: String,
    pub engine: String,
    pub format: String,
    pub capabilities: Vec<String>,
    pub latest: String,
    pub versions: BTreeMap<String, Version>,
    #[serde(default)]
    pub catalog: Option<CatalogDefaults>,
    #[serde(default)]
    pub family: Option<String>,
    #[serde(default, alias = "param_variant")]
    pub param_count: Option<String>,
    #[serde(default)]
    pub quantizations: Vec<QuantizationOption>,
    #[serde(default)]
    pub variants: Vec<ParamVariant>,
    #[serde(default)]
    pub hardware_mode: Option<String>,
    #[serde(default)]
    pub score_range: Option<ScoreRange>,
    #[serde(skip)]
    pub unsupported: Option<String>,
}

impl LocalModel {
    pub fn family_name(&self) -> String {
        if let Some(f) = &self.family {
            return f.clone();
        }
        let id = self.id.to_ascii_lowercase();
        if id.starts_with("qwen3.5") {
            "Qwen 3.5".into()
        } else if id.starts_with("qwen3.8") || id.contains("qwen3.8") {
            "Qwen 3.8".into()
        } else if id.starts_with("qwen-image") {
            "Qwen Image".into()
        } else if id.starts_with("holo") {
            "Holo".into()
        } else if canonical_local_model_id(&id).starts_with("minimax") {
            "MiniMax H3".into()
        } else if id.starts_with("fish-audio") {
            "Fish Audio S2".into()
        } else if id.starts_with("gemma") {
            "Gemma".into()
        } else if id.starts_with("bison") {
            "Base Labs Bison".into()
        } else if id.starts_with("lfm") || id.starts_with("liquid") || id == "d1-3b" {
            "Liquid AI".into()
        } else if id.starts_with("yolo") {
            "YOLO 26".into()
        } else if id.contains("whisper") {
            "Whisper".into()
        } else if id.starts_with("depth-anything") {
            "Depth Anything".into()
        } else {
            self.name.clone()
        }
    }

    pub fn parameter_count_display(&self) -> String {
        if let Some(v) = &self.param_count {
            return v.clone();
        }
        if let Some(v) = self.variants.first().map(|v| &v.param_count) {
            return v.clone();
        }
        if let Some(p) = self.catalog.as_ref().and_then(|c| c.local.params) {
            return crate::inference::budget::format_params(p);
        }
        let id = self.id.to_ascii_lowercase();
        for part in id.split('-') {
            if part.ends_with('b')
                && part[..part.len() - 1]
                    .chars()
                    .all(|c| c.is_ascii_digit() || c == '.')
            {
                return part.to_ascii_uppercase();
            }
        }
        "Standard".into()
    }

    pub fn recommended_quantization(&self) -> Option<&str> {
        self.quantizations
            .iter()
            .find(|q| q.recommended.unwrap_or(false))
            .map(|q| q.name.as_str())
            .or_else(|| self.quantizations.first().map(|q| q.name.as_str()))
    }

    pub fn recommended_note(&self) -> Option<&str> {
        self.quantizations
            .iter()
            .find(|q| q.recommended.unwrap_or(false))
            .and_then(|q| q.note.as_deref())
            .or_else(|| self.quantizations.first().and_then(|q| q.note.as_deref()))
    }

    pub fn resolve_variant(&self, target_id: &str) -> Option<LocalModel> {
        let target_id = canonical_local_model_id(target_id);
        if canonical_local_model_id(&self.id) == target_id {
            return Some(self.clone());
        }
        for v in &self.variants {
            if canonical_local_model_id(&v.id) == target_id {
                let mut m = self.clone();
                m.id = v.id.clone();
                if let Some(name) = &v.name {
                    m.name = name.clone();
                }
                if let Some(desc) = &v.description {
                    m.description = desc.clone();
                }
                if let Some(dir) = &v.install_dir {
                    m.install_dir = Some(dir.clone());
                }
                if let Some(versions) = &v.versions {
                    m.versions = versions.clone();
                }
                if let Some(latest) = &v.latest {
                    m.latest = latest.clone();
                }
                if let Some(catalog) = &v.catalog {
                    m.catalog = Some(catalog.clone());
                }
                if let Some(range) = &v.score_range {
                    m.score_range = Some(range.clone());
                }
                m.param_count = Some(v.param_count.clone());
                m.quantizations = v.quantizations.clone();
                return Some(m);
            }
        }
        None
    }
}
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CatalogDefaults {
    pub tasks: Vec<String>,
    #[serde(default)]
    pub capabilities: Option<Vec<String>>,
    #[serde(default, rename = "max_context_length")]
    _legacy_max_context_length: Option<serde::de::IgnoredAny>,
    #[serde(default)]
    pub sampling: Option<serde_json::Value>,
    pub local: LocalDefaults,
    #[serde(default)]
    pub engines: Option<Vec<String>>,
    #[serde(default)]
    pub extra: serde_json::Map<String, serde_json::Value>,
    #[serde(default)]
    pub audio_operations: Option<crate::audio_operations::AudioOperations>,
    #[serde(default)]
    pub tool_call_support: Option<crate::audio_operations::OperationSupport>,
    #[serde(default)]
    pub structured_output_support: Option<crate::audio_operations::OperationSupport>,
    #[serde(default)]
    pub image_reference_checks: Vec<crate::config::ImageReferenceVerification>,
    #[serde(default)]
    pub benchmarks: Option<serde_json::Value>,
    #[serde(default)]
    pub image_adapter: Option<ImageAdapter>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImageAdapter {
    base_model: String,
    scale: f32,
}
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LocalDefaults {
    #[serde(default)]
    pub path: Option<String>,
    #[serde(default)]
    pub params: Option<u64>,
    #[serde(default)]
    pub bits_per_weight: Option<f64>,
    #[serde(default, rename = "context_length")]
    _legacy_context_length: Option<serde::de::IgnoredAny>,
    #[serde(default)]
    pub gpu_layers: u32,
    #[serde(default)]
    pub args: String,
}
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Version {
    pub release_number: u64,
    pub files: Vec<File>,
}
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct File {
    pub id: String,
    pub filename: String,
    #[serde(default)]
    pub url: String,
    pub sha256: String,
    pub size_bytes: u64,
}

pub fn fetch() -> Result<Vec<LocalModel>> {
    parse(&fetch_document()?)
}

pub fn fetch_listing() -> Result<Vec<LocalModel>> {
    parse_listing(&fetch_document()?)
}

pub fn load_listing_from_path(path: &Path) -> Result<Vec<LocalModel>> {
    let body = read_registry_file(path)?;
    parse_listing(&body).with_context(|| format!("Invalid model registry {}", path.display()))
}

pub fn bundled() -> Result<Vec<LocalModel>> {
    parse(crate::registry_document::MODELS.as_bytes()).context("Invalid bundled model registry")
}

pub(crate) fn resolve_installable_model(models: &[LocalModel], id: &str) -> Option<LocalModel> {
    let canonical = canonical_local_model_id(id);
    models
        .iter()
        .find(|model| canonical_local_model_id(&model.id) == canonical)
        .cloned()
        .or_else(|| {
            models
                .iter()
                .filter_map(|model| model.resolve_variant(id))
                .find(|model| validate_model(model).is_ok())
        })
}

pub(crate) fn bundled_listing() -> Result<Vec<LocalModel>> {
    parse_listing(crate::registry_document::MODELS.as_bytes())
}

pub fn load_from_path(path: &Path) -> Result<Vec<LocalModel>> {
    let body = read_registry_file(path)?;
    parse(&body).with_context(|| format!("Invalid model registry {}", path.display()))
}

fn read_registry_file(path: &Path) -> Result<Vec<u8>> {
    let limit = crate::config::defaults().registry.max_bytes;
    let file = std::fs::File::open(path)
        .with_context(|| format!("Cannot open model registry {}", path.display()))?;
    let mut body = Vec::new();
    file.take(limit + 1)
        .read_to_end(&mut body)
        .with_context(|| format!("Cannot read model registry {}", path.display()))?;
    ensure!(
        body.len() as u64 <= limit,
        "Model registry exceeds size limit"
    );
    Ok(body)
}

pub(crate) fn fetch_document() -> Result<Vec<u8>> {
    let registry = &crate::config::defaults().registry;
    let client = reqwest::blocking::Client::builder()
        .https_only(true)
        .user_agent(concat!("rune-infer/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(std::time::Duration::from_secs(
            registry.connect_timeout_seconds,
        ))
        .timeout(std::time::Duration::from_secs(
            registry.request_timeout_seconds,
        ))
        .build()?;
    crate::registry_document::fetch(
        &client,
        &registry.models_url,
        &registry.legacy_models_url,
        registry.max_bytes,
    )
}

struct Parsed {
    models: Vec<LocalModel>,
    skipped: Vec<(String, String)>,
    listed: Vec<LocalModel>,
}

fn parse_entries(bytes: &[u8]) -> Result<Parsed> {
    let registry: RawRegistry = serde_json::from_slice(bytes).context("Invalid model registry")?;
    ensure!(
        crate::registry_document::supports_version(registry.schema_version),
        "Unsupported model registry schema"
    );
    let mut ids = HashSet::new();
    for entry in &registry.local_models {
        let id = entry.get("id").and_then(serde_json::Value::as_str);
        ensure!(
            id.is_some_and(|id| ids.insert(id)),
            "Invalid or duplicate local model ID"
        );
    }
    let mut parsed = Parsed {
        models: Vec::new(),
        skipped: Vec::new(),
        listed: Vec::new(),
    };
    for entry in registry.local_models {
        let id = entry
            .get("id")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let model = match serde_json::from_value::<LocalModel>(entry) {
            Ok(mut model) => {
                if let Some(catalog) = model.catalog.as_mut()
                    && catalog.capabilities.is_none()
                {
                    catalog.capabilities = Some(model.capabilities.clone());
                }
                model
            }
            Err(error) => {
                parsed.skipped.push((id, format!("{error:#}")));
                continue;
            }
        };
        match validate_model(&model) {
            Ok(()) => {
                parsed.listed.push(model.clone());
                parsed.models.push(model.clone());
            }
            Err(error) => {
                let reason = format!("{error:#}");
                parsed.skipped.push((id, reason.clone()));
                parsed.listed.push(LocalModel {
                    unsupported: Some(reason),
                    ..model
                });
            }
        }
    }
    Ok(parsed)
}

fn parse_listing(bytes: &[u8]) -> Result<Vec<LocalModel>> {
    Ok(parse_entries(bytes)?.listed)
}

fn parse(bytes: &[u8]) -> Result<Vec<LocalModel>> {
    let parsed = parse_entries(bytes)?;
    for (id, reason) in &parsed.skipped {
        tracing::warn!(model = %id, "Skipping unsupported registry model: {reason}");
    }
    Ok(parsed.models)
}

#[cfg(test)]
fn parse_strict(bytes: &[u8]) -> Result<Vec<LocalModel>> {
    let parsed = parse_entries(bytes)?;
    if let Some((id, reason)) = parsed.skipped.first() {
        anyhow::bail!("Registry model {id} is invalid: {reason}");
    }
    Ok(parsed.models)
}

fn is_gnm_model(model: &LocalModel) -> bool {
    use crate::inference::engines::gnm;
    model.id == gnm::MODEL_ID
        && model.engine == crate::config::EngineKind::Gnm.as_str()
        && model.format == "npz"
        && model.capabilities == [gnm::CAPABILITY]
}

fn is_dense_face_model(model: &LocalModel) -> bool {
    model.engine == "onnx"
        && model.format == "onnx"
        && model.capabilities == ["Vision", "Pose Estimation"]
}

fn supports_model(model: &LocalModel) -> bool {
    matches!(
        model.engine.as_str(),
        "llama-server" | "llama-server-prism" | "nemo-speech" | "audio-cpp" | "sd-server"
    ) && model.format == "gguf"
        || (model.engine == "basalt" && model.format == "basalt")
        || (model.engine == crate::inference::engines::speech::NAME && model.format == "gguf")
        || (model.engine == crate::inference::engines::trellis::NAME && model.format == "gguf")
        || (matches!(model.engine.as_str(), "onnx" | "sherpa-onnx")
            && model.format == "onnx"
            && (model.capabilities == ["Portrait Matting"]
                || model.capabilities == ["Nlu"]
                || model.capabilities == ["Voice Activity Detection"]
                || model.capabilities == ["Wake Word Detection"]))
        || is_dense_face_model(model)
        || is_gnm_model(model)
        || (model.engine == "sd-server"
            && model.format == "safetensors"
            && model
                .catalog
                .as_ref()
                .is_some_and(|catalog| catalog.image_adapter.is_some()))
}

fn validate_model(model: &LocalModel) -> Result<()> {
    ensure!(valid_model_id(&model.id), "Invalid local model ID");
    ensure!(
        model
            .release_date
            .as_deref()
            .is_none_or(|d| { chrono::NaiveDate::parse_from_str(d, "%Y-%m-%d").is_ok() }),
        "Invalid model release_date"
    );
    ensure!(
        !model.name.trim().is_empty() && !model.license.trim().is_empty(),
        "Missing model name or license"
    );
    ensure!(
        reqwest::Url::parse(&model.source_url)?.scheme() == "https",
        "Model source must use HTTPS"
    );
    ensure!(supports_model(model), "Unsupported model format or engine");
    let latest = model
        .versions
        .get(&model.latest)
        .context("Missing selected model version")?;
    if let Some(dir) = &model.install_dir {
        validate_install_path(&format!("{dir}/model.gguf"), "model.gguf")?;
        ensure!(
            dir.split('/').count() == 2,
            "Model install directory must contain creator and family"
        );
    }
    if let Some(path) = model
        .catalog
        .as_ref()
        .and_then(|catalog| catalog.local.path.as_deref())
    {
        let main = latest
            .files
            .iter()
            .find(|file| file.id == "model")
            .context("Model file missing")?;
        validate_install_path(path, &main.filename)?;
    }
    let mut order = HashSet::new();
    for version in model.versions.values() {
        ensure!(
            version.release_number > 0
                && order.insert(version.release_number)
                && version.release_number <= latest.release_number,
            "Invalid model release order"
        );
        validate_bundle(model, version)?;
        for file in &version.files {
            ensure!(
                !file.filename.is_empty()
                    && (file.filename.ends_with(".gguf")
                        || (model.engine == "basalt" && file.filename.ends_with(".basalt"))
                        || file.filename.ends_with(".safetensors")
                        || file.filename.ends_with(".json")
                        || file.filename.ends_with(".onnx")
                        || (model.engine == "sherpa-onnx"
                            && (file.filename.ends_with(".txt")
                                || file.filename.ends_with(".model")))
                        || ((is_gnm_model(model) || is_dense_face_model(model))
                            && file.filename.ends_with(".npz")))
                    && file
                        .filename
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b)),
                "Invalid model filename"
            );
            if !(file.url.is_empty() && is_dense_face_model(model) && file.id == "model") {
                let url = reqwest::Url::parse(&file.url)?;
                ensure!(
                    url.scheme() == "https"
                        && url.username().is_empty()
                        && url.password().is_none()
                        && url.fragment().is_none(),
                    "Invalid model download URL"
                );
            }
            ensure!(
                file.size_bytes > 0
                    && file.sha256.len() == 64
                    && file.sha256.bytes().all(|b| b.is_ascii_hexdigit()),
                "Invalid model integrity metadata"
            );
        }
    }
    Ok(())
}

pub(crate) fn valid_model_id(id: &str) -> bool {
    !id.is_empty()
        && id
            .bytes()
            .next()
            .is_some_and(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
        && !id.ends_with('.')
        && !id.contains("..")
        && id
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'-' | b'.'))
}

pub(crate) fn validate_install_path<'a>(path: &'a str, filename: &str) -> Result<Vec<&'a str>> {
    let parts: Vec<_> = path.split('/').collect();
    ensure!(
        !parts.is_empty() && parts.len() <= 32 && parts.last() == Some(&filename),
        "Registry model path must end in the model filename"
    );
    for part in &parts {
        ensure!(
            !part.is_empty()
                && *part != "."
                && *part != ".."
                && !part.ends_with('.')
                && part.trim() == *part
                && part
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"._- ".contains(&b)),
            "Registry model path must stay under the models directory"
        );
        let stem = part.split('.').next().unwrap_or("").to_ascii_uppercase();
        ensure!(
            !matches!(
                stem.as_str(),
                "CON"
                    | "PRN"
                    | "AUX"
                    | "NUL"
                    | "COM1"
                    | "COM2"
                    | "COM3"
                    | "COM4"
                    | "COM5"
                    | "COM6"
                    | "COM7"
                    | "COM8"
                    | "COM9"
                    | "LPT1"
                    | "LPT2"
                    | "LPT3"
                    | "LPT4"
                    | "LPT5"
                    | "LPT6"
                    | "LPT7"
                    | "LPT8"
                    | "LPT9"
            ),
            "Registry model path contains a reserved filename"
        );
    }
    Ok(parts)
}

fn encoder_directory_file(file: &File) -> bool {
    matches!(
        file.id.as_str(),
        "encoder_config" | "encoder_generation_config" | "encoder_index"
    ) || file
        .id
        .strip_prefix("encoder_shard_")
        .is_some_and(|n| n.len() == 3 && n.bytes().all(|b| b.is_ascii_digit()) && n != "000")
}

/// Role of a later shard of a split GGUF: `model_shard_002` is shard 2 of the model that
/// `model` (shard 1) names; llama.cpp finds the rest next to the first shard.
fn model_shard_number(file: &File) -> Option<u32> {
    let number = file.id.strip_prefix("model_shard_")?;
    (number.len() == 3 && number.bytes().all(|b| b.is_ascii_digit()))
        .then(|| number.parse().ok())
        .flatten()
        .filter(|number| *number >= 2)
}

/// A split model must carry exactly the shards its first file name announces, with
/// consecutive roles and file names, and no other model may carry shards.
fn validate_model_shards(version: &Version) -> Result<()> {
    let shards = version
        .files
        .iter()
        .filter(|file| model_shard_number(file).is_some())
        .count();
    let main = version.files.iter().find(|file| file.id == "model");
    let split = main.and_then(|file| crate::inference::budget::split_gguf_name(&file.filename));
    let Some((stem, 1, total)) = split.filter(|(_, _, total)| *total > 1) else {
        ensure!(shards == 0, "Shard files require a split GGUF model name");
        ensure!(
            split.is_none(),
            "Split GGUF model must start at shard 1 of more than one"
        );
        return Ok(());
    };
    ensure!(
        total <= 64 && shards == total as usize - 1,
        "Split GGUF model has missing or extra shards"
    );
    for number in 2..=total {
        let id = format!("model_shard_{number:03}");
        let expected = format!("{stem}-{number:05}-of-{total:05}.gguf");
        ensure!(
            version
                .files
                .iter()
                .any(|file| file.id == id && file.filename == expected),
            "Split GGUF shard {number} is missing or misnamed"
        );
    }
    Ok(())
}

pub(crate) fn bundle_path(model_dir: &Path, file: &File) -> PathBuf {
    if encoder_directory_file(file) {
        model_dir.join("text_encoder").join(&file.filename)
    } else {
        model_dir.join(&file.filename)
    }
}

fn validate_encoder_index(version: &Version, index_path: &Path) -> Result<()> {
    let index: serde_json::Value = serde_json::from_reader(std::fs::File::open(index_path)?)?;
    let weights = index["weight_map"]
        .as_object()
        .context("Encoder index has no weight map")?;
    ensure!(!weights.is_empty(), "Encoder index is empty");
    let shards: HashSet<_> = version
        .files
        .iter()
        .filter(|file| file.id.starts_with("encoder_shard_"))
        .map(|file| file.filename.as_str())
        .collect();
    let used: HashSet<_> = weights
        .values()
        .map(|value| value.as_str().context("Invalid encoder shard reference"))
        .collect::<Result<_>>()?;
    ensure!(
        used == shards,
        "Encoder index and registry shards do not match"
    );
    Ok(())
}

fn capabilities_are(capabilities: &[String], primary: &str) -> bool {
    match capabilities {
        [a] => a == primary,
        [a, b] => (a == primary && b == "Audio") || (a == "Audio" && b == primary),
        _ => false,
    }
}

fn validate_bundle(model: &LocalModel, version: &Version) -> Result<()> {
    use crate::inference::engines::{speech, trellis};
    if model.engine == trellis::NAME {
        ensure!(
            model.format == "gguf"
                && model.capabilities == ["Mesh Generation"]
                && model
                    .catalog
                    .as_ref()
                    .is_some_and(|catalog| catalog.tasks == [trellis::TASK])
                && version.files.len() == trellis::COMPONENTS.len()
                && trellis::COMPONENTS.iter().all(|filename| {
                    let role = if *filename == trellis::MAIN_FILE {
                        "model"
                    } else {
                        filename.strip_suffix(".gguf").unwrap_or_default()
                    };
                    version
                        .files
                        .iter()
                        .any(|file| file.filename == *filename && file.id == role)
                }),
            "TRELLIS.2 requires the complete reviewed GGUF bundle"
        );
        return Ok(());
    }
    let mesh = is_gnm_model(model);
    let dense_face = is_dense_face_model(model);
    let vision = model.capabilities == ["Chat", "Vision"]
        || model.capabilities == ["Chat", "Vision", "Audio", "Video"];
    let image =
        model.capabilities == ["Image Generation"] || model.capabilities == ["Video Generation"];
    if let Some(defaults) = &model.catalog
        && let Some(adapter) = &defaults.image_adapter
    {
        ensure!(
            model.capabilities == ["Image Generation"]
                && model.engine == "sd-server"
                && matches!(model.format.as_str(), "gguf" | "safetensors")
                && defaults.tasks == ["text-to-image"]
                && valid_model_id(&adapter.base_model)
                && adapter.base_model != model.id
                && adapter.scale.is_finite()
                && adapter.scale > 0.0
                && matches!(version.files.as_slice(), [file] if file.id == "model"
                    && file.filename.rsplit_once('.').is_some_and(|(_, extension)| extension == model.format)),
            "Image adapter requires a compatible image base and one file in its declared format"
        );
        return Ok(());
    }
    let matting = model.capabilities == ["Portrait Matting"];
    let nlu = model.capabilities == ["Nlu"];
    let vad = model.capabilities == ["Voice Activity Detection"];
    let wake_word = model.capabilities == ["Wake Word Detection"];
    let transcription = capabilities_are(&model.capabilities, "Transcription");
    let speech = capabilities_are(&model.capabilities, "Speech Generation");
    let diarization = model.capabilities == ["Audio"];
    let embedding = model.capabilities == ["Embedding"];
    let reranking = model.capabilities == ["Reranking"];
    let dialogue =
        model.engine == speech::NAME && model.capabilities == [speech::DIALOGUE_CAPABILITY];
    ensure!(
        mesh || dense_face
            || matting
            || nlu
            || vad
            || wake_word
            || vision
            || image
            || transcription
            || speech
            || diarization
            || embedding
            || reranking
            || dialogue
            || model.capabilities == ["Chat"]
            || model.capabilities == ["Decision"],
        "Unsupported model capabilities"
    );
    if mesh
        || dense_face
        || matting
        || nlu
        || vad
        || wake_word
        || image
        || transcription
        || speech
        || diarization
        || embedding
        || reranking
        || model.capabilities == ["Decision"]
        || model.capabilities == ["Chat", "Vision", "Audio", "Video"]
    {
        ensure!(
            model.catalog.is_some(),
            "Specialized model requires reviewed catalog metadata"
        );
    }
    ensure!(
        if wake_word {
            if model.engine == "sherpa-onnx" {
                (4..=5).contains(&version.files.len())
            } else {
                version.files.len() == 3
            }
        } else if image {
            (3..=32).contains(&version.files.len())
        } else {
            let shards = version
                .files
                .iter()
                .filter(|file| model_shard_number(file).is_some())
                .count();
            matches!(version.files.len() - shards, 1 | 2)
        },
        "Model has missing or unsupported companion files"
    );
    if mesh {
        ensure!(
            version.files.len() == 1 && version.files[0].id == "model",
            "GNM requires one verified NPZ model file"
        );
    } else if dense_face {
        let recipe = model
            .catalog
            .as_ref()
            .and_then(|catalog| catalog.extra.get("onnx_recipe"))
            .context("Dense face model requires an ONNX recipe")?;
        ensure!(
            version.files.len() == 2
                && recipe["kind"] == "dense-face-landmarks"
                && version.files.iter().any(|file| {
                    file.id == "uv_asset" && recipe["dense_face"]["uv_asset"] == file.filename
                }),
            "Dense face model requires its verified UV asset next to the ONNX file"
        );
    } else if model.engine == "basalt" {
        ensure!(
            matches!(version.files.as_slice(), [file] if file.id == "model" && file.filename.ends_with(".basalt"))
                && model.catalog.as_ref().is_some_and(|catalog| {
                    (model.capabilities == ["Chat"] && catalog.tasks == ["text-to-text"])
                        || (model.capabilities == ["Chat", "Vision"]
                            && catalog.tasks == ["text-to-text", "text-image-to-text"])
                }),
            "Basalt requires a single .basalt pack with a reviewed chat profile"
        );
    } else if dialogue {
        ensure!(
            matches!(version.files.as_slice(), [file] if file.id == "model" && file.filename.ends_with(".gguf"))
                && model
                    .catalog
                    .as_ref()
                    .is_some_and(|catalog| catalog.tasks == [speech::DIALOGUE_TASK]),
            "Spoken dialogue requires one GGUF with a reviewed profile"
        );
    } else if reranking {
        ensure!(
            model.engine == "llama-server" && version.files.len() == 1,
            "Reranking requires a single llama-server GGUF"
        );
    } else if wake_word {
        ensure!(
            matches!(model.engine.as_str(), "onnx" | "sherpa-onnx") && model.format == "onnx",
            "Wake word detection requires an ONNX or sherpa-onnx model"
        );
    } else if matting || vad {
        ensure!(
            model.engine == "onnx" && model.format == "onnx" && version.files.len() == 1,
            "Portrait matting and voice activity detection require one ONNX model"
        );
    } else if nlu {
        ensure!(
            model.engine == "onnx" && model.format == "onnx" && version.files.len() == 2,
            "Intent classifier requires an ONNX model and its tokenizer"
        );
    } else if image {
        ensure!(model.engine == "sd-server", "Unsupported image engine");
    } else if transcription || speech || diarization {
        ensure!(
            version.files.len() == 1,
            "Speech model requires a single reviewed GGUF"
        );
        ensure!(
            (transcription && model.engine == "nemo-speech")
                || ((speech || diarization) && model.engine == "audio-cpp"),
            "Unsupported speech engine combination"
        );
    } else {
        ensure!(
            matches!(model.engine.as_str(), "llama-server" | "llama-server-prism"),
            "Unsupported model engine combination"
        );
    }
    let mut roles = HashSet::new();
    let mut names = HashSet::new();
    for file in &version.files {
        ensure!(
            (if image {
                matches!(
                    file.id.as_str(),
                    "model"
                        | "text_encoder"
                        | "vae"
                        | "tokenizer"
                        | "embeddings_connectors"
                        | "audio_vae"
                ) || encoder_directory_file(file)
            } else if wake_word {
                if model.engine == "sherpa-onnx" {
                    matches!(
                        file.id.as_str(),
                        "model" | "decoder" | "joiner" | "tokens" | "bpe_model"
                    )
                } else {
                    matches!(
                        file.id.as_str(),
                        "model" | WAKE_WORD_MEL_ROLE | WAKE_WORD_EMBEDDING_ROLE
                    )
                }
            } else if dense_face {
                matches!(file.id.as_str(), "model" | "uv_asset")
            } else if nlu {
                matches!(file.id.as_str(), "model" | "tokenizer")
            } else {
                matches!(file.id.as_str(), "model" | "projector")
                    || (model_shard_number(file).is_some()
                        && matches!(model.engine.as_str(), "llama-server" | "llama-server-prism"))
            }) && roles.insert(&file.id),
            "Duplicate or unsupported model file role"
        );
        ensure!(
            !file.filename.is_empty()
                && (match file.id.as_str() {
                    "tokenizer" => file.filename.ends_with(".json"),
                    "vae" | "audio_vae" | "embeddings_connectors" =>
                        file.filename.ends_with(".safetensors"),
                    "encoder_config" => file.filename == "config.json",
                    "encoder_generation_config" => file.filename == "generation_config.json",
                    "encoder_index" => file.filename == "model.safetensors.index.json",
                    id if id.starts_with("encoder_shard_") =>
                        file.filename.ends_with(".safetensors"),
                    "text_encoder" =>
                        file.filename.ends_with(".safetensors") || file.filename.ends_with(".gguf"),
                    "uv_asset" if dense_face => file.filename.ends_with(".npz"),
                    "tokens" if wake_word => file.filename.ends_with(".txt"),
                    "bpe_model" if wake_word => file.filename.ends_with(".model"),
                    _ if matting || nlu || vad || wake_word || dense_face =>
                        file.filename.ends_with(".onnx"),
                    "model" if mesh => file.filename.ends_with(".npz"),
                    "model" if model.engine == "basalt" => file.filename.ends_with(".basalt"),
                    _ => file.filename.ends_with(".gguf"),
                })
                && file
                    .filename
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
                && names.insert(file.filename.to_ascii_lowercase()),
            "Invalid or duplicate model filename"
        );
    }
    ensure!(
        roles.contains(&"model".to_string())
            && (!nlu || roles.contains(&"tokenizer".to_string()))
            && (!vision || model.engine == "basalt" || roles.contains(&"projector".to_string()))
            && (!image
                || (roles.contains(&"vae".to_string())
                    && (roles.contains(&"text_encoder".to_string())
                        != roles.contains(&"encoder_index".to_string())))),
        "Model capabilities do not match companion files"
    );
    validate_model_shards(version)?;
    if roles.contains(&"encoder_index".to_string()) {
        ensure!(
            roles.contains(&"encoder_config".to_string())
                && version
                    .files
                    .iter()
                    .any(|file| file.id.starts_with("encoder_shard_")),
            "Sharded encoder is incomplete"
        );
    } else {
        ensure!(
            !version.files.iter().any(encoder_directory_file),
            "Unexpected sharded encoder file"
        );
    }
    Ok(())
}

pub fn install(model: &LocalModel, root: &Path, server: &Path, catalog: &Path) -> Result<PathBuf> {
    let client = crate::inference::engines::download::create_download_client()
        .map_err(|e| anyhow::anyhow!(e.to_string()))?;
    install_with(model, root, server, catalog, |file, dest| {
        if file.url.is_empty() {
            verify_file(dest, file).with_context(|| {
                format!(
                    "{} is a local export. Use `rune-infer download {} --from-folder <folder>`",
                    file.filename, model.id
                )
            })?;
            return Ok(());
        }
        crate::inference::engines::download::with_download_label(&file.filename, || {
            crate::inference::engines::download::download_resumable_model(
                &client,
                &file.url,
                dest,
                "[Model]",
                &file.sha256,
                file.size_bytes,
            )
        })
        .map_err(|e| anyhow::anyhow!(e.to_string()))
    })
}

pub fn install_observed(
    model: &LocalModel,
    root: &Path,
    server: &Path,
    catalog: &Path,
    cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
    progress: impl FnMut(crate::inference::engines::download::DownloadProgress) + 'static,
) -> Result<PathBuf> {
    crate::inference::engines::download::with_cancellation(cancel, || {
        crate::inference::engines::download::with_progress(progress, || {
            install(model, root, server, catalog)
        })
    })
}

pub fn download_for_cli(
    root: &Path,
    server: &Path,
    catalog: &Path,
    id: Option<&str>,
) -> Result<()> {
    download_from_folder_for_cli(root, server, catalog, id, None)
}

pub fn download_from_folder_for_cli(
    root: &Path,
    server: &Path,
    catalog: &Path,
    id: Option<&str>,
    folder: Option<&Path>,
) -> Result<()> {
    let models = bundled()?;
    let Some(id) = id else {
        for model in &models {
            println!(
                "{:<44} {:<14} {}",
                model.id,
                crate::engine_inventory::display_name(&model.engine),
                model.name
            );
        }
        return Ok(());
    };
    let model = resolve_installable_model(&models, id)
        .with_context(|| format!("Unknown model '{id}'; run `rune-infer download` to list them"))?;
    if let Some(folder) = folder {
        ensure!(
            is_dense_face_model(&model),
            "Folder installation is available for dense face ONNX bundles"
        );
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let server_before = read_regular(server)?;
        let models = model_install_root(root, server_before.as_deref())?;
        crate::model_management::stage_import(&models, &model, folder, &cancel)
            .map_err(anyhow::Error::msg)?;
    }
    let mut last = std::time::Instant::now() - std::time::Duration::from_secs(5);
    let mut last_name = String::new();
    let path = install_observed(
        &model,
        root,
        server,
        catalog,
        std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        move |progress| {
            let finished = progress.total == Some(progress.downloaded);
            if progress.filename != last_name || finished || last.elapsed().as_secs() >= 2 {
                last_name = progress.filename.clone();
                last = std::time::Instant::now();
                eprintln!(
                    "{}: {:.2} / {} GB",
                    progress.filename,
                    progress.downloaded as f64 / 1e9,
                    progress
                        .total
                        .map_or("?".into(), |total| format!("{:.2}", total as f64 / 1e9)),
                );
            }
        },
    )?;
    println!("Installed {} at {}", model.id, path.display());
    if let Some(kind) = crate::engine_inventory::install_engine_kind(&model.engine) {
        let binary = crate::setup::install_engine(kind).map_err(|e| anyhow::anyhow!(e))?;
        println!(
            "Engine {} ready at {}",
            crate::engine_inventory::display_name(&model.engine),
            binary.display()
        );
    }
    Ok(())
}

pub(crate) fn model_install_root(root: &Path, server: Option<&[u8]>) -> Result<PathBuf> {
    let configured = server
        .map(serde_json::from_slice::<crate::schema::ServerFile>)
        .transpose()
        .context("Invalid server configuration")?
        .and_then(|file| file.server.model_install_root);
    if let Some(path) = configured {
        ensure!(path.is_absolute(), "Model install root must be absolute");
        Ok(path)
    } else {
        Ok(root.join("models"))
    }
}

fn same_install_path(configured: &Path, expected: &Path) -> bool {
    configured == expected
        || configured.canonicalize().ok().is_some_and(|path| {
            expected
                .canonicalize()
                .is_ok_and(|expected| path == expected)
        })
}

pub(crate) fn regular_dir(path: &Path) -> Result<()> {
    std::fs::create_dir_all(path)?;
    let meta = std::fs::symlink_metadata(path)?;
    ensure!(
        meta.is_dir() && !meta.file_type().is_symlink(),
        "{} is not a regular directory",
        path.display()
    );
    Ok(())
}

pub(crate) fn model_install_lock(model_dir: &Path) -> Result<std::fs::File> {
    let lock_path = model_dir.join(".rune-model-install.lock");
    if let Ok(meta) = std::fs::symlink_metadata(&lock_path) {
        ensure!(
            meta.is_file() && !meta.file_type().is_symlink(),
            "Model installation lock is not a regular file"
        );
    }
    let lock = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&lock_path)
        .context("Cannot open model installation lock")?;
    lock.try_lock().map_err(|_| {
        anyhow::anyhow!("Another installation is already using this model directory")
    })?;
    Ok(lock)
}

pub(crate) fn read_regular(path: &Path) -> Result<Option<Vec<u8>>> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) => {
            ensure!(
                meta.is_file() && !meta.file_type().is_symlink(),
                "{} is not a regular file",
                path.display()
            );
            Ok(Some(std::fs::read(path)?))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}

fn unique_path(dir: &Path, label: &str) -> PathBuf {
    dir.join(format!(
        ".rune-{label}-{}-{}",
        std::process::id(),
        crate::setup::generate_api_key()
    ))
}

pub(crate) fn write_new(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

pub(crate) fn verify_file(path: &Path, file: &File) -> Result<()> {
    let meta = std::fs::symlink_metadata(path)?;
    ensure!(
        meta.is_file() && !meta.file_type().is_symlink() && meta.len() == file.size_bytes,
        "Model size or file type does not match registry"
    );
    let mut input = std::fs::File::open(path)?;
    if file.filename.ends_with(".json") {
        ensure!(
            meta.len() <= 64 * 1024 * 1024,
            "Tokenizer exceeds size limit"
        );
        let json: serde_json::Value = serde_json::from_reader(input)?;
        ensure!(json.is_object(), "Invalid tokenizer JSON");
    } else if file.filename.ends_with(".safetensors") {
        let mut length = [0; 8];
        input.read_exact(&mut length)?;
        let header_size = u64::from_le_bytes(length);
        ensure!(
            (2..=100_000_000).contains(&header_size) && header_size <= meta.len().saturating_sub(8),
            "Invalid safetensors header length"
        );
        let mut first = [0; 1];
        input.read_exact(&mut first)?;
        ensure!(first[0] == b'{', "Invalid safetensors header");
    } else if file.filename.ends_with(".npz") {
        let mut magic = [0; 4];
        input.read_exact(&mut magic)?;
        ensure!(
            &magic == b"PK\x03\x04",
            "Downloaded NPZ is not a ZIP archive"
        );
    } else if !file.filename.ends_with(".onnx") {
        let mut magic = [0; 4];
        input.read_exact(&mut magic)?;
        ensure!(&magic == b"GGUF", "Downloaded file is not GGUF");
    }
    let hash = crate::inference::engines::download::file_sha256(path)
        .map_err(|e| anyhow::anyhow!(e.to_string()))?;
    ensure!(
        hash.eq_ignore_ascii_case(&file.sha256),
        "Model SHA-256 mismatch"
    );
    Ok(())
}

fn publish_new(source: &Path, target: &Path) -> Result<()> {
    move_no_replace(source, target)
        .with_context(|| format!("Cannot publish {} without overwriting", target.display()))
}

fn install_with(
    model: &LocalModel,
    root: &Path,
    server_path: &Path,
    catalog_path: &Path,
    mut download: impl FnMut(&File, &Path) -> Result<()>,
) -> Result<PathBuf> {
    let version = model
        .versions
        .get(&model.latest)
        .context("Missing selected model version")?;
    ensure!(supports_model(model), "Unsupported model entry");
    validate_bundle(model, version)?;
    let file = version
        .files
        .iter()
        .find(|file| file.id == "model")
        .context("Model file missing")?;
    let projector = version.files.iter().find(|file| file.id == "projector");
    ensure!(valid_model_id(&model.id), "Invalid model ID");
    regular_dir(root)?;
    let root = std::fs::canonicalize(root)?;
    let server_before = read_regular(server_path)?;
    let models = model_install_root(&root, server_before.as_deref())?;
    regular_dir(&models)?;
    let models = std::fs::canonicalize(models)?;
    let mut model_dir = models.clone();
    let catalog_before = read_regular(catalog_path)?;
    let registered = catalog_before
        .as_ref()
        .and_then(|raw| serde_json::from_slice::<crate::schema::CatalogFile>(raw).ok())
        .and_then(|catalog| {
            catalog.models.into_iter().find(|entry| {
                entry.local.is_some() && canonical_local_model_id(&entry.id) == model.id
            })
        });
    let legacy_dir = models.join(
        registered
            .as_ref()
            .map_or(model.id.as_str(), |entry| &entry.id),
    );
    let legacy_dest = legacy_dir.join(&file.filename);
    let registered_legacy = registered
        .as_ref()
        .and_then(|entry| entry.local.as_ref())
        .is_some_and(|local| same_install_path(Path::new(&local.path), &legacy_dest));
    let interrupted_legacy = registered.is_none()
        && (legacy_dest.exists()
            || version.files.iter().any(|file| {
                let target = bundle_path(&legacy_dir, file);
                target.parent().is_some_and(|parent| {
                    parent
                        .join(format!(
                            ".rune-model-download-{}-{}.part",
                            file.id,
                            file.sha256.to_ascii_lowercase()
                        ))
                        .exists()
                })
            }));
    let use_legacy = registered_legacy || interrupted_legacy;
    if use_legacy {
        model_dir = legacy_dir;
        regular_dir(&model_dir)?;
    } else if let Some(path) = model
        .catalog
        .as_ref()
        .and_then(|catalog| catalog.local.path.as_deref())
    {
        let parts = validate_install_path(path, &file.filename)?;
        for part in &parts[..parts.len() - 1] {
            model_dir.push(part);
            regular_dir(&model_dir)?;
        }
    } else {
        let dir = model
            .install_dir
            .as_deref()
            .context("Registry model has no creator and family install directory")?;
        let path = format!("{dir}/{}", file.filename);
        let parts = validate_install_path(&path, &file.filename)?;
        ensure!(
            parts.len() == 3,
            "Model install directory must contain creator and family"
        );
        for part in &parts[..2] {
            model_dir.push(part);
            regular_dir(&model_dir)?;
        }
    }
    let encoder_dir = model_dir.join("text_encoder");
    if version.files.iter().any(encoder_directory_file) {
        regular_dir(&encoder_dir)?;
    }
    let _lock = model_install_lock(&model_dir)?;
    let dest = model_dir.join(&file.filename);
    if server_before.is_none() && catalog_before.is_none() {
        ensure!(
            !root.join("config/models.json").exists(),
            "Legacy model configuration exists; run migrate before installing models"
        );
    }
    ensure!(
        server_before.is_some() == catalog_before.is_some(),
        "Server and catalog configuration are incomplete; run setup or migrate first"
    );
    let server_value: serde_json::Value = match &server_before {
        Some(raw) => serde_json::from_slice(raw).context("Invalid server configuration")?,
        None => serde_json::to_value(crate::schema::ServerFile {
            schema_version: crate::schema::SCHEMA_VERSION,
            bundled_defaults: None,
            server: crate::config::ServerConfig {
                host: "127.0.0.1".into(),
                ..crate::config::ServerConfig::default()
            },
        })?,
    };
    let mut catalog_value: serde_json::Value = match &catalog_before {
        Some(raw) => serde_json::from_slice(raw).context("Invalid model catalog")?,
        None => {
            serde_json::json!({"schema_version": crate::schema::SCHEMA_VERSION, "models": [], "roles": {}, "aliases": {}})
        }
    };
    let existing: crate::schema::CatalogFile =
        serde_json::from_value(catalog_value.clone()).context("Invalid model catalog")?;
    ensure!(
        existing.schema_version == crate::schema::SCHEMA_VERSION,
        "Catalog requires migration"
    );
    let adapter = model
        .catalog
        .as_ref()
        .and_then(|catalog| catalog.image_adapter.as_ref());
    let base_entry = adapter
        .map(|adapter| -> Result<&serde_json::Value> {
            let base = existing.models.iter().find(|entry| {
                entry.local.is_some()
                    && canonical_local_model_id(&entry.id)
                        == canonical_local_model_id(&adapter.base_model)
            })
                .with_context(|| format!("Install '{}' before installing this image adapter", adapter.base_model))?;
            ensure!(
                base.local.as_ref().is_some_and(|local| Path::new(&local.path).is_file())
                    && base.engine.as_ref().is_some_and(|engine| {
                        engine.plan().first() == Some(&crate::config::EngineKind::SdServer)
                    })
                    && base.tasks.iter().any(|task| task == "text-to-image")
                    && base.extra.get("lora").is_none_or(|lora| lora.as_array().is_some_and(Vec::is_empty)),
                "Image adapter requires a configured, installed sd-server image base without adapters"
            );
            catalog_value["models"].as_array()
                .and_then(|models| models.iter().find(|entry| entry["id"] == base.id))
                .context("Base model was missing from the catalog")
        })
        .transpose()?;
    let local_path = base_entry
        .and_then(|entry| entry["local"]["path"].as_str())
        .unwrap_or(dest.to_str().context("Model path is not valid UTF-8")?);
    let installed_lora = adapter.map(|adapter| {
        serde_json::json!([{
            "name": model.id,
            "path": dest,
            "scale": adapter.scale,
        }])
    });
    if let Some(entry) = existing.models.iter().find(|entry| {
        entry.id == model.id
            || (entry.local.is_some() && canonical_local_model_id(&entry.id) == model.id)
    }) {
        ensure!(
            entry.local.as_ref().is_some_and(|local| same_install_path(
                Path::new(&local.path),
                Path::new(local_path)
            )),
            "Model ID already exists with different configuration"
        );
        if let Some(lora) = &installed_lora {
            ensure!(
                entry.extra.get("lora") == Some(lora),
                "Model ID already exists with a different image adapter"
            );
        }
        if let Some(projector) = projector {
            let projector_path = model_dir.join(&projector.filename);
            ensure!(
                entry
                    .extra
                    .get("mmproj_path")
                    .and_then(|value| value.as_str())
                    .is_some_and(|path| same_install_path(Path::new(path), &projector_path)),
                "Model ID already exists with a different projector"
            );
        }
        for (role, key) in [
            ("text_encoder", "text_encoder_path"),
            ("vae", "vae_path"),
            ("tokenizer", "tokenizer_path"),
            ("embeddings_connectors", "embeddings_connectors_path"),
            ("audio_vae", "audio_vae_path"),
        ] {
            if let Some(companion) = version.files.iter().find(|file| file.id == role) {
                let expected = model_dir.join(&companion.filename);
                ensure!(
                    entry
                        .extra
                        .get(key)
                        .and_then(|value| value.as_str())
                        .is_some_and(|path| same_install_path(Path::new(path), &expected)),
                    "Model ID already exists with different companion paths"
                );
            }
        }
        if version.files.iter().any(|file| file.id == "encoder_index") {
            ensure!(
                entry
                    .extra
                    .get("text_encoder_path")
                    .and_then(|value| value.as_str())
                    .is_some_and(|path| same_install_path(Path::new(path), &encoder_dir)),
                "Model ID already exists with different encoder directory"
            );
        }
        for file in &version.files {
            verify_file(&bundle_path(&model_dir, file), file)
                .context("Existing model does not match registry")?;
        }
        if let Some(index) = version.files.iter().find(|file| file.id == "encoder_index") {
            validate_encoder_index(version, &bundle_path(&model_dir, index))?;
        }
        return Ok(dest);
    }
    let tasks = if projector.is_some() {
        vec!["text-to-text", "text-image-to-text"]
    } else {
        vec!["text-to-text"]
    };
    let mut entry = serde_json::json!({"id": model.id, "name": model.name, "description": model.description,
        "tasks": tasks, "capabilities": model.capabilities, "engine": [model.engine], "local": {"path": local_path}});
    if model.engine == "basalt" {
        entry["local"]["context_length"] = serde_json::json!(
            crate::inference::engines::registry::basalt_windows()
                .context("Basalt pilot profile is unavailable")?
                .initial_context_length
        );
    }
    if let Some(release_date) = &model.release_date {
        entry["release_date"] = serde_json::json!(release_date);
    }
    if let Some(defaults) = &model.catalog {
        let allowed = if matches!(
            model.engine.as_str(),
            "basalt" | crate::inference::engines::trellis::NAME
        ) {
            // validate_bundle checks the profile for engines with their own bundle format.
            true
        } else if is_dense_face_model(model) {
            defaults.tasks == ["image-to-detection"]
                && defaults.capabilities.as_deref() == Some(model.capabilities.as_slice())
        } else if capabilities_are(&model.capabilities, "Transcription") {
            defaults.tasks == ["audio-to-text"]
        } else if capabilities_are(&model.capabilities, "Speech Generation") {
            defaults.tasks == ["text-to-audio"]
        } else if model.capabilities == ["Audio"] {
            defaults.tasks == ["audio-to-diarization"]
        } else {
            match model.capabilities.as_slice() {
                [a] if a == "Image Generation" => {
                    defaults.tasks == ["text-to-image"]
                        || defaults.tasks == ["text-image-to-image", "image-to-image"]
                        || defaults.tasks
                            == ["text-to-image", "text-image-to-image", "image-to-image"]
                }
                [a] if a == crate::inference::engines::speech::DIALOGUE_CAPABILITY => {
                    defaults.tasks == [crate::inference::engines::speech::DIALOGUE_TASK]
                }
                [a] if a == "Video Generation" => defaults.tasks == ["text-to-video"],
                [a] if a == "Decision" => {
                    defaults.tasks == ["text-to-decision"]
                        || (projector.is_some()
                            && defaults.tasks == ["text-to-decision", "text-image-to-decision"])
                }
                [a] if a == "Embedding" => defaults.tasks == ["text-to-embedding"],
                [a] if a == "Reranking" => defaults.tasks == ["text-to-ranking"],
                [a] if a == "Nlu" => defaults.tasks == ["text-to-intent"],
                [a] if a == "Voice Activity Detection" => defaults.tasks == ["audio-to-vad"],
                [a] if a == "Wake Word Detection" => defaults.tasks == ["audio-to-wakeword"],
                [a] if a == crate::inference::engines::gnm::CAPABILITY => {
                    defaults.tasks == [crate::inference::engines::gnm::TASK]
                }
                [a] if a == "Portrait Matting" => {
                    defaults.tasks == ["image-to-matting"]
                        && defaults.capabilities.as_deref()
                            == Some(&["Portrait Matting".to_string()][..])
                }
                [a, b, c, d] if a == "Chat" && b == "Vision" && c == "Audio" && d == "Video" => {
                    projector.is_some()
                        && defaults.tasks
                            == [
                                "text-to-text",
                                "text-image-to-text",
                                "text-audio-to-text",
                                "text-video-to-text",
                                "text-to-audio",
                            ]
                }
                _ => {
                    defaults.tasks == ["text-to-text"]
                        || (projector.is_some()
                            && (defaults.tasks == ["text-to-text", "text-image-to-text"]
                                || defaults.tasks == ["text-image-to-detection"]
                                || defaults.tasks
                                    == [
                                        "text-to-text",
                                        "text-image-to-text",
                                        "text-video-to-text",
                                    ]))
                }
            }
        };
        ensure!(
            allowed,
            "Catalog tasks do not match the verified model files"
        );
        if version.files.iter().any(|file| file.id == "tokenizer") {
            ensure!(
                !defaults
                    .local
                    .args
                    .split_whitespace()
                    .any(|arg| arg == "--tokenizer" || arg.starts_with("--tokenizer=")),
                "Tokenizer must be provided by a verified file"
            );
        }
        ensure!(
            !defaults.extra.contains_key("mmproj_path")
                && !defaults.extra.contains_key("mtp_path")
                && !defaults.extra.contains_key("text_encoder_path")
                && !defaults.extra.contains_key("vae_path")
                && !defaults.extra.contains_key("embeddings_connectors_path")
                && !defaults.extra.contains_key("audio_vae_path")
                && !defaults.extra.contains_key("tokenizer_path"),
            "Catalog paths must be provided by verified files"
        );
        entry["tasks"] = serde_json::to_value(&defaults.tasks)?;
        entry["capabilities"] = serde_json::to_value(
            defaults
                .capabilities
                .as_ref()
                .unwrap_or(&model.capabilities),
        )?;
        if let Some(sampling) = &defaults.sampling {
            entry["sampling"] = sampling.clone();
        }
        if let Some(support) = &defaults.audio_operations {
            entry["audio_operations"] = serde_json::to_value(support)?;
        }
        if let Some(support) = &defaults.tool_call_support {
            entry["tool_call_support"] = serde_json::to_value(support)?;
        }
        if let Some(support) = &defaults.structured_output_support {
            entry["structured_output_support"] = serde_json::to_value(support)?;
        }
        if !defaults.image_reference_checks.is_empty() {
            entry["image_reference_checks"] =
                serde_json::to_value(&defaults.image_reference_checks)?;
        }
        entry["local"]["params"] = serde_json::to_value(defaults.local.params)?;
        entry["local"]["bits_per_weight"] = serde_json::to_value(defaults.local.bits_per_weight)?;
        entry["local"]["gpu_layers"] = serde_json::to_value(defaults.local.gpu_layers)?;
        entry["local"]["args"] = serde_json::to_value(&defaults.local.args)?;
        if let Some(engines) = &defaults.engines {
            ensure!(
                engines.first() == Some(&model.engine),
                "Catalog engine does not match the reviewed model engine"
            );
            entry["engine"] = serde_json::to_value(engines)?;
        }
        if !defaults.extra.is_empty() {
            entry["extra"] = serde_json::Value::Object(defaults.extra.clone());
        }
        if let Some(benchmarks) = &defaults.benchmarks {
            entry["benchmarks"] = benchmarks.clone();
        }
    }
    if let Some(projector) = projector {
        let projector_path = model_dir.join(&projector.filename);
        entry["extra"]["mmproj_path"] = serde_json::json!(
            projector_path
                .to_str()
                .context("Projector path is not valid UTF-8")?
        );
    }
    for (role, key) in [
        ("text_encoder", "text_encoder_path"),
        ("vae", "vae_path"),
        ("tokenizer", "tokenizer_path"),
    ] {
        if let Some(companion) = version.files.iter().find(|file| file.id == role) {
            let path = model_dir.join(&companion.filename);
            entry["extra"][key] =
                serde_json::json!(path.to_str().context("Companion path is not valid UTF-8")?);
        }
    }
    if version.files.iter().any(|file| file.id == "encoder_index") {
        entry["extra"]["text_encoder_path"] = serde_json::json!(
            encoder_dir
                .to_str()
                .context("Encoder path is not valid UTF-8")?
        );
    }
    if let (Some(base), Some(lora)) = (base_entry, installed_lora) {
        entry["local"] = base["local"].clone();
        entry["extra"] = base["extra"]
            .as_object()
            .cloned()
            .unwrap_or_default()
            .into();
        entry["extra"]["lora"] = lora;
    }
    catalog_value["models"]
        .as_array_mut()
        .context("Invalid catalog models")?
        .push(entry);
    let mut combined = catalog_value.clone();
    combined["server"] = server_value
        .get("server")
        .context("Invalid server configuration")?
        .clone();
    let env_file = root.join(".env");
    let file_env: BTreeMap<String, String> = if env_file.exists() {
        dotenvy::from_path_iter(&env_file)?.collect::<Result<BTreeMap<_, _>, _>>()?
    } else {
        BTreeMap::new()
    };
    let interpolated = crate::config::interpolate_with(&combined.to_string(), &|key| {
        std::env::var(key)
            .ok()
            .or_else(|| file_env.get(key).cloned())
    })?;
    let config = crate::config::ModelRegistry::from_json(&interpolated, None)?;
    config.validate()?;
    for file in &version.files {
        let path = bundle_path(&model_dir, file);
        if path.exists() {
            verify_file(&path, file).context("Conflicting model file; existing file preserved")?;
        }
    }
    let mut staged_files = Vec::new();
    let staged_result = (|| -> Result<()> {
        for file in &version.files {
            crate::inference::engines::download::check_cancelled()?;
            let target = bundle_path(&model_dir, file);
            if target.exists() {
                continue;
            }
            ensure!(
                file.sha256.len() == 64 && file.sha256.bytes().all(|b| b.is_ascii_hexdigit()),
                "Invalid model checksum"
            );
            let staged = target
                .parent()
                .context("Missing model file directory")?
                .join(format!(
                    ".rune-model-download-{}-{}.part",
                    file.id,
                    file.sha256.to_ascii_lowercase()
                ));
            staged_files.push((staged, target));
            let (staged, _) = staged_files.last().expect("just added");
            download(file, staged)?;
            verify_file(staged, file)?;
            crate::inference::engines::download::check_cancelled()?;
        }
        if let Some(index) = version.files.iter().find(|file| file.id == "encoder_index") {
            let target = bundle_path(&model_dir, index);
            let index_path = staged_files
                .iter()
                .find(|(_, path)| *path == target)
                .map(|(staged, _)| staged)
                .unwrap_or(&target);
            validate_encoder_index(version, index_path)?;
        }
        for (staged, target) in &staged_files {
            crate::inference::engines::download::check_cancelled()?;
            publish_new(staged, target)?;
        }
        Ok(())
    })();
    staged_result?;
    if let Some(local) = config
        .models
        .last()
        .filter(|model| model.uses_llama_context())
    {
        let setup = crate::inference::budget::setup_context(local, &config.server)?;
        let entry = catalog_value["models"]
            .as_array_mut()
            .and_then(|models| models.last_mut())
            .context("Missing new catalog entry")?;
        entry["local"]["context_length"] = serde_json::json!(setup.tokens);
        entry["local"]["gpu_layers"] = serde_json::json!(setup.gpu_layers);
    }
    let catalog_dir = catalog_path
        .parent()
        .context("Catalog has no parent directory")?;
    let server_dir = server_path
        .parent()
        .context("Server configuration has no parent directory")?;
    regular_dir(catalog_dir)?;
    regular_dir(server_dir)?;
    let staged_catalog = unique_path(catalog_dir, "catalog");
    let catalog_bytes = crate::schema::render_catalog(&catalog_value)?.into_bytes();
    write_new(&staged_catalog, &catalog_bytes)?;
    let result = (|| -> Result<()> {
        crate::inference::engines::download::check_cancelled()?;
        ensure!(
            read_regular(server_path)? == server_before,
            "Server configuration changed during model download; retry"
        );
        ensure!(
            read_regular(catalog_path)? == catalog_before,
            "Catalog changed during model download; retry"
        );
        if let Some(original) = &catalog_before {
            let backup = unique_path(catalog_dir, "catalog-backup");
            move_no_replace(catalog_path, &backup).context("Cannot preserve existing catalog")?;
            let publish = (|| -> Result<()> {
                ensure!(
                    read_regular(&backup)?.as_deref() == Some(original),
                    "Catalog changed during installation"
                );
                move_no_replace(&staged_catalog, catalog_path)
                    .context("Catalog appeared during installation")?;
                Ok(())
            })();
            if let Err(error) = publish {
                return match move_no_replace(&backup, catalog_path) {
                    Ok(()) => Err(error),
                    Err(_) => Err(error.context(format!(
                        "Previous catalog preserved at {}",
                        backup.display()
                    ))),
                };
            }
        } else {
            let server_bytes = serde_json::to_vec_pretty(&server_value)?;
            write_new(server_path, &server_bytes)
                .context("Server configuration appeared during installation")?;
            publish_new(&staged_catalog, catalog_path)
                .context("Catalog appeared during installation; server configuration preserved")?;
        }
        Ok(())
    })();
    let _ = std::fs::remove_file(&staged_catalog);
    result?;
    Ok(dest)
}

pub(crate) fn move_no_replace(source: &Path, target: &Path) -> Result<()> {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn MoveFileW(existing: *const u16, new: *const u16) -> i32;
        }
        let target: Vec<u16> = target.as_os_str().encode_wide().chain(Some(0)).collect();
        let source: Vec<u16> = source.as_os_str().encode_wide().chain(Some(0)).collect();
        let ok = unsafe { MoveFileW(source.as_ptr(), target.as_ptr()) };
        if ok == 0 {
            return Err(std::io::Error::last_os_error().into());
        }
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        use std::os::unix::ffi::OsStrExt;
        let source = std::ffi::CString::new(source.as_os_str().as_bytes())?;
        let target = std::ffi::CString::new(target.as_os_str().as_bytes())?;
        if unsafe {
            libc::renameat2(
                libc::AT_FDCWD,
                source.as_ptr(),
                libc::AT_FDCWD,
                target.as_ptr(),
                libc::RENAME_NOREPLACE,
            )
        } != 0
        {
            return Err(std::io::Error::last_os_error().into());
        }
    }
    #[cfg(target_os = "macos")]
    {
        use std::os::unix::ffi::OsStrExt;
        let source = std::ffi::CString::new(source.as_os_str().as_bytes())?;
        let target = std::ffi::CString::new(target.as_os_str().as_bytes())?;
        if unsafe { libc::renamex_np(source.as_ptr(), target.as_ptr(), libc::RENAME_EXCL) } != 0 {
            return Err(std::io::Error::last_os_error().into());
        }
    }
    #[cfg(not(any(
        windows,
        target_os = "linux",
        target_os = "android",
        target_os = "macos"
    )))]
    {
        let _ = (source, target);
        anyhow::bail!("Safe catalog installation is unsupported on this platform");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    #[test]
    fn trellis_installs_all_components_before_registering() {
        let (root, _, bytes) = fixture();
        let mut model = bundled()
            .unwrap()
            .into_iter()
            .find(|model| model.id == "trellis-2-4b-q4")
            .expect("TRELLIS.2 must be installable");
        let version = model.versions.get_mut(&model.latest).unwrap();
        let mut incomplete = version.clone();
        incomplete.files.pop();
        assert!(validate_bundle(&model, &incomplete).is_err());
        let version = model.versions.get_mut(&model.latest).unwrap();
        for file in &mut version.files {
            file.size_bytes = bytes.len() as u64;
            file.sha256 = hex::encode(Sha256::digest(bytes));
        }
        let server = root.join("config/server.json");
        let catalog = root.join("config/catalog.json");
        let installed = install_with(&model, &root, &server, &catalog, |_, path| {
            std::fs::write(path, bytes)?;
            Ok(())
        })
        .unwrap();
        let directory = installed.parent().unwrap();
        for filename in crate::inference::engines::trellis::COMPONENTS {
            assert_eq!(std::fs::read(directory.join(filename)).unwrap(), bytes);
        }
        let file: crate::schema::CatalogFile =
            serde_json::from_slice(&std::fs::read(&catalog).unwrap()).unwrap();
        let model = crate::config::ModelConfig::try_from(file.models[0].clone()).unwrap();
        assert_eq!(model.engine_plan(), [crate::config::EngineKind::TrellisCpp]);
        assert_eq!(model.tasks, ["image-to-mesh"]);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn qwen_heretic_v2_entry_is_installable() {
        let (root, _, bytes) = fixture();
        let mut model = bundled_listing()
            .unwrap()
            .into_iter()
            .find(|model| model.id == "qwen3.8-heretic-uncensored-27b-iq4-xs")
            .expect("The quantized model must be listed");
        assert_eq!(model.unsupported, None);
        let file = &mut model.versions.get_mut(&model.latest).unwrap().files[0];
        file.size_bytes = bytes.len() as u64;
        file.sha256 = hex::encode(Sha256::digest(bytes));
        let server = root.join("config/server.json");
        let catalog = root.join("config/catalog.json");
        let installed = install_with(&model, &root, &server, &catalog, |_, path| {
            std::fs::write(path, bytes)?;
            Ok(())
        })
        .unwrap();
        assert!(installed.ends_with("RVN-IQ4_XS-multilingual.gguf"));
        let document: crate::schema::CatalogFile =
            serde_json::from_slice(&std::fs::read(&catalog).unwrap()).unwrap();
        let entry = crate::config::ModelConfig::try_from(document.models[0].clone()).unwrap();
        assert_eq!(
            entry.engine_plan(),
            [crate::config::EngineKind::LlamaServer]
        );
        assert_eq!(entry.tasks, ["text-to-text"]);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn haru_v2_install_registers_the_native_dialogue_profile() {
        let (root, _, bytes) = fixture();
        let mut model = bundled()
            .unwrap()
            .into_iter()
            .find(|model| model.id == "haru-4b-q4-k")
            .expect("Haru must be installable");
        let file = &mut model.versions.get_mut(&model.latest).unwrap().files[0];
        file.size_bytes = bytes.len() as u64;
        file.sha256 = hex::encode(Sha256::digest(bytes));
        let server = root.join("config/server.json");
        let catalog = root.join("config/catalog.json");
        let installed = install_with(&model, &root, &server, &catalog, |_, path| {
            std::fs::write(path, bytes)?;
            Ok(())
        })
        .unwrap();
        assert!(installed.ends_with("sakasegawa/Haru-4B-GGUF/Haru-4B-Q4_K.gguf"));
        let document: crate::schema::CatalogFile =
            serde_json::from_slice(&std::fs::read(&catalog).unwrap()).unwrap();
        let entry = crate::config::ModelConfig::try_from(document.models[0].clone()).unwrap();
        assert_eq!(entry.engine_plan(), [crate::config::EngineKind::SpeechCpp]);
        assert_eq!(entry.tasks, ["audio-to-audio"]);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn basalt_v2_pack_installs_with_an_explicit_catalog_context() {
        let (root, _, bytes) = fixture();
        let mut model = parse_listing(crate::registry_document::MODELS.as_bytes())
            .unwrap()
            .into_iter()
            .find(|model| model.id == "inkling-2-mini-26.4b-nvfp4-mx8")
            .expect("Basalt pilot must be installable");
        assert_eq!(model.unsupported, None);
        let file = &mut model.versions.get_mut(&model.latest).unwrap().files[0];
        file.size_bytes = bytes.len() as u64;
        file.sha256 = hex::encode(Sha256::digest(bytes));
        let server = root.join("config/server.json");
        let catalog = root.join("config/catalog.json");
        let installed = install_with(&model, &root, &server, &catalog, |_, path| {
            std::fs::write(path, bytes)?;
            Ok(())
        })
        .unwrap();
        assert_eq!(installed.extension().unwrap(), "basalt");
        let document: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&catalog).unwrap()).unwrap();
        assert_eq!(document["models"][0]["engine"][0], "basalt");
        assert_eq!(
            document["models"][0]["local"]["context_length"],
            crate::inference::engines::registry::basalt_windows()
                .unwrap()
                .initial_context_length
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn interrupted_install_reuses_staged_partial_before_registering() {
        let (root, model, bytes) = fixture();
        let server = root.join("config/server.json");
        let catalog = root.join("config/catalog.json");
        let first = install_with(&model, &root, &server, &catalog, |_, path| {
            std::fs::write(path, &bytes[..5])?;
            anyhow::bail!("interrupted");
        });
        assert!(first.is_err());
        assert!(!catalog.exists());
        let installed = install_with(&model, &root, &server, &catalog, |_, path| {
            assert_eq!(std::fs::read(path)?, &bytes[..5]);
            let mut file = std::fs::OpenOptions::new().append(true).open(path)?;
            file.write_all(&bytes[5..])?;
            Ok(())
        })
        .unwrap();
        assert_eq!(std::fs::read(installed).unwrap(), bytes);
        assert!(catalog.exists());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn interrupted_legacy_download_resumes_in_place() {
        let (root, model, bytes) = fixture();
        let file = &model.versions[&model.latest].files[0];
        let legacy = root.join("models").join(&model.id);
        std::fs::create_dir_all(&legacy).unwrap();
        let partial = legacy.join(format!(
            ".rune-model-download-{}-{}.part",
            file.id, file.sha256
        ));
        std::fs::write(&partial, &bytes[..5]).unwrap();
        let installed = install_with(
            &model,
            &root,
            &root.join("config/server.json"),
            &root.join("config/catalog.json"),
            |_, path| {
                assert_eq!(std::fs::read(path)?, &bytes[..5]);
                std::fs::OpenOptions::new()
                    .append(true)
                    .open(path)?
                    .write_all(&bytes[5..])?;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(
            installed,
            std::fs::canonicalize(&legacy).unwrap().join(&file.filename)
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn concurrent_model_install_is_refused_without_touching_partial() {
        let (root, model, bytes) = fixture();
        let server = root.join("config/server.json");
        let catalog = root.join("config/catalog.json");
        let worker_root = root.clone();
        let worker_model = model.clone();
        let worker_server = server.clone();
        let worker_catalog = catalog.clone();
        let (ready_tx, ready_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            install_with(
                &worker_model,
                &worker_root,
                &worker_server,
                &worker_catalog,
                |_, path| {
                    std::fs::write(path, &bytes[..5])?;
                    ready_tx.send(()).unwrap();
                    release_rx
                        .recv_timeout(std::time::Duration::from_secs(5))
                        .unwrap();
                    std::fs::write(path, bytes)?;
                    Ok(())
                },
            )
        });
        ready_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap();
        let error = install_with(&model, &root, &server, &catalog, |_, _| {
            panic!("second installer must not write")
        })
        .unwrap_err();
        assert!(error.to_string().contains("Another installation"));
        release_tx.send(()).unwrap();
        worker.join().unwrap().unwrap();
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn explicit_local_registry_is_loaded_and_invalid_files_fail() {
        let (root, _, _) = fixture();
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("local-models.json");
        std::fs::write(&path, include_bytes!("../registry/models.json")).unwrap();
        assert!(
            load_from_path(&path)
                .unwrap()
                .iter()
                .any(|model| model.id == "lfm3-1.7b-q4-k-m")
        );
        std::fs::write(&path, b"not JSON").unwrap();
        assert!(load_from_path(&path).is_err());
        let limit = crate::config::defaults().registry.max_bytes as usize;
        std::fs::write(&path, vec![b' '; limit + 1]).unwrap();
        assert!(
            load_from_path(&path)
                .unwrap_err()
                .to_string()
                .contains("size limit")
        );
        std::fs::remove_file(&path).unwrap();
        assert!(
            load_from_path(&path)
                .unwrap_err()
                .to_string()
                .contains("Cannot open")
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    fn fixture_bytes(file: &File) -> &'static [u8] {
        if file.id == "encoder_index" && file.url.contains("Qwen-Image-Edit-2511") {
            br#"{"weight_map":{"a":"model-00001-of-00004.safetensors","b":"model-00002-of-00004.safetensors","c":"model-00003-of-00004.safetensors","d":"model-00004-of-00004.safetensors"}}"#
        } else if file.id == "encoder_index" {
            br#"{"weight_map":{"a":"model-00001-of-00003.safetensors","b":"model-00002-of-00003.safetensors","c":"model-00003-of-00003.safetensors"}}"#
        } else if file.filename.ends_with(".json") {
            b"{\"model\":{}}"
        } else if file.filename.ends_with(".safetensors") {
            b"\x02\0\0\0\0\0\0\0{}"
        } else if file.filename.ends_with(".npz") {
            b"PK\x03\x04fixture"
        } else {
            b"GGUF fixture model bytes"
        }
    }

    #[test]
    fn lfm3_installs_at_registry_path_with_runtime_and_sampling_defaults() {
        let mut model = parse(include_bytes!("../registry/models.json"))
            .unwrap()
            .into_iter()
            .find(|model| model.id == "lfm3-1.7b-q4-k-m")
            .unwrap();
        let file = &mut model.versions.get_mut(&model.latest).unwrap().files[0];
        let bytes = fixture_bytes(file);
        file.sha256 = hex::encode(Sha256::digest(bytes));
        file.size_bytes = bytes.len() as u64;
        let (root, _, _) = fixture();
        let server = root.join("config/server.json");
        let catalog = root.join("config/catalog.json");
        let path = install_with(&model, &root, &server, &catalog, |file, destination| {
            std::fs::write(destination, fixture_bytes(file))?;
            Ok(())
        })
        .unwrap();
        let expected = std::fs::canonicalize(&root)
            .unwrap()
            .join("models/liquidai/lfm3-1.7b/LFM3-1.7B-Q4_K_M.gguf");
        assert_eq!(path, expected);
        let loaded = crate::config::ModelRegistry::from_files(&server, &catalog).unwrap();
        let installed = loaded
            .models
            .iter()
            .find(|entry| entry.id == model.id)
            .unwrap();
        assert_eq!(Path::new(&installed.model_path), expected);
        assert_eq!(
            installed.runtime.as_ref().unwrap().extra_args.as_deref(),
            Some("--repeat-penalty 1.1")
        );
        let defaults = installed.effective_sampling(&crate::config::SamplingConfig::default());
        assert_eq!(defaults.temperature, Some(0.1));
        assert_eq!(defaults.top_k, Some(50));
        let overridden = installed.effective_sampling(&crate::config::SamplingConfig {
            temperature: Some(0.7),
            ..Default::default()
        });
        assert_eq!(overridden.temperature, Some(0.7));
        install_with(&model, &root, &server, &catalog, |_, _| {
            panic!("verified file should be reused")
        })
        .unwrap();
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn omni_installs_in_liquidai_family_directory_with_projector() {
        let mut model = parse(include_bytes!("../registry/models.json"))
            .unwrap()
            .into_iter()
            .find(|model| model.id == "lfm3-omni-2b")
            .unwrap();
        for file in &mut model.versions.get_mut(&model.latest).unwrap().files {
            let bytes = fixture_bytes(file);
            file.sha256 = hex::encode(Sha256::digest(bytes));
            file.size_bytes = bytes.len() as u64;
        }
        let (root, _, _) = fixture();
        let server = root.join("config/server.json");
        let catalog = root.join("config/catalog.json");
        let path = install_with(&model, &root, &server, &catalog, |file, dest| {
            std::fs::write(dest, fixture_bytes(file))?;
            Ok(())
        })
        .unwrap();
        let dir = std::fs::canonicalize(&root)
            .unwrap()
            .join("models/LiquidAI/LFM3-Omni-2B-GGUF");
        assert_eq!(path, dir.join("LFM3-Omni-2B-Q8_0.gguf"));
        assert!(dir.join("mmproj-LFM3-Omni-2B-F16.gguf").exists());
        let old_dir = root.join("models").join(&model.id);
        std::fs::create_dir_all(&old_dir).unwrap();
        let file = &model.versions[&model.latest].files[0];
        std::fs::write(
            old_dir.join(format!(
                ".rune-model-download-{}-{}.part",
                file.id, file.sha256
            )),
            b"stale",
        )
        .unwrap();
        assert_eq!(
            install_with(&model, &root, &server, &catalog, |_, _| panic!(
                "installed model should be reused"
            ))
            .unwrap(),
            path
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn reviewed_matting_entry_installs_and_registers_its_capability() {
        let mut model = parse(include_bytes!("../registry/models.json"))
            .unwrap()
            .into_iter()
            .find(|model| model.id == "birefnet-matting")
            .unwrap();
        let onnx_fixture = b"fixture ONNX bytes";
        let file = &mut model.versions.get_mut(&model.latest).unwrap().files[0];
        file.sha256 = hex::encode(Sha256::digest(onnx_fixture));
        file.size_bytes = onnx_fixture.len() as u64;
        let (root, _, _) = fixture();
        let server = root.join("config/server.json");
        let catalog = root.join("config/catalog.json");
        let installed = install_with(&model, &root, &server, &catalog, |_, dest| {
            std::fs::write(dest, onnx_fixture)?;
            Ok(())
        })
        .unwrap();
        assert!(
            installed
                .ends_with("models/ZhengPeng7/BiRefNet-matting/BiRefNet-matting-epoch_100.onnx")
        );
        let config = crate::config::ModelRegistry::from_files(&server, &catalog).unwrap();
        let entry = config
            .models
            .iter()
            .find(|entry| entry.id == model.id)
            .unwrap();
        assert_eq!(entry.tasks, ["image-to-matting"]);
        assert!(
            entry
                .resolved_capabilities()
                .contains(&"Portrait Matting".to_string())
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn registered_legacy_directory_remains_in_use() {
        let (root, model) = vision_fixture();
        let server = root.join("config/server.json");
        let catalog = root.join("config/catalog.json");
        install_with(&model, &root, &server, &catalog, |file, dest| {
            let bytes = if file.id == "model" {
                b"GGUF model".as_slice()
            } else {
                b"GGUF projector".as_slice()
            };
            std::fs::write(dest, bytes)?;
            Ok(())
        })
        .unwrap();
        let new_dir = root
            .join("models")
            .join(model.install_dir.as_deref().unwrap());
        let legacy = root.join("models").join(&model.id);
        std::fs::rename(&new_dir, &legacy).unwrap();
        let legacy = std::fs::canonicalize(legacy).unwrap();
        let mut data: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&catalog).unwrap()).unwrap();
        let entry = data["models"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|entry| entry["id"] == model.id)
            .unwrap();
        for (role, key) in [("model", "local"), ("projector", "mmproj_path")] {
            let file = model.versions[&model.latest]
                .files
                .iter()
                .find(|file| file.id == role)
                .unwrap();
            let path = legacy.join(&file.filename).to_str().unwrap().to_owned();
            if key == "local" {
                entry["local"]["path"] = path.into();
            } else {
                entry["extra"][key] = path.into();
            }
        }
        std::fs::write(&catalog, serde_json::to_vec(&data).unwrap()).unwrap();
        let installed = install_with(&model, &root, &server, &catalog, |_, _| {
            panic!("legacy files should be reused")
        })
        .unwrap();
        assert!(installed.starts_with(&legacy));
        assert!(!new_dir.exists());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn registry_install_path_rejects_escape_and_conflicting_filenames() {
        let value: serde_json::Value =
            serde_json::from_slice(include_bytes!("../registry/models.json")).unwrap();
        for dir in [
            "../escape",
            "creator/../escape",
            "creator",
            "creator/family/extra",
            "/creator/family",
        ] {
            let mut candidate = value.clone();
            candidate["local_models"][0]["install_dir"] = dir.into();
            assert!(
                parse_strict(&serde_json::to_vec(&candidate).unwrap()).is_err(),
                "{dir}"
            );
        }
        for invalid in [
            "../LFM3-1.7B-Q4_K_M.gguf",
            "/LFM3-1.7B-Q4_K_M.gguf",
            "C:/LFM3-1.7B-Q4_K_M.gguf",
            "dir\\LFM3-1.7B-Q4_K_M.gguf",
            "NUL/LFM3-1.7B-Q4_K_M.gguf",
            "dir/other.gguf",
            "dir//LFM3-1.7B-Q4_K_M.gguf",
        ] {
            let mut candidate = value.clone();
            let model = candidate["local_models"]
                .as_array_mut()
                .unwrap()
                .iter_mut()
                .find(|model| model["id"] == "lfm3-1.7b-q4-k-m")
                .unwrap();
            model["catalog"]["local"]["path"] = invalid.into();
            assert!(
                parse_strict(&serde_json::to_vec(&candidate).unwrap()).is_err(),
                "{invalid}"
            );
        }
        assert!(parse(&serde_json::to_vec(&value).unwrap()).is_ok());
        assert!(
            validate_install_path(
                "Liquid Models/LFM3-1.7B-Q4_K_M.gguf",
                "LFM3-1.7B-Q4_K_M.gguf"
            )
            .is_ok()
        );
    }

    fn fixture() -> (PathBuf, LocalModel, &'static [u8]) {
        let root = std::env::current_dir()
            .unwrap()
            .join("target")
            .join(format!(
                "model-fixture-{}",
                crate::setup::generate_api_key()
            ));
        let bytes: &'static [u8] = b"GGUF fixture model bytes";
        let mut model = parse(include_bytes!("../registry/models.json"))
            .unwrap()
            .into_iter()
            .find(|m| m.id == "qwen3.5-0.8b-bf16")
            .unwrap();
        let file = &mut model.versions.get_mut(&model.latest).unwrap().files[0];
        file.sha256 = hex::encode(Sha256::digest(bytes));
        file.size_bytes = bytes.len() as u64;
        (root, model, bytes)
    }

    fn split_fixture() -> (PathBuf, LocalModel) {
        let (root, mut model, bytes) = fixture();
        model.catalog = None;
        model.install_dir = Some("test/split-gguf".into());
        let hash = hex::encode(Sha256::digest(bytes));
        let version = model.versions.get_mut(&model.latest).unwrap();
        version.files = (1..=3)
            .map(|number| File {
                id: if number == 1 {
                    "model".into()
                } else {
                    format!("model_shard_{number:03}")
                },
                filename: format!("split-{number:05}-of-00003.gguf"),
                url: format!("https://example.test/split-{number:05}-of-00003.gguf"),
                sha256: hash.clone(),
                size_bytes: bytes.len() as u64,
            })
            .collect();
        (root, model)
    }

    #[test]
    fn split_gguf_installs_every_shard_and_registers_the_first() {
        let (root, model) = split_fixture();
        let server = root.join("config/server.json");
        let catalog = root.join("config/catalog.json");
        let mut downloaded = Vec::new();
        let path = install_with(&model, &root, &server, &catalog, |file, dest| {
            downloaded.push(file.id.clone());
            std::fs::write(dest, b"GGUF fixture model bytes")?;
            Ok(())
        })
        .unwrap();
        assert_eq!(downloaded, ["model", "model_shard_002", "model_shard_003"]);
        assert_eq!(path.file_name().unwrap(), "split-00001-of-00003.gguf");
        for number in 1..=3 {
            assert!(
                path.with_file_name(format!("split-{number:05}-of-00003.gguf"))
                    .exists()
            );
        }
        let registered: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&catalog).unwrap()).unwrap();
        assert_eq!(
            Path::new(registered["models"][0]["local"]["path"].as_str().unwrap()),
            path
        );
        assert_eq!(
            crate::inference::budget::model_weights_bytes(path.to_str().unwrap()).unwrap(),
            3 * b"GGUF fixture model bytes".len() as u64,
            "memory budgeting must count every shard, not only the first file"
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn incomplete_or_misnamed_splits_are_rejected() {
        let (root, model) = split_fixture();
        let valid = model.versions[&model.latest].clone();
        validate_bundle(&model, &valid).unwrap();
        let broken = |edit: &dyn Fn(&mut Version)| {
            let mut version = valid.clone();
            edit(&mut version);
            validate_bundle(&model, &version).unwrap_err().to_string()
        };
        assert!(broken(&|v| drop(v.files.pop())).contains("shards"));
        assert!(
            broken(&|v| v.files[2].filename = "split-00003-of-00004.gguf".into())
                .contains("shard 3")
        );
        assert!(broken(&|v| v.files[1].id = "model_shard_004".into()).contains("shard"));
        assert!(broken(&|v| v.files[0].filename = "single.gguf".into()).contains("Shard files"));
        assert!(
            broken(&|v| {
                v.files.truncate(1);
                v.files[0].filename = "split-00001-of-00003.gguf".into();
            })
            .contains("shards")
        );
        assert!(broken(&|v| v.files[1].id = "model_shard_001".into()).contains("unsupported"));
        std::fs::remove_dir_all(root).ok();
    }

    fn vision_fixture() -> (PathBuf, LocalModel) {
        let root = std::env::current_dir()
            .unwrap()
            .join("target")
            .join(format!(
                "vision-fixture-{}",
                crate::setup::generate_api_key()
            ));
        let mut model = parse(include_bytes!("../registry/models.json"))
            .unwrap()
            .into_iter()
            .find(|model| model.id == "holo3.1-4b-q4-k-m")
            .unwrap();
        for file in &mut model.versions.get_mut(&model.latest).unwrap().files {
            let bytes = if file.id == "model" {
                b"GGUF model".as_slice()
            } else {
                b"GGUF projector".as_slice()
            };
            file.sha256 = hex::encode(Sha256::digest(bytes));
            file.size_bytes = bytes.len() as u64;
        }
        (root, model)
    }

    #[test]
    fn embeddinggemma_is_listed_once_and_installs_with_its_projector() {
        let id = "embeddinggemma-2-text-740m-ud-q6-k-xl";
        let old_id = "embeddinggemma-2-740m-ud-q6-k-xl";
        for document in [
            include_str!("../registry/models.json"),
            crate::registry_document::MODELS,
        ] {
            let listing = parse_listing(document.as_bytes()).unwrap();
            assert_eq!(listing.iter().filter(|model| model.id == id).count(), 1);
            assert!(listing.iter().all(|model| model.id != old_id));
        }
        let mut model = resolve_installable_model(&bundled().unwrap(), old_id).unwrap();
        assert_eq!(model.id, id);
        for file in &mut model.versions.get_mut(&model.latest).unwrap().files {
            let bytes = fixture_bytes(file);
            file.sha256 = hex::encode(Sha256::digest(bytes));
            file.size_bytes = bytes.len() as u64;
        }
        let (root, _, _) = fixture();
        let server = root.join("config/server.json");
        let catalog = root.join("config/catalog.json");
        install_with(&model, &root, &server, &catalog, |file, path| {
            std::fs::write(path, fixture_bytes(file))?;
            Ok(())
        })
        .unwrap();
        let registry = crate::config::ModelRegistry::from_files(&server, &catalog).unwrap();
        let entry = registry.find(old_id).unwrap();
        assert_eq!(entry.id, id);
        assert_eq!(entry.tasks, ["text-to-embedding"]);
        assert!(Path::new(entry.mmproj_path.as_ref().unwrap()).is_file());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn vision_pair_installs_and_registers_its_projector() {
        let (root, model) = vision_fixture();
        let server = root.join("config/server.json");
        let catalog = root.join("config/catalog.json");
        let installed = install_with(&model, &root, &server, &catalog, |file, path| {
            let bytes = if file.id == "model" {
                b"GGUF model".as_slice()
            } else {
                b"GGUF projector".as_slice()
            };
            std::fs::write(path, bytes)?;
            Ok(())
        })
        .unwrap();
        assert_eq!(std::fs::read(installed).unwrap(), b"GGUF model");
        let registry = crate::config::ModelRegistry::from_files(&server, &catalog).unwrap();
        assert_eq!(registry.server.host, "127.0.0.1");
        let entry = registry
            .models
            .iter()
            .find(|entry| entry.id == model.id)
            .unwrap();
        assert!(entry.tasks.iter().any(|task| task == "text-image-to-text"));
        assert_eq!(
            std::fs::read(entry.mmproj_path.as_ref().unwrap()).unwrap(),
            b"GGUF projector"
        );
        install_with(&model, &root, &server, &catalog, |_, _| {
            panic!("verified pair must be reused")
        })
        .unwrap();
        let projector = root
            .join("models")
            .join(model.install_dir.as_deref().unwrap())
            .join(
                &model.versions[&model.latest]
                    .files
                    .iter()
                    .find(|file| file.id == "projector")
                    .unwrap()
                    .filename,
            );
        std::fs::write(&projector, b"conflicting data").unwrap();
        let saved_catalog = std::fs::read(&catalog).unwrap();
        assert!(
            install_with(&model, &root, &server, &catalog, |_, _| panic!(
                "must not overwrite a conflicting projector"
            ))
            .is_err()
        );
        assert_eq!(std::fs::read(&projector).unwrap(), b"conflicting data");
        assert_eq!(std::fs::read(&catalog).unwrap(), saved_catalog);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn failed_projector_does_not_publish_or_register_pair() {
        let (root, model) = vision_fixture();
        let server = root.join("config/server.json");
        let catalog = root.join("config/catalog.json");
        assert!(
            install_with(&model, &root, &server, &catalog, |file, path| {
                let bytes = if file.id == "model" {
                    b"GGUF model".as_slice()
                } else {
                    b"GGUF bad".as_slice()
                };
                std::fs::write(path, bytes)?;
                Ok(())
            })
            .is_err()
        );
        assert!(!server.exists() && !catalog.exists());
        for file in &model.versions[&model.latest].files {
            assert!(
                !root
                    .join("models")
                    .join(model.install_dir.as_deref().unwrap())
                    .join(&file.filename)
                    .exists()
            );
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn vision_registry_requires_unique_model_and_projector() {
        let mut value: serde_json::Value =
            serde_json::from_slice(include_bytes!("../registry/models.json")).unwrap();
        let model = &mut value["local_models"][1];
        let latest = model["latest"].as_str().unwrap().to_owned();
        model["versions"][&latest]["files"][1]["id"] = "model".into();
        assert!(parse_strict(&serde_json::to_vec(&value).unwrap()).is_err());
    }

    #[test]
    fn image_bundle_installs_all_companions_and_rejects_bad_or_conflicting_files() {
        let mut model = parse(include_bytes!("../registry/models.json"))
            .unwrap()
            .into_iter()
            .find(|model| model.id == "qwen-image-2.1-7b-q4-k-m")
            .unwrap();
        for file in &mut model.versions.get_mut(&model.latest).unwrap().files {
            let contents = fixture_bytes(file);
            file.sha256 = hex::encode(Sha256::digest(contents));
            file.size_bytes = contents.len() as u64;
        }
        let (root, _, _) = fixture();
        let server = root.join("config/server.json");
        let catalog = root.join("config/catalog.json");
        assert!(
            install_with(&model, &root, &server, &catalog, |file, path| {
                std::fs::write(
                    path,
                    if file.id == "vae" {
                        b"invalid".as_slice()
                    } else {
                        fixture_bytes(file)
                    },
                )?;
                Ok(())
            })
            .is_err()
        );
        assert!(!catalog.exists());
        for file in &model.versions[&model.latest].files {
            assert!(
                !root
                    .join("models")
                    .join(model.install_dir.as_deref().unwrap())
                    .join(&file.filename)
                    .exists()
            );
        }
        install_with(&model, &root, &server, &catalog, |file, path| {
            std::fs::write(path, fixture_bytes(file))?;
            Ok(())
        })
        .unwrap();
        let installed: crate::schema::CatalogFile =
            serde_json::from_slice(&std::fs::read(&catalog).unwrap()).unwrap();
        let entry = installed
            .models
            .iter()
            .find(|entry| entry.id == model.id)
            .unwrap();
        for (role, key) in [("text_encoder", "text_encoder_path"), ("vae", "vae_path")] {
            let file = model.versions[&model.latest]
                .files
                .iter()
                .find(|file| file.id == role)
                .unwrap();
            assert_eq!(
                entry.extra[key].as_str().unwrap(),
                std::fs::canonicalize(&root)
                    .unwrap()
                    .join("models")
                    .join(model.install_dir.as_deref().unwrap())
                    .join(&file.filename)
                    .to_str()
                    .unwrap()
            );
        }
        install_with(&model, &root, &server, &catalog, |_, _| {
            panic!("existing verified bundle should be reused")
        })
        .unwrap();
        let vae = model.versions[&model.latest]
            .files
            .iter()
            .find(|file| file.id == "vae")
            .unwrap();
        let path = root
            .join("models")
            .join(model.install_dir.as_deref().unwrap())
            .join(&vae.filename);
        std::fs::write(&path, b"conflicting file").unwrap();
        let original = std::fs::read(&catalog).unwrap();
        assert!(
            install_with(&model, &root, &server, &catalog, |_, _| panic!(
                "must not overwrite"
            ))
            .is_err()
        );
        assert_eq!(std::fs::read(&path).unwrap(), b"conflicting file");
        assert_eq!(std::fs::read(&catalog).unwrap(), original);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn image_registry_requires_all_distinct_companions() {
        let original: serde_json::Value =
            serde_json::from_slice(include_bytes!("../registry/models.json")).unwrap();
        for change in ["missing", "duplicate", "wrong-format"] {
            let mut registry = original.clone();
            let model = registry["local_models"]
                .as_array_mut()
                .unwrap()
                .iter_mut()
                .find(|model| model["id"] == "qwen-image-2.1-7b-q4-k-m")
                .unwrap();
            let latest = model["latest"].as_str().unwrap().to_owned();
            let files = model["versions"][&latest]["files"].as_array_mut().unwrap();
            match change {
                "missing" => {
                    files.pop();
                }
                "duplicate" => files[2]["id"] = "text_encoder".into(),
                _ => files[2]["filename"] = "vae.gguf".into(),
            }
            assert!(
                parse_strict(&serde_json::to_vec(&registry).unwrap()).is_err(),
                "{change}"
            );
        }
    }

    #[test]
    fn moss_bundle_installs_verified_tokenizer_and_reuses_it() {
        let mut model = parse(include_bytes!("../registry/models.json"))
            .unwrap()
            .into_iter()
            .find(|model| model.id == "moss-image-sft-5.1b-q8-0")
            .unwrap();
        for file in &mut model.versions.get_mut(&model.latest).unwrap().files {
            let bytes = fixture_bytes(file);
            file.sha256 = hex::encode(Sha256::digest(bytes));
            file.size_bytes = bytes.len() as u64;
        }
        let (root, _, _) = fixture();
        let server = root.join("config/server.json");
        let catalog = root.join("config/catalog.json");
        assert!(
            install_with(&model, &root, &server, &catalog, |file, path| {
                std::fs::write(
                    path,
                    if file.id == "tokenizer" {
                        b"bad".as_slice()
                    } else {
                        fixture_bytes(file)
                    },
                )?;
                Ok(())
            })
            .is_err()
        );
        assert!(!catalog.exists());
        install_with(&model, &root, &server, &catalog, |file, path| {
            std::fs::write(path, fixture_bytes(file))?;
            Ok(())
        })
        .unwrap();
        let loaded = crate::config::ModelRegistry::from_files(&server, &catalog).unwrap();
        let installed = loaded
            .models
            .iter()
            .find(|entry| entry.id == model.id)
            .unwrap();
        assert!(
            installed
                .tokenizer_path
                .as_ref()
                .unwrap()
                .ends_with("tokenizer.json")
        );
        assert_eq!(
            std::fs::read(installed.tokenizer_path.as_ref().unwrap()).unwrap(),
            b"{\"model\":{}}"
        );
        install_with(&model, &root, &server, &catalog, |_, _| {
            panic!("verified bundle should be reused")
        })
        .unwrap();
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn sharded_encoder_requires_matching_index_before_publishing() {
        let mut model = parse(include_bytes!("../registry/models.json"))
            .unwrap()
            .into_iter()
            .find(|model| model.id == "qwen-image-edit-2511-20.4b-q3-k-l")
            .unwrap();
        for file in &mut model.versions.get_mut(&model.latest).unwrap().files {
            let bytes = fixture_bytes(file);
            file.sha256 = hex::encode(Sha256::digest(bytes));
            file.size_bytes = bytes.len() as u64;
        }
        let (root, _, _) = fixture();
        let server = root.join("config/server.json");
        let catalog = root.join("config/catalog.json");
        let mut invalid = model.clone();
        let bad_index = br#"{"weight_map":{"a":"missing.safetensors"}}"#;
        let file = invalid
            .versions
            .get_mut(&invalid.latest)
            .unwrap()
            .files
            .iter_mut()
            .find(|file| file.id == "encoder_index")
            .unwrap();
        file.sha256 = hex::encode(Sha256::digest(bad_index));
        file.size_bytes = bad_index.len() as u64;
        assert!(
            install_with(&invalid, &root, &server, &catalog, |file, path| {
                std::fs::write(
                    path,
                    if file.id == "encoder_index" {
                        bad_index.as_slice()
                    } else {
                        fixture_bytes(file)
                    },
                )?;
                Ok(())
            })
            .is_err()
        );
        assert!(!catalog.exists());
        for file in &model.versions[&model.latest].files {
            assert!(
                !bundle_path(
                    &root
                        .join("models")
                        .join(model.install_dir.as_deref().unwrap()),
                    file
                )
                .exists()
            );
        }
        install_with(&model, &root, &server, &catalog, |file, path| {
            std::fs::write(path, fixture_bytes(file))?;
            Ok(())
        })
        .unwrap();
        let loaded = crate::config::ModelRegistry::from_files(&server, &catalog).unwrap();
        let installed = loaded
            .models
            .iter()
            .find(|entry| entry.id == model.id)
            .unwrap();
        let encoder = Path::new(installed.text_encoder_path.as_ref().unwrap());
        assert!(encoder.join("model.safetensors.index.json").is_file());
        assert!(encoder.join("model-00004-of-00004.safetensors").is_file());
        install_with(&model, &root, &server, &catalog, |_, _| {
            panic!("verified bundle should be reused")
        })
        .unwrap();
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn migrated_model_keeps_catalog_settings_when_installed() {
        let configured: crate::schema::CatalogFile =
            serde_json::from_slice(include_bytes!("../config/catalog.json")).unwrap();
        for mut model in parse(include_bytes!("../registry/models.json"))
            .unwrap()
            .into_iter()
            .filter(|entry| {
                entry.catalog.is_some()
                    && configured.models.iter().any(|model| model.id == entry.id)
            })
        {
            let (root, _, bytes) = fixture();
            for file in &mut model.versions.get_mut(&model.latest).unwrap().files {
                let contents = fixture_bytes(file);
                file.sha256 = hex::encode(Sha256::digest(contents));
                file.size_bytes = contents.len() as u64;
            }
            let server = root.join("config/server.json");
            let catalog = root.join("config/catalog.json");
            let _ = bytes;
            install_with(&model, &root, &server, &catalog, |file, path| {
                std::fs::write(path, fixture_bytes(file))?;
                Ok(())
            })
            .unwrap();
            let installed: crate::schema::CatalogFile =
                serde_json::from_slice(&std::fs::read(&catalog).unwrap()).unwrap();
            let actual = serde_json::to_value(
                installed
                    .models
                    .iter()
                    .find(|entry| entry.id == model.id)
                    .unwrap(),
            )
            .unwrap();
            let original = serde_json::to_value(
                configured
                    .models
                    .iter()
                    .find(|entry| entry.id == model.id)
                    .unwrap(),
            )
            .unwrap();
            for field in [
                "id",
                "name",
                "description",
                "tasks",
                "capabilities",
                "engine",
                "sampling",
                "audio_operations",
                "tool_call_support",
                "structured_output_support",
                "image_reference_checks",
            ] {
                assert_eq!(actual[field], original[field], "{}: {field}", model.id);
            }
            for field in ["params", "bits_per_weight"] {
                assert_eq!(
                    actual["local"][field], original["local"][field],
                    "{}: local.{field}",
                    model.id
                );
            }
            if installed.models.iter().any(|entry| {
                entry.id == model.id
                    && entry.engine.as_ref().is_some_and(|engines| {
                        engines.plan().iter().any(|kind| {
                            matches!(
                                kind,
                                crate::config::EngineKind::LlamaServer
                                    | crate::config::EngineKind::LlamaServerPrism
                            )
                        })
                    })
            }) {
                assert!(
                    actual["local"]["context_length"]
                        .as_u64()
                        .is_some_and(|tokens| tokens > 0)
                );
            } else {
                assert_eq!(
                    actual["local"]["gpu_layers"],
                    original["local"]["gpu_layers"]
                );
            }
            if model.id == "moss-image-sft-5.1b-q8-0" {
                assert_eq!(
                    actual["local"]["args"].as_str().unwrap(),
                    original["local"]["args"]
                        .as_str()
                        .unwrap()
                        .split(" --tokenizer ")
                        .next()
                        .unwrap()
                );
                assert!(
                    actual["extra"]["tokenizer_path"]
                        .as_str()
                        .unwrap()
                        .ends_with("tokenizer.json")
                );
            } else {
                assert_eq!(
                    actual["local"]["args"], original["local"]["args"],
                    "{}: local.args",
                    model.id
                );
            }
            if !original["extra"].is_null() {
                assert_eq!(
                    actual["extra"]["max_resolution"],
                    original["extra"]["max_resolution"]
                );
            }
            if model.id == "z-image" {
                assert!(actual["extra"]["lora"].is_null());
                assert!(!original["extra"]["lora"].as_array().unwrap().is_empty());
            }
            std::fs::remove_dir_all(root).unwrap();
        }
    }

    #[test]
    fn installs_in_the_configured_model_store() {
        let (root, model, contents) = fixture();
        let server = root.join("config/server.json");
        let catalog = root.join("config/catalog.json");
        let model_store = root.join("shared-store");
        std::fs::create_dir_all(server.parent().unwrap()).unwrap();
        let config = crate::schema::ServerFile {
            schema_version: crate::schema::SCHEMA_VERSION,
            server: crate::config::ServerConfig {
                model_install_root: Some(model_store.clone()),
                ..Default::default()
            },
            bundled_defaults: None,
        };
        std::fs::write(&server, serde_json::to_vec(&config).unwrap()).unwrap();
        std::fs::write(
            &catalog,
            serde_json::json!({"schema_version": crate::schema::SCHEMA_VERSION, "models": []})
                .to_string(),
        )
        .unwrap();
        let installed = install_with(&model, &root, &server, &catalog, |_, path| {
            std::fs::write(path, contents)?;
            Ok(())
        })
        .unwrap();
        assert!(installed.starts_with(std::fs::canonicalize(&model_store).unwrap()));
        assert!(!root.join("models").exists());
        assert_eq!(std::fs::read(&installed).unwrap(), contents);
        let store_root = model_store.canonicalize().unwrap();
        let relative = installed.strip_prefix(store_root).unwrap();
        let mut saved: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&catalog).unwrap()).unwrap();
        saved["models"][0]["local"]["path"] = serde_json::json!(model_store.join(relative));
        std::fs::write(&catalog, serde_json::to_vec(&saved).unwrap()).unwrap();
        let reused = install_with(&model, &root, &server, &catalog, |_, _| {
            panic!("verified weights must be reused")
        })
        .unwrap();
        assert_eq!(reused, installed);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn installs_and_registers_a_verified_model_and_retries_idempotently() {
        let (root, model, bytes) = fixture();
        let server = root.join("config/server.json");
        let catalog = root.join("config/catalog.json");
        let path = install_with(&model, &root, &server, &catalog, |_, path| {
            std::fs::write(path, bytes)?;
            Ok(())
        })
        .unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
        let registry = crate::config::ModelRegistry::from_files(&server, &catalog).unwrap();
        assert!(registry.models.iter().any(|entry| entry.id == model.id));
        let again = install_with(&model, &root, &server, &catalog, |_, _| {
            panic!("must reuse verified model")
        })
        .unwrap();
        assert_eq!(again, path);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn observed_install_honors_cancellation_before_downloading() {
        let (root, model, _) = fixture();
        let server = root.join("config/server.json");
        let catalog = root.join("config/catalog.json");
        let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
        let error = install_observed(&model, &root, &server, &catalog, cancel, |_| {}).unwrap_err();
        assert!(format!("{error:#}").to_lowercase().contains("cancel"));
        assert!(!server.exists());
        assert!(!catalog.exists());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn rejects_bad_download_and_preserves_conflicting_file() {
        let (root, model, _bytes) = fixture();
        let server = root.join("config/server.json");
        let catalog = root.join("config/catalog.json");
        assert!(
            install_with(&model, &root, &server, &catalog, |_, path| {
                std::fs::write(path, b"GGUF bad")?;
                Ok(())
            })
            .is_err()
        );
        assert!(!server.exists() && !catalog.exists());
        let target = root
            .join("models")
            .join(model.install_dir.as_deref().unwrap())
            .join(&model.versions[&model.latest].files[0].filename);
        std::fs::write(&target, b"keep this").unwrap();
        assert!(
            install_with(&model, &root, &server, &catalog, |_, _| panic!(
                "must not download"
            ))
            .is_err()
        );
        assert_eq!(std::fs::read(&target).unwrap(), b"keep this");
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn catalog_changes_during_download_are_preserved() {
        let (root, model, bytes) = fixture();
        let server = root.join("config/server.json");
        let catalog = root.join("config/catalog.json");
        std::fs::create_dir_all(server.parent().unwrap()).unwrap();
        let server_data = crate::schema::ServerFile {
            schema_version: crate::schema::SCHEMA_VERSION,
            server: crate::config::ServerConfig::default(),
            bundled_defaults: None,
        };
        std::fs::write(&server, serde_json::to_vec(&server_data).unwrap()).unwrap();
        std::fs::write(&catalog, br#"{"schema_version":3,"models":[]}"#).unwrap();
        let changed = br#"{"schema_version":3,"models":[],"roles":{}}"#;
        assert!(
            install_with(&model, &root, &server, &catalog, |_, path| {
                std::fs::write(path, bytes)?;
                std::fs::write(&catalog, changed)?;
                Ok(())
            })
            .is_err()
        );
        assert_eq!(std::fs::read(&catalog).unwrap(), changed);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn existing_catalog_is_extended_and_original_is_preserved() {
        let (root, model, bytes) = fixture();
        let server = root.join("config/server.json");
        let catalog = root.join("config/catalog.json");
        std::fs::create_dir_all(server.parent().unwrap()).unwrap();
        let server_data = crate::schema::ServerFile {
            schema_version: crate::schema::SCHEMA_VERSION,
            server: crate::config::ServerConfig::default(),
            bundled_defaults: None,
        };
        std::fs::write(&server, serde_json::to_vec(&server_data).unwrap()).unwrap();
        let original = br#"{"schema_version":3,"models":[],"roles":{},"aliases":{}}"#;
        std::fs::write(&catalog, original).unwrap();
        install_with(&model, &root, &server, &catalog, |_, path| {
            std::fs::write(path, bytes)?;
            Ok(())
        })
        .unwrap();
        let registry = crate::config::ModelRegistry::from_files(&server, &catalog).unwrap();
        assert_eq!(registry.models.len(), 1);
        assert!(
            std::fs::read_dir(catalog.parent().unwrap())
                .unwrap()
                .filter_map(Result::ok)
                .any(|e| e
                    .file_name()
                    .to_string_lossy()
                    .starts_with(".rune-catalog-backup-")
                    && std::fs::read(e.path()).unwrap() == original)
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn legacy_config_and_conflicting_model_ids_are_not_replaced() {
        let (root, model, _bytes) = fixture();
        let config = root.join("config");
        let server = config.join("server.json");
        let catalog = config.join("catalog.json");
        std::fs::create_dir_all(&config).unwrap();
        std::fs::write(config.join("models.json"), b"legacy").unwrap();
        assert!(
            install_with(&model, &root, &server, &catalog, |_, _| panic!(
                "must not download"
            ))
            .is_err()
        );
        assert_eq!(
            std::fs::read(config.join("models.json")).unwrap(),
            b"legacy"
        );
        std::fs::remove_file(config.join("models.json")).unwrap();
        let server_data = crate::schema::ServerFile {
            schema_version: crate::schema::SCHEMA_VERSION,
            server: crate::config::ServerConfig::default(),
            bundled_defaults: None,
        };
        std::fs::write(&server, serde_json::to_vec(&server_data).unwrap()).unwrap();
        let contents = serde_json::json!({"schema_version":3,"models":[{"id":model.id,"name":"Existing", "capabilities":["Chat"], "engine":["llama-server"], "local":{"path":"existing.gguf"}}]});
        let original = serde_json::to_vec(&contents).unwrap();
        std::fs::write(&catalog, &original).unwrap();
        assert!(
            install_with(&model, &root, &server, &catalog, |_, _| panic!(
                "must not download"
            ))
            .is_err()
        );
        assert_eq!(std::fs::read(&catalog).unwrap(), original);
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn bundled_local_entries_are_valid() {
        for document in [
            include_str!("../registry/models.json"),
            crate::registry_document::MODELS,
        ] {
            let models = parse(document.as_bytes()).unwrap();
            for (legacy, filename) in [
                ("qwen3.5-0.8b", "Qwen3.5-0.8B-BF16.gguf"),
                ("qwen3.5-4b-q4", "Qwen3.5-4B-Q4_K_M.gguf"),
            ] {
                let model = resolve_installable_model(&models, legacy).unwrap();
                assert_eq!(model.id, canonical_local_model_id(legacy));
                assert!(
                    model.versions[&model.latest]
                        .files
                        .iter()
                        .any(|file| file.id == "model" && file.filename == filename)
                );
            }
        }
    }
    #[test]
    fn bad_integrity_and_release_order_are_rejected() {
        let mut value: serde_json::Value =
            serde_json::from_slice(include_bytes!("../registry/models.json")).unwrap();
        let model = &mut value["local_models"][0];
        let latest = model["latest"].as_str().unwrap().to_owned();
        model["versions"][&latest]["files"][0]["sha256"] = "bad".into();
        assert!(parse_strict(&serde_json::to_vec(&value).unwrap()).is_err());
    }
    #[test]
    fn model_identifiers_allow_catalog_dots_but_not_path_components() {
        assert!(valid_model_id("qwen3.5-0.8b-bf16"));
        for invalid in [
            "../model",
            "..",
            ".hidden",
            "foo..bar",
            "foo.",
            "model/name",
            "MODEL",
        ] {
            assert!(!valid_model_id(invalid), "{invalid}");
        }
    }
    #[test]
    fn unsupported_entries_are_skipped_without_losing_the_rest() {
        let mut value: serde_json::Value =
            serde_json::from_slice(include_bytes!("../registry/models.json")).unwrap();
        let total = value["local_models"].as_array().unwrap().len();
        let mut broken = value["local_models"][0].clone();
        broken["id"] = "broken-entry".into();
        broken["format"] = "unsupported".into();
        value["local_models"].as_array_mut().unwrap().push(broken);
        let bytes = serde_json::to_vec(&value).unwrap();
        let loaded = parse(&bytes).unwrap();
        assert!(loaded.iter().all(|model| model.id != "broken-entry"));
        assert_eq!(
            loaded.len() + parse_entries(&bytes).unwrap().skipped.len(),
            total + 1
        );
        assert!(parse_strict(&bytes).is_err());
        let first = value["local_models"][0].clone();
        value["local_models"].as_array_mut().unwrap().push(first);
        assert!(parse(&serde_json::to_vec(&value).unwrap()).is_err());
    }

    #[test]
    fn every_installable_registry_model_installs_from_its_verified_files() {
        let models = bundled().unwrap();
        assert!(
            models
                .iter()
                .any(|model| model.id == "mmbert32k-intent-classifier-merged")
        );
        let legacy = parse_listing(include_bytes!("../registry/models.json")).unwrap();
        for id in [
            crate::inference::engines::gnm::MODEL_ID,
            "realdenseface-vitb",
            "moss-image-sft-uncensored",
            "h3-image-sentinel7-3482304",
            "ternary-bonsai-2.5-27b-q2-0",
            "krea-2-raw-12b-q4-k-m",
            "krea-2-nsfw-v5",
            "inkling-2-mini-26.4b-iq4-nl",
            "paddleocr-vl-1.6-0.9b-bf16",
            "kokoro-82m-q8-0",
            "qwen3-reranker-0.6b-q4-k-m",
            "silero-vad",
            "sherpa-onnx-kws-zipformer-gigaspeech-3.3m-int8",
        ] {
            assert!(
                models.iter().any(|model| model.id == id),
                "{id} missing in v2"
            );
            assert!(
                !legacy.iter().any(|model| model.id == id),
                "{id} found in v1"
            );
        }
        assert!(models.iter().chain(&legacy).all(|model| {
            model
                .resolve_variant("scadcoder-qwen3.5-9b-v11-q5-k-m")
                .is_none()
        }));
        let install_fixture =
            |mut model: LocalModel, root: &Path, server: &Path, catalog: &Path| {
                for file in &mut model.versions.get_mut(&model.latest).unwrap().files {
                    let contents = fixture_bytes(file);
                    file.sha256 = hex::encode(Sha256::digest(contents));
                    file.size_bytes = contents.len() as u64;
                }
                install_with(&model, root, server, catalog, |file, path| {
                    std::fs::write(path, fixture_bytes(file))?;
                    Ok(())
                })
                .unwrap_or_else(|error| panic!("{} failed to install: {error:#}", model.id))
            };
        for model in &models {
            let (root, _, _) = fixture();
            let server = root.join("config/server.json");
            let catalog = root.join("config/catalog.json");
            let adapter_base = model
                .catalog
                .as_ref()
                .and_then(|cfg| cfg.image_adapter.as_ref())
                .map(|adapter| {
                    models
                        .iter()
                        .find(|base| base.id == adapter.base_model)
                        .unwrap()
                });
            if let Some(base) = adapter_base {
                let base_path = install_fixture(base.clone(), &root, &server, &catalog);
                let adapter_path = install_fixture(model.clone(), &root, &server, &catalog);
                let updated: serde_json::Value =
                    serde_json::from_slice(&std::fs::read(&catalog).unwrap()).unwrap();
                let entries = updated["models"].as_array().unwrap();
                let original = entries.iter().find(|entry| entry["id"] == base.id).unwrap();
                let variant = entries
                    .iter()
                    .find(|entry| entry["id"] == model.id)
                    .unwrap();
                assert_eq!(variant["local"]["path"], serde_json::json!(base_path));
                assert_eq!(
                    variant["extra"]["lora"][0]["path"],
                    serde_json::json!(adapter_path)
                );
                assert!(original["extra"]["lora"].is_null());
                assert_eq!(
                    variant["extra"]["text_encoder_path"],
                    original["extra"]["text_encoder_path"]
                );
                assert_eq!(
                    install_fixture(model.clone(), &root, &server, &catalog),
                    adapter_path
                );
            } else {
                install_fixture(model.clone(), &root, &server, &catalog);
            }
            if model.id == "inkling-2-mini-26.4b-iq4-nl" {
                let catalog: serde_json::Value =
                    serde_json::from_slice(&std::fs::read(&catalog).unwrap()).unwrap();
                let entry = catalog["models"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|entry| entry["id"] == model.id)
                    .unwrap();
                assert!(entry["extra"]["llama_backend"].is_null());
                assert!(
                    entry["local"]["context_length"]
                        .as_u64()
                        .is_some_and(|tokens| tokens > 0)
                );
                assert_eq!(entry["tool_call_support"]["status"], "supported");
            }
            std::fs::remove_dir_all(root).unwrap();
        }
    }

    #[test]
    fn test_model_family_and_parameter_display_and_nested_schema() {
        let json = r#"{
            "id": "qwen3.5-9b",
            "name": "Qwen3.5 9B",
            "description": "9B model",
            "license": "Apache-2.0",
            "source_url": "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF",
            "engine": "llama-server",
            "format": "gguf",
            "capabilities": ["Chat"],
            "latest": "main",
            "family": "Qwen 3.5",
            "param_count": "9B",
            "score_range": { "min": 45.5, "max": 85.0 },
            "quantizations": [
                {
                    "name": "Q4_K_M",
                    "bits_per_weight": 4.5,
                    "size_bytes": 5500000000,
                    "note": "Sweet spot for 16GB GPUs",
                    "supported_thinking": [
                        { "effort": "low", "score": 73.5, "index_name": "Artificial Analysis Intelligence Index", "tokens_per_second": 28.0, "budget_tokens": 1024 },
                        { "effort": "high", "score": 83.2, "index_name": "Artificial Analysis Intelligence Index", "tokens_per_second": 11.0, "budget_tokens": 16384 }
                    ]
                },
                {
                    "name": "Q8_0",
                    "bits_per_weight": 8.5,
                    "size_bytes": 9800000000
                }
            ],
            "variants": [
                {
                    "param_count": "0.8B",
                    "id": "qwen3.5-0.8b-bf16",
                    "params": 873000000,
                    "score_range": { "min": 45.5, "max": 53.0 },
                    "quantizations": [
                        {
                            "name": "Q4_K_M",
                            "bits_per_weight": 4.5,
                            "size_bytes": 550000000,
                            "supported_thinking": [
                                { "effort": "low", "score": 45.5, "tokens_per_second": 58.0 }
                            ]
                        }
                    ]
                }
            ],
            "versions": {
                "main": {
                    "release_number": 1,
                    "files": [
                        {
                            "id": "model",
                            "filename": "model.gguf",
                            "url": "https://huggingface.co/example",
                            "sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
                            "size_bytes": 5500000000
                        }
                    ]
                }
            }
        }"#;

        let model: LocalModel = serde_json::from_str(json).unwrap();
        assert_eq!(model.family_name(), "Qwen 3.5");
        assert_eq!(model.parameter_count_display(), "9B");
        assert_eq!(model.score_range.as_ref().unwrap().min, 45.5);
        assert_eq!(model.score_range.as_ref().unwrap().max, 85.0);
        assert_eq!(model.quantizations.len(), 2);
        assert_eq!(model.quantizations[0].name, "Q4_K_M");
        assert_eq!(model.quantizations[0].supported_thinking.len(), 2);
        assert_eq!(model.quantizations[0].supported_thinking[0].effort, "low");
        assert_eq!(model.quantizations[0].supported_thinking[0].score, 73.5);
        assert_eq!(model.variants.len(), 1);
        assert_eq!(model.variants[0].param_count, "0.8B");
        assert_eq!(model.variants[0].score_range.as_ref().unwrap().max, 53.0);
        assert_eq!(
            model.variants[0].quantizations[0].supported_thinking[0].score,
            45.5
        );
    }
}
