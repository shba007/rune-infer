use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashSet},
    io::Read,
    path::Path,
};

mod install;
#[cfg(test)]
mod tests;
mod validation;

pub(crate) use install::{adopt, bundle_size, unlisted_in_folder};
pub use install::{download_from_folder_for_cli, install, install_observed};
pub(crate) use install::{
    model_install_lock, model_install_root, move_no_replace, read_regular, regular_dir,
    rename_no_replace, update_available, update_observed, write_new,
};
use validation::validate_model;
pub(crate) use validation::{bundle_path, valid_model_id, validate_install_path};

pub use crate::inference::budget::{MachineSweetSpotVerdict, evaluate_machine_sweet_spot};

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
        // A variant without files of its own must not get the files of this model.
        for v in self.variants.iter().filter(|v| v.versions.is_some()) {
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

pub(crate) fn unsupported_entries() -> Result<Vec<(String, String)>> {
    Ok(parse_entries(crate::registry_document::MODELS.as_bytes())?.skipped)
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
    crate::registry_document::fetch(&client, &registry.models_url, registry.max_bytes)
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
    // The registry is read again for every model list, so each model is reported once.
    static REPORTED: std::sync::Mutex<std::collections::BTreeSet<String>> =
        std::sync::Mutex::new(std::collections::BTreeSet::new());
    let mut reported = REPORTED.lock().unwrap_or_else(|poison| poison.into_inner());
    for (id, reason) in &parsed.skipped {
        if reported.insert(format!("{id}: {reason}")) {
            tracing::warn!(model = %id, "Skipping unsupported registry model: {reason}");
        }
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
