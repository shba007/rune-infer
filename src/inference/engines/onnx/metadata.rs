use super::Profile;
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{collections::HashMap, sync::LazyLock};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ModelMetadata<'a> {
    pub(super) gliguard: GuardConfig,
    #[serde(borrow)]
    profiles: HashMap<&'a str, Profile>,
    #[serde(borrow)]
    pub(super) coco_labels: Vec<&'a str>,
    #[serde(borrow)]
    pub(super) coco_keypoints: Vec<&'a str>,
    #[serde(borrow)]
    pub(super) dota_labels: Vec<&'a str>,
    #[serde(borrow)]
    pub(super) ade20k_labels: Vec<&'a str>,
    #[serde(borrow)]
    pub(super) nlu_labels: Vec<&'a str>,
}

#[derive(Deserialize)]
struct BundledRegistry<'a> {
    #[serde(borrow)]
    extensions: Extensions<'a>,
}

#[derive(Deserialize)]
struct Extensions<'a> {
    #[serde(borrow)]
    onnx: ModelMetadata<'a>,
}

impl ModelMetadata<'_> {
    pub(super) fn profile(&self, id: &str) -> Option<Profile> {
        self.profiles.get(id).copied()
    }
}

pub(super) fn data() -> &'static ModelMetadata<'static> {
    static DATA: LazyLock<ModelMetadata<'static>> = LazyLock::new(|| {
        let registry: BundledRegistry<'_> = serde_json::from_str(crate::registry_document::MODELS)
            .expect("invalid bundled ONNX model metadata");
        registry.extensions.onnx
    });
    &DATA
}

#[derive(Deserialize)]
pub(super) struct GuardConfig {
    pub word_pattern: String,
    pub tasks: Vec<GuardTask>,
}
#[derive(Deserialize)]
pub(super) struct GuardTask {
    pub name: String,
    pub labels: Vec<String>,
    pub activation: String,
    pub threshold: f64,
    pub benign_labels: Vec<String>,
}
pub(super) struct ReviewedModels {
    pub(super) companions: HashMap<Profile, (String, String)>,
    pub(super) profiles_by_hash: HashMap<String, Profile>,
    #[cfg(any(windows, target_os = "linux", test))]
    pub(super) nlu_tokenizer_sha: String,
    #[cfg(any(windows, target_os = "linux", test))]
    pub(super) nlu_max_input_tokens: usize,
}

pub(super) fn reviewed() -> &'static ReviewedModels {
    static REVIEWED: LazyLock<ReviewedModels> = LazyLock::new(|| {
        load_reviewed().expect("ONNX profiles must reference reviewed bundled model artifacts")
    });
    &REVIEWED
}

fn load_reviewed() -> Result<ReviewedModels> {
    let listing = crate::model_registry::bundled_listing()?;
    let metadata = data();
    let mut companions = HashMap::new();
    let mut profiles_by_hash = HashMap::new();
    #[cfg(any(windows, target_os = "linux", test))]
    let mut nlu = None;
    for (&id, &profile) in &metadata.profiles {
        let model = listing
            .iter()
            .find_map(|entry| entry.resolve_variant(id))
            .with_context(|| format!("missing ONNX registry model {id}"))?;
        ensure!(
            model.engine == "onnx" && model.format == "onnx",
            "{id} must be an ONNX model"
        );
        let files = &model
            .versions
            .get(&model.latest)
            .with_context(|| format!("missing ONNX release for {id}"))?
            .files;
        let artifact = |role| -> Result<&crate::model_registry::File> {
            let mut matches = files.iter().filter(|file| file.id == role);
            let file = matches
                .next()
                .with_context(|| format!("missing {role} for {id}"))?;
            let sha = &file.sha256;
            ensure!(
                matches.next().is_none()
                    && sha.len() == 64
                    && sha.bytes().all(|b| b.is_ascii_hexdigit()),
                "invalid {role} checksum for {id}"
            );
            Ok(file)
        };
        ensure!(
            profile != Profile::Recipe
                && profiles_by_hash
                    .insert(artifact("model")?.sha256.to_ascii_lowercase(), profile)
                    .is_none(),
            "duplicate or invalid ONNX profile for {id}"
        );
        #[cfg(any(windows, target_os = "linux", test))]
        if matches!(profile, Profile::Sam | Profile::GliGuard) {
            let f = artifact(if profile == Profile::Sam {
                "decoder"
            } else {
                "tokenizer"
            })?;
            companions.insert(profile, (f.filename.clone(), f.sha256.clone()));
        }
        #[cfg(any(windows, target_os = "linux", test))]
        if profile == Profile::Nlu {
            let limit = crate::config::defaults().nlu_max_input_tokens.get();
            ensure!(
                nlu.replace((artifact("tokenizer")?.sha256.to_ascii_lowercase(), limit))
                    .is_none(),
                "duplicate reviewed NLU model"
            );
        }
    }
    #[cfg(any(windows, target_os = "linux", test))]
    let (nlu_tokenizer_sha, nlu_max_input_tokens) = nlu.context("missing reviewed NLU profile")?;
    Ok(ReviewedModels {
        companions,
        profiles_by_hash,
        #[cfg(any(windows, target_os = "linux", test))]
        nlu_tokenizer_sha,
        #[cfg(any(windows, target_os = "linux", test))]
        nlu_max_input_tokens,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundled_metadata_matches_supported_tensor_contracts() {
        let expected = [
            Profile::Detection,
            Profile::Pose,
            Profile::Segmentation,
            Profile::Oriented,
            Profile::Semantic,
            Profile::Matting,
            Profile::AlphaMatting,
            Profile::Sam,
            Profile::GliGuard,
            Profile::Nlu,
            Profile::Vad,
        ];
        let profiles = &reviewed().profiles_by_hash;
        assert_eq!(profiles.len(), expected.len());
        for profile in expected {
            assert!(profiles.values().any(|value| *value == profile));
        }
        let metadata = data();
        assert_eq!(metadata.coco_labels.len(), 80);
        assert_eq!(metadata.coco_keypoints.len(), 17);
        assert_eq!(metadata.dota_labels.len(), 15);
        assert_eq!(metadata.ade20k_labels.len(), 150);
        assert_eq!(metadata.nlu_labels.len(), 14);
        assert_eq!(reviewed().nlu_tokenizer_sha.len(), 64);
        assert!(reviewed().nlu_max_input_tokens > 0);
    }
}
