use super::Profile;
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{collections::HashMap, sync::LazyLock};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ModelMetadata<'a> {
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

pub(super) fn data() -> &'static ModelMetadata<'static> {
    static DATA: LazyLock<ModelMetadata<'static>> = LazyLock::new(|| {
        let registry: BundledRegistry<'_> = serde_json::from_str(crate::registry_document::MODELS)
            .expect("invalid bundled ONNX model metadata");
        registry.extensions.onnx
    });
    &DATA
}

pub(super) struct ReviewedModels {
    pub(super) profiles_by_hash: HashMap<String, Profile>,
    #[cfg(any(windows, test))]
    pub(super) nlu_tokenizer_sha: String,
    #[cfg(any(windows, test))]
    pub(super) nlu_max_input_tokens: usize,
    #[cfg(any(windows, test))]
    pub(super) wake_word_frontend: [crate::model_registry::File; 2],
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
    let mut profiles_by_hash = HashMap::new();
    #[cfg(any(windows, test))]
    let mut nlu = None;
    #[cfg(any(windows, test))]
    let mut wake_word_frontend = None;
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
        #[cfg(any(windows, test))]
        if profile == Profile::Nlu {
            let limit = model
                .catalog
                .and_then(|catalog| catalog.max_context_length)
                .filter(|&value| value > 0)
                .context("missing NLU context limit")?;
            ensure!(
                nlu.replace((
                    artifact("tokenizer")?.sha256.to_ascii_lowercase(),
                    limit as usize
                ))
                .is_none(),
                "duplicate reviewed NLU model"
            );
        }
        #[cfg(any(windows, test))]
        if profile == Profile::WakeWord {
            use crate::model_registry::{WAKE_WORD_EMBEDDING_ROLE, WAKE_WORD_MEL_ROLE};
            ensure!(
                wake_word_frontend
                    .replace([
                        artifact(WAKE_WORD_MEL_ROLE)?.clone(),
                        artifact(WAKE_WORD_EMBEDDING_ROLE)?.clone(),
                    ])
                    .is_none(),
                "duplicate reviewed wake word profile"
            );
        }
    }
    #[cfg(any(windows, test))]
    let (nlu_tokenizer_sha, nlu_max_input_tokens) = nlu.context("missing reviewed NLU profile")?;
    Ok(ReviewedModels {
        profiles_by_hash,
        #[cfg(any(windows, test))]
        nlu_tokenizer_sha,
        #[cfg(any(windows, test))]
        nlu_max_input_tokens,
        #[cfg(any(windows, test))]
        wake_word_frontend: wake_word_frontend.context("missing reviewed wake word profile")?,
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
            Profile::Nlu,
            Profile::Vad,
            Profile::WakeWord,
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
        assert!(
            reviewed()
                .wake_word_frontend
                .iter()
                .all(|file| file.sha256.len() == 64)
        );
    }
}
