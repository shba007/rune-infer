use super::{File, LocalModel, Version};
use anyhow::{Context, Result, ensure};
use std::{
    collections::HashSet,
    path::{Path, PathBuf},
};

fn is_gnm_model(model: &LocalModel) -> bool {
    use crate::inference::engines::gnm;
    model.id == gnm::MODEL_ID
        && model.engine == crate::config::EngineKind::Gnm.as_str()
        && model.format == "npz"
        && model.capabilities == [gnm::CAPABILITY]
}

pub(super) fn is_dense_face_model(model: &LocalModel) -> bool {
    model.engine == "onnx"
        && model.format == "onnx"
        && model.capabilities == ["Vision", "Pose Estimation"]
        && image_model_task(model).is_none()
}

/// The task of a reviewed ONNX model that reads one picture (see `onnx::image_model_task`).
pub(super) fn image_model_task(model: &LocalModel) -> Option<&'static str> {
    if model.engine != "onnx" || model.format != "onnx" {
        return None;
    }
    crate::inference::engines::onnx::image_model_task(&model.id, &model.catalog.as_ref()?.extra)
}

pub(super) fn is_needle_model(model: &LocalModel) -> bool {
    model.engine == crate::config::EngineKind::Needle.as_str()
        && model.format == "cact"
        && model.capabilities == ["Tool Call"]
}

pub(super) fn supports_model(model: &LocalModel) -> bool {
    matches!(
        model.engine.as_str(),
        "llama-server" | "llama-server-prism" | "nemo-speech" | "audio-cpp" | "sd-server"
    ) && model.format == "gguf"
        || (model.engine == "litert"
            && model.format == "tflite"
            && model.capabilities == ["Depth Estimation"])
        || (model.engine == "basalt" && model.format == "basalt")
        || (model.engine == crate::inference::engines::speech::NAME && model.format == "gguf")
        || (model.engine == crate::inference::engines::trellis::NAME && model.format == "gguf")
        || (model.engine == "onnx"
            && model.format == "onnx"
            && (model.capabilities == ["Portrait Matting"]
                || model.capabilities == ["Nlu"]
                || model.capabilities == ["Moderation"]
                || model.capabilities == ["Prompted Segmentation"]
                || model.capabilities == ["Voice Activity Detection"]))
        || (model.engine == "sherpa-onnx"
            && model.format == "onnx"
            && model.capabilities == ["Wake Word Detection"])
        || is_dense_face_model(model)
        || image_model_task(model).is_some()
        || is_needle_model(model)
        || is_gnm_model(model)
        || (model.engine == "sd-server"
            && model.format == "safetensors"
            && model.catalog.as_ref().is_some_and(|catalog| {
                catalog.image_adapter.is_some() || model.capabilities == ["Image Upscale"]
            }))
}

pub(super) fn validate_model(model: &LocalModel) -> Result<()> {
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
    if let Some((_, sha256)) = model
        .catalog
        .as_ref()
        .filter(|_| image_model_task(model).is_some())
        .and_then(|catalog| crate::inference::engines::onnx::score_companion(&catalog.extra))
    {
        ensure!(
            latest.files.iter().any(|file| file.id == "score_weights"
                && file.sha256.eq_ignore_ascii_case(&sha256)),
            "Score weights must match the checksum in the recipe"
        );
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
                        || (model.engine == "litert" && file.filename.ends_with(".tflite"))
                        || file.filename.ends_with(".onnx")
                        || (is_needle_model(model) && file.filename.ends_with(".cact"))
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
            if !(file.url.is_empty()
                && (is_dense_face_model(model)
                    || image_model_task(model).is_some()
                    || model.engine == "litert")
                && file.id == "model")
            {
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

pub(super) fn encoder_directory_file(file: &File) -> bool {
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

pub(super) fn validate_encoder_index(version: &Version, index_path: &Path) -> Result<()> {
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

pub(super) fn capabilities_are(capabilities: &[String], primary: &str) -> bool {
    match capabilities {
        [a] => a == primary,
        [a, b] => (a == primary && b == "Audio") || (a == "Audio" && b == primary),
        _ => false,
    }
}

pub(super) fn validate_bundle(model: &LocalModel, version: &Version) -> Result<()> {
    if model.engine == "litert" {
        ensure!(
            matches!(version.files.as_slice(), [file] if file.id=="model" && file.filename.ends_with(".tflite"))
                && model
                    .catalog
                    .as_ref()
                    .is_some_and(|c| c.tasks == ["image-to-depth"]),
            "LiteRT depth requires a single TFLite model"
        );
        return Ok(());
    }
    if let Some(task) = image_model_task(model) {
        let catalog = model.catalog.as_ref().context("Missing catalog metadata")?;
        let score = crate::inference::engines::onnx::score_companion(&catalog.extra);
        let main = version
            .files
            .iter()
            .find(|file| file.id == "model" && file.filename.ends_with(".onnx"));
        ensure!(
            catalog.tasks == [task],
            "ONNX image model requires the task {task}"
        );
        ensure!(
            main.is_some()
                && version.files.len() == 1 + usize::from(score.is_some())
                && score.is_none_or(|(name, _)| version
                    .files
                    .iter()
                    .any(|file| file.id == "score_weights" && file.filename == name)),
            "ONNX image model requires one ONNX file and its reviewed companion"
        );
        return Ok(());
    }
    if is_needle_model(model) {
        ensure!(
            matches!(version.files.as_slice(), [file] if file.id == "model" && file.filename.ends_with(".cact"))
                && model
                    .catalog
                    .as_ref()
                    .is_some_and(|catalog| catalog.tasks == ["text-to-text"]),
            "Needle requires a single .cact model"
        );
        return Ok(());
    }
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
    if model.capabilities == ["Image Upscale"] {
        ensure!(
            model.engine == "sd-server"
                && matches!(model.format.as_str(), "safetensors" | "gguf")
                && version.files.len() == 2
                && version.files[0].filename != version.files[1].filename
                && [
                    ("model", format!(".{}", model.format)),
                    ("vae", ".safetensors".into())
                ]
                .iter()
                .all(|(role, extension)| version
                    .files
                    .iter()
                    .any(|f| f.id == *role && f.filename.ends_with(extension.as_str()))),
            "Image Upscale requires a transformer and VAE"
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
    let nlu = model.capabilities == ["Nlu"] || model.capabilities == ["Moderation"];
    let sam = model.capabilities == ["Prompted Segmentation"];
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
            || sam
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
        || sam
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
            (4..=5).contains(&version.files.len())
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
                            && (catalog.tasks == ["text-to-text", "text-image-to-text"]
                                // Video reaches Basalt as sampled frames.
                                || catalog.tasks
                                    == [
                                        "text-to-text",
                                        "text-image-to-text",
                                        "text-video-to-text",
                                        "text-image-video-to-text",
                                    ]))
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
            model.engine == "sherpa-onnx" && model.format == "onnx",
            "Wake word detection requires a sherpa-onnx model"
        );
    } else if matting || vad {
        ensure!(
            model.engine == "onnx" && model.format == "onnx" && version.files.len() == 1,
            "Portrait matting and voice activity detection require one ONNX model"
        );
    } else if nlu || sam {
        ensure!(
            model.engine == "onnx" && model.format == "onnx" && version.files.len() == 2,
            "ONNX model requires its reviewed companion"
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
                matches!(
                    file.id.as_str(),
                    "model" | "decoder" | "joiner" | "tokens" | "bpe_model"
                )
            } else if dense_face {
                matches!(file.id.as_str(), "model" | "uv_asset")
            } else if sam {
                matches!(file.id.as_str(), "model" | "decoder")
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
                    _ if matting || sam || nlu || vad || wake_word || dense_face =>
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
            && (!sam || roles.contains(&"decoder".to_string()))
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
