use super::install::{install_with, place_with};
use super::validation::validate_bundle;
use super::*;
use sha2::{Digest, Sha256};
use std::{io::Write, path::PathBuf};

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
    let digest = hex::encode(Sha256::digest(bytes));
    for file in &mut model.versions.get_mut(&model.latest).unwrap().files {
        file.size_bytes = bytes.len() as u64;
        file.sha256 = digest.clone();
    }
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
    assert_eq!(entry.tasks, ["text-to-text", "text-image-to-text"]);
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
fn existing_basalt_v2_pack_is_registered_without_redownloading() {
    let (root, _, _) = fixture();
    let mut model = parse_listing(crate::registry_document::MODELS.as_bytes())
        .unwrap()
        .into_iter()
        .find(|model| model.id == "qwen4-35b-a3b-nvfp4")
        .expect("Basalt Qwen4 must be installable");
    assert_eq!(model.unsupported, None);
    let file = &mut model.versions.get_mut(&model.latest).unwrap().files[0];
    let bytes = fixture_bytes(file);
    file.size_bytes = bytes.len() as u64;
    file.sha256 = hex::encode(Sha256::digest(bytes));
    let existing = model_install_root(&root, None)
        .unwrap()
        .join(model.install_dir.as_ref().unwrap())
        .join(&file.filename);
    std::fs::create_dir_all(existing.parent().unwrap()).unwrap();
    std::fs::write(&existing, bytes).unwrap();
    let server = root.join("config/server.json");
    let catalog = root.join("config/catalog.json");
    let installed = install_with(&model, &root, &server, &catalog, |_, _| {
        panic!("verified Basalt pack must be reused")
    })
    .unwrap();
    assert_eq!(installed, existing.canonicalize().unwrap());
    let document: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&catalog).unwrap()).unwrap();
    assert_eq!(document["models"][0]["engine"][0], "basalt");
    assert_eq!(
        document["models"][0]["tasks"],
        serde_json::json!(["text-to-text", "text-image-to-text"])
    );
    assert_eq!(
        document["models"][0]["local"]["context_length"],
        crate::inference::engines::registry::basalt_package()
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
    std::fs::write(&path, crate::registry_document::MODELS.as_bytes()).unwrap();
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
    if file.filename.ends_with(".tflite") {
        return b"0000TFL3fixture";
    }
    use crate::inference::engines::basalt::{PACK_HEADER_SIZE, PACK_SIGNATURE};
    static BASALT_HEADER: [u8; PACK_HEADER_SIZE] = {
        let mut header = [0; PACK_HEADER_SIZE];
        header
            .split_at_mut(PACK_SIGNATURE.len())
            .0
            .copy_from_slice(PACK_SIGNATURE);
        header
    };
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
    } else if file.filename.ends_with(".cact") {
        b"\x84\x2a\xe1\x05fixture"
    } else if file.filename.ends_with(".basalt") {
        &BASALT_HEADER
    } else {
        b"GGUF fixture model bytes"
    }
}

#[test]
fn lfm3_installs_at_registry_path_with_runtime_and_sampling_defaults() {
    let mut model = parse(crate::registry_document::MODELS.as_bytes())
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
fn inkling_installs_in_its_publisher_directory_with_projector() {
    let mut model = bundled()
        .unwrap()
        .into_iter()
        .find(|model| model.id == "inkling-2-mini-26.4b-iq4-nl")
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
        .join("models/ggml-org/Inkling-2-Mini-GGUF");
    assert_eq!(path, dir.join("Inkling-2-Mini-IQ4_NL.gguf"));
    assert!(dir.join("mmproj-Inkling-2-Mini-Q8_0.gguf").exists());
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
    let mut model = parse(crate::registry_document::MODELS.as_bytes())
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
        installed.ends_with("models/ZhengPeng7/BiRefNet-matting/BiRefNet-matting-epoch_100.onnx")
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
fn registry_install_path_rejects_escape_and_conflicting_filenames() {
    let value: serde_json::Value =
        serde_json::from_slice(crate::registry_document::MODELS.as_bytes()).unwrap();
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
    let mut model = parse(crate::registry_document::MODELS.as_bytes())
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
    let first = &model.versions[&model.latest].files[0];
    assert_eq!(
        registered["models"][0]["extra"]["sha256"],
        first.sha256.to_ascii_lowercase(),
        "an install pins the verified hash of the registered file"
    );
    assert_eq!(
        registered["models"][0]["extra"]["size_bytes"],
        first.size_bytes
    );
    assert_eq!(
        crate::inference::budget::model_weights_bytes(path.to_str().unwrap()).unwrap(),
        3 * b"GGUF fixture model bytes".len() as u64,
        "memory budgeting must count every shard, not only the first file"
    );
    std::fs::remove_dir_all(root).unwrap();
}

/// Entries whose upstream file could not be located, so no reviewed hash exists yet. They
/// cannot be installed (an empty checksum is refused); a new entry must never join this list.
const UNHASHED_ENTRIES: &[&str] = &[
    "audio8-asr-infinite-compressed",
    "higgs-audio-v3-tts-4b-q8-0",
    "granite-embedding-multilingual-r2-311m-q4-k-m",
    "ace-step-1.5",
    "dinov2-giant",
];

#[test]
fn every_registry_file_has_a_reviewed_hash_except_the_known_unresolved_entries() {
    fn files(value: &serde_json::Value, owner: &str, bad: &mut Vec<String>) {
        match value {
            serde_json::Value::Object(map) => {
                let owner = map
                    .get("id")
                    .and_then(|id| id.as_str())
                    .filter(|_| map.contains_key("versions"))
                    .unwrap_or(owner);
                if map.contains_key("filename") && map.contains_key("url") {
                    let hash = map
                        .get("sha256")
                        .and_then(|hash| hash.as_str())
                        .unwrap_or("");
                    let valid = hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit());
                    if !valid && !UNHASHED_ENTRIES.contains(&owner) {
                        bad.push(format!("{owner}: {}", map["filename"]));
                    }
                }
                map.values().for_each(|child| files(child, owner, bad));
            }
            serde_json::Value::Array(items) => {
                items.iter().for_each(|child| files(child, owner, bad))
            }
            _ => {}
        }
    }
    let registry: serde_json::Value =
        serde_json::from_str(crate::registry_document::MODELS).unwrap();
    let mut bad = Vec::new();
    files(&registry, "", &mut bad);
    assert!(bad.is_empty(), "registry files without a SHA-256: {bad:?}");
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
        broken(&|v| v.files[2].filename = "split-00003-of-00004.gguf".into()).contains("shard 3")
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
    let mut model = parse(crate::registry_document::MODELS.as_bytes())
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
        crate::registry_document::MODELS,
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
        serde_json::from_slice(crate::registry_document::MODELS.as_bytes()).unwrap();
    let model = value["local_models"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|model| {
            model["latest"].as_str().is_some_and(|latest| {
                model["versions"][latest]["files"]
                    .as_array()
                    .is_some_and(|files| files.iter().any(|file| file["id"] == "projector"))
            })
        })
        .expect("fixture has a vision model with a projector");
    let latest = model["latest"].as_str().unwrap().to_owned();
    let projector = model["versions"][&latest]["files"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|file| file["id"] == "projector")
        .unwrap();
    projector["id"] = "model".into();
    assert!(parse_strict(&serde_json::to_vec(&value).unwrap()).is_err());
}

#[test]
fn image_bundle_installs_all_companions_and_rejects_bad_or_conflicting_files() {
    let mut model = parse(crate::registry_document::MODELS.as_bytes())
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
        serde_json::from_slice(crate::registry_document::MODELS.as_bytes()).unwrap();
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
    let mut model = parse(crate::registry_document::MODELS.as_bytes())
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
    let mut model = parse(crate::registry_document::MODELS.as_bytes())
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
fn reinstall_preserves_configured_settings_and_verified_companions() {
    let mut model = bundled()
        .unwrap()
        .into_iter()
        .find(|model| model.id == "moss-image-sft-5.1b-q8-0")
        .unwrap();
    let defaults = model.catalog.as_ref().unwrap();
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
    let mut value: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&catalog).unwrap()).unwrap();
    let entry = &mut value["models"][0];
    assert_eq!(entry["tasks"], serde_json::json!(defaults.tasks));
    assert_eq!(entry["local"]["args"], defaults.local.args);
    assert_eq!(entry["benchmarks"], *defaults.benchmarks.as_ref().unwrap());
    for (role, key) in [
        ("text_encoder", "text_encoder_path"),
        ("vae", "vae_path"),
        ("tokenizer", "tokenizer_path"),
    ] {
        let file = model.versions[&model.latest]
            .files
            .iter()
            .find(|f| f.id == role)
            .unwrap();
        assert_eq!(
            entry["extra"][key],
            serde_json::json!(path.with_file_name(&file.filename))
        );
    }
    entry["name"] = serde_json::json!("Operator display name");
    entry["local"]["args"] = serde_json::json!("--flow-shift 4");
    let edited = crate::schema::render_catalog(&value).unwrap();
    std::fs::write(&catalog, &edited).unwrap();
    assert_eq!(
        install_with(&model, &root, &server, &catalog, |_, _| panic!(
            "reuse verified files"
        ))
        .unwrap(),
        path
    );
    assert_eq!(std::fs::read_to_string(&catalog).unwrap(), edited);
    std::fs::remove_dir_all(root).unwrap();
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
            private_workers: Vec::new(),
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
fn conflicting_model_ids_are_not_replaced() {
    let (root, model, _bytes) = fixture();
    let config = root.join("config");
    let server = config.join("server.json");
    let catalog = config.join("catalog.json");
    std::fs::create_dir_all(&config).unwrap();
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
        crate::registry_document::MODELS,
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
        serde_json::from_slice(crate::registry_document::MODELS.as_bytes()).unwrap();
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
        serde_json::from_slice(crate::registry_document::MODELS.as_bytes()).unwrap();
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
    for id in [
        crate::inference::engines::gnm::MODEL_ID,
        "realdenseface-vitb",
        "moss-image-sft-uncensored",
        "qwen4-35b-a3b-ud-iq4-xs",
        "qwen4-35b-a3b-gsq-rco-iq3-s",
        "qwen4-heretic-35b-a3b-iq2-m",
        "qwen3.5-4b-q4-k-m",
        "qwen4-35b-a3b-nvfp4",
        "muse-glimmer-1.5-30b-stq-2.50-attn-3.00",
        "muse-glimmer-1.5-30b-nvfp4",
        "krea-2-raw-12b-q4-k-m",
        "krea-2-nsfw-v5",
        "inkling-2-mini-26.4b-iq4-nl",
        "paddleocr-vl-1.6-0.9b-bf16",
        "kokoro-82m-q8-0",
        "qwen3-reranker-0.6b-q4-k-m",
        "depth-anything-v2-small",
        "gliguard-llmguardrails-300m",
        "sam2.1-hiera-large",
        "ben3-fp32",
        "birefnet-matting",
        "silero-vad",
        "sherpa-onnx-kws-zipformer-gigaspeech-3.3m-int8",
    ] {
        assert!(
            models.iter().any(|model| model.id == id),
            "{id} missing in v2"
        );
    }
    assert!(models.iter().all(|model| {
        model
            .resolve_variant("scadcoder-qwen3.5-9b-v11-q5-k-m")
            .is_none()
    }));
    let install_fixture = |mut model: LocalModel, root: &Path, server: &Path, catalog: &Path| {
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

#[test]
fn reviewed_specialists_validate() {
    let doc: serde_json::Value = serde_json::from_str(crate::registry_document::MODELS).unwrap();
    for id in ["gliguard-llmguardrails-300m", "sam2.1-hiera-large"] {
        let entry = doc["local_models"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["id"] == id)
            .unwrap();
        let model: super::LocalModel = serde_json::from_value(entry.clone()).unwrap();
        super::validate_model(&model).unwrap();
    }
}

#[test]
fn every_registry_entry_installs_or_has_a_reviewed_exclusion() {
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Exclusion {
        id: String,
        todo_cycle: String,
        why: String,
        rejection: String,
    }
    let reviewed: Vec<Exclusion> = serde_json::from_str(include_str!(
        "../../tests/fixtures/registry_exclusions.json"
    ))
    .unwrap();
    let parsed = parse_entries(crate::registry_document::MODELS.as_bytes()).unwrap();
    let total = serde_json::from_str::<serde_json::Value>(crate::registry_document::MODELS)
        .unwrap()["local_models"]
        .as_array()
        .unwrap()
        .len();
    assert_eq!(parsed.models.len() + parsed.skipped.len(), total);

    let mut problems = Vec::new();
    for (id, reason) in &parsed.skipped {
        match reviewed.iter().find(|row| &row.id == id) {
            None => problems.push(format!("{id}: unexplained exclusion: {reason}")),
            Some(row) if !reason.contains(&row.rejection) => {
                problems.push(format!("{id}: now rejected for another reason: {reason}"))
            }
            Some(_) => {}
        }
    }
    let mut seen = HashSet::new();
    for row in &reviewed {
        assert!(
            !row.why.is_empty() && !row.todo_cycle.is_empty(),
            "{}",
            row.id
        );
        if !seen.insert(&row.id) || !parsed.skipped.iter().any(|(id, _)| id == &row.id) {
            problems.push(format!("{}: listed twice or no longer excluded", row.id));
        }
    }
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

#[test]
fn moving_without_the_rename_flag_never_replaces_a_target() {
    use super::install::move_without_flag;
    let root = std::env::temp_dir().join(format!("rune-move-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let path = |name: &str| root.join(name);
    let read = |name: &str| std::fs::read_to_string(path(name)).unwrap();

    std::fs::write(path("staged"), "new").unwrap();
    std::fs::write(path("taken"), "old").unwrap();
    let error = move_without_flag(&path("staged"), &path("taken")).unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::AlreadyExists);
    assert_eq!(
        (read("staged"), read("taken")),
        ("new".into(), "old".into())
    );
    move_without_flag(&path("staged"), &path("free")).unwrap();
    assert!(!path("staged").exists());
    assert_eq!(read("free"), "new");

    std::fs::create_dir(path("bundle")).unwrap();
    std::fs::write(path("bundle/engine"), "binary").unwrap();
    std::fs::create_dir(path("installed")).unwrap();
    let error = move_without_flag(&path("bundle"), &path("installed")).unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::AlreadyExists);
    move_without_flag(&path("bundle"), &path("published")).unwrap();
    assert_eq!(read("published/engine"), "binary");
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn updating_a_model_replaces_its_file_and_keeps_settings() {
    let (root, old, bytes) = fixture();
    let server = root.join("config/server.json");
    let catalog = root.join("config/catalog.json");
    let path = install_with(&old, &root, &server, &catalog, |_, path| {
        std::fs::write(path, bytes)?;
        Ok(())
    })
    .unwrap();
    let mut document: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&catalog).unwrap()).unwrap();
    document["models"][0]["sampling"]["temperature"] = serde_json::json!(0.25);
    std::fs::write(&catalog, document.to_string()).unwrap();
    let installed = |catalog: &std::path::Path| {
        let file: crate::schema::CatalogFile =
            serde_json::from_slice(&std::fs::read(catalog).unwrap()).unwrap();
        assert_eq!(file.models.len(), 1);
        crate::config::ModelConfig::try_from(file.models[0].clone()).unwrap()
    };
    assert!(!update_available(&old, &installed(&catalog)));

    let fresh = b"GGUF a newer upload of the model";
    let mut new = old.clone();
    let file = &mut new.versions.get_mut(&new.latest).unwrap().files[0];
    file.sha256 = hex::encode(Sha256::digest(fresh));
    file.size_bytes = fresh.len() as u64;
    assert!(update_available(&new, &installed(&catalog)));
    // A damaged file is replaced the same way.
    std::fs::write(&path, b"GGUF cut off").unwrap();
    assert!(update_available(&old, &installed(&catalog)));
    std::fs::write(&path, bytes).unwrap();
    // Installing never replaces a file, and a failed update leaves everything as it was.
    assert!(install_with(&new, &root, &server, &catalog, |_, _| Ok(())).is_err());
    let before = std::fs::read(&catalog).unwrap();
    assert!(
        place_with(&new, &root, &server, &catalog, true, |_, path| {
            std::fs::write(path, b"GGUF damaged")?;
            Ok(())
        })
        .is_err()
    );
    // The catalog changes after the files were swapped, so the swap is undone.
    assert!(
        place_with(&new, &root, &server, &catalog, true, |_, path| {
            std::fs::write(path, fresh)?;
            std::fs::write(&catalog, [before.as_slice(), b" "].concat())?;
            Ok(())
        })
        .is_err()
    );
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
    std::fs::write(&catalog, &before).unwrap();

    let updated = place_with(&new, &root, &server, &catalog, true, |_, path| {
        std::fs::write(path, fresh)?;
        Ok(())
    })
    .unwrap();
    assert_eq!(updated, path);
    assert_eq!(std::fs::read(&path).unwrap(), fresh);
    let entry = installed(&catalog);
    assert!(!update_available(&new, &entry));
    assert_eq!(entry.size_bytes, Some(fresh.len() as u64));
    let document: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&catalog).unwrap()).unwrap();
    assert_eq!(document["models"][0]["sampling"]["temperature"], 0.25);
    let names: Vec<_> = std::fs::read_dir(path.parent().unwrap())
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .filter(|name| name != ".rune-model-install.lock")
        .collect();
    assert_eq!(names, [path.file_name().unwrap().to_str().unwrap()]);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn an_update_to_a_renamed_file_removes_the_old_one() {
    let (root, old, bytes) = fixture();
    let server = root.join("config/server.json");
    let catalog = root.join("config/catalog.json");
    let write = |_: &File, path: &std::path::Path| {
        std::fs::write(path, bytes)?;
        Ok(())
    };
    let first = install_with(&old, &root, &server, &catalog, write).unwrap();
    let mut new = old.clone();
    new.catalog.as_mut().unwrap().local.path = None;
    let folder = first.parent().unwrap();
    let models = root.join("models").canonicalize().unwrap();
    let folder = folder.strip_prefix(&models).unwrap();
    new.install_dir = Some(folder.to_string_lossy().replace('\\', "/"));
    new.versions.get_mut(&new.latest).unwrap().files[0].filename = "renamed.gguf".into();
    let second = place_with(&new, &root, &server, &catalog, true, write).unwrap();
    assert!(second.ends_with("renamed.gguf") && second.is_file());
    assert!(!first.exists());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn a_variant_without_its_own_files_is_not_installable() {
    let models = bundled().unwrap();
    let ids = models.iter().flat_map(|model| {
        let own = model.id.as_str();
        let variants = model.variants.iter().map(|variant| variant.id.as_str());
        variants.filter(move |id| *id != own)
    });
    for id in ids {
        let Some(resolved) = resolve_installable_model(&models, id) else {
            continue;
        };
        assert!(
            models.iter().any(|model| {
                model.id == id
                    || model
                        .variants
                        .iter()
                        .any(|variant| variant.id == id && variant.versions.is_some())
            }),
            "{id} would install the files of {}",
            resolved.name
        );
    }
    assert!(resolve_installable_model(&models, "glintr100-arcface").is_none());
}
