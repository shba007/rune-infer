use super::validation::{
    bundle_path, capabilities_are, encoder_directory_file, image_model_task, is_dense_face_model,
    is_needle_model, supports_model, valid_model_id, validate_bundle, validate_encoder_index,
    validate_install_path,
};
use super::{File, LocalModel, bundled, canonical_local_model_id, resolve_installable_model};
use anyhow::{Context, Result, ensure};
use std::{
    collections::BTreeMap,
    io::{Read, Write},
    path::{Path, PathBuf},
};

pub fn install(model: &LocalModel, root: &Path, server: &Path, catalog: &Path) -> Result<PathBuf> {
    fetch(model, root, server, catalog, false)
}

fn fetch(
    model: &LocalModel,
    root: &Path,
    server: &Path,
    catalog: &Path,
    replace: bool,
) -> Result<PathBuf> {
    let client = crate::inference::engines::download::create_download_client()
        .map_err(|e| anyhow::anyhow!(e.to_string()))?;
    place_with(model, root, server, catalog, replace, |file, dest| {
        if file.url.is_empty() {
            verify_file(dest, file).with_context(|| {
                format!(
                    "{} is a local export. Use `rune-infer-worker download {} --from-folder <folder>`",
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

/// The reviewed models whose files are all in the model folder, at the size the registry gives,
/// and that the catalog does not list. Adapters come last, as they need their base model.
pub(crate) fn unlisted_in_folder(
    root: &Path,
    server: &Path,
    catalog: &Path,
) -> Result<Vec<LocalModel>> {
    let models = model_install_root(root, read_regular(server)?.as_deref())?;
    let listed: Vec<String> = read_regular(catalog)?
        .map(|raw| serde_json::from_slice::<crate::schema::CatalogFile>(&raw))
        .transpose()
        .context("Invalid model catalog")?
        .map(|catalog| catalog.models.into_iter().map(|entry| entry.id).collect())
        .unwrap_or_default();
    let mut found: Vec<LocalModel> = bundled()?
        .into_iter()
        .filter(|model| {
            !listed
                .iter()
                .any(|id| canonical_local_model_id(id) == model.id)
                && is_present(model, &models)
        })
        .collect();
    // An adapter without its base model cannot be listed, so it is not one to check.
    let usable: Vec<String> = found
        .iter()
        .map(|model| model.id.clone())
        .chain(
            listed
                .iter()
                .map(|id| canonical_local_model_id(id).to_owned()),
        )
        .collect();
    found.retain(|model| {
        model
            .catalog
            .as_ref()
            .and_then(|catalog| catalog.image_adapter.as_ref())
            .is_none_or(|adapter| {
                usable
                    .iter()
                    .any(|id| id == canonical_local_model_id(&adapter.base_model))
            })
    });
    // Small ones first, so that the list starts filling at once.
    found.sort_by_key(|model| {
        let adapter = model
            .catalog
            .as_ref()
            .is_some_and(|catalog| catalog.image_adapter.is_some());
        (adapter, bundle_size(model))
    });
    Ok(found)
}

pub(crate) fn bundle_size(model: &LocalModel) -> u64 {
    model.versions.get(&model.latest).map_or(0, |version| {
        version.files.iter().map(|file| file.size_bytes).sum()
    })
}

fn is_present(model: &LocalModel, models: &Path) -> bool {
    let (Some(version), true) = (model.versions.get(&model.latest), supports_model(model)) else {
        return false;
    };
    if validate_bundle(model, version).is_err() {
        return false;
    }
    let listed = model
        .catalog
        .as_ref()
        .and_then(|catalog| catalog.local.path.as_deref())
        .and_then(|path| Path::new(path).parent());
    let Some(directory) = listed.or(model.install_dir.as_deref().map(Path::new)) else {
        return false;
    };
    let directory = models.join(directory);
    version.files.iter().all(|file| {
        std::fs::symlink_metadata(bundle_path(&directory, file))
            .is_ok_and(|meta| meta.is_file() && meta.len() == file.size_bytes)
    })
}

/// Lists a model whose files are already in the model folder, after checking them against the
/// registry as a download would be. Nothing is downloaded.
pub(crate) fn adopt(model: &LocalModel, root: &Path, server: &Path, catalog: &Path) -> Result<()> {
    place_with(model, root, server, catalog, false, |file, _| {
        anyhow::bail!("{} is no longer in the model folder", file.filename)
    })
    .map(drop)
}

/// Replaces the files of an installed model with the ones the registry lists now.
pub(crate) fn update_observed(
    model: &LocalModel,
    root: &Path,
    server: &Path,
    catalog: &Path,
    cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
    progress: impl FnMut(crate::inference::engines::download::DownloadProgress) + 'static,
) -> Result<PathBuf> {
    crate::inference::engines::download::with_cancellation(cancel, || {
        crate::inference::engines::download::with_progress(progress, || {
            fetch(model, root, server, catalog, true)
        })
    })
}

/// Whether the registry lists other files for an installed model than the ones it has.
/// Only looks at names, sizes and the recorded checksum, so it is quick enough for a list.
pub(crate) fn update_available(model: &LocalModel, installed: &crate::config::ModelConfig) -> bool {
    let is_adapter = model
        .catalog
        .as_ref()
        .is_some_and(|catalog| catalog.image_adapter.is_some());
    let Some(version) = model.versions.get(&model.latest) else {
        return false;
    };
    let path = Path::new(&installed.model_path);
    let (Some(folder), Some(pin), false) = (path.parent(), &installed.sha256, is_adapter) else {
        return false;
    };
    let size = |path: &Path| std::fs::metadata(path).ok().map(|meta| meta.len());
    size(path).is_some()
        && version.files.iter().any(|file| {
            if file.id == "model" {
                !pin.eq_ignore_ascii_case(&file.sha256) || size(path) != Some(file.size_bytes)
            } else {
                size(&bundle_path(folder, file)).is_some_and(|bytes| bytes != file.size_bytes)
            }
        })
}

/// Files an update moved aside. Dropping it unfinished puts them back.
#[derive(Default)]
struct Swap {
    old: Vec<(PathBuf, PathBuf)>,
    new: Vec<PathBuf>,
}

impl Swap {
    fn finish(mut self) {
        self.new.clear();
        for (kept, _) in self.old.drain(..) {
            if let Err(error) = std::fs::remove_file(&kept) {
                tracing::warn!(path = %kept.display(), %error, "Old model file remains after an update");
            }
        }
    }
}

impl Drop for Swap {
    fn drop(&mut self) {
        for path in &self.new {
            let _ = std::fs::remove_file(path);
        }
        for (kept, path) in &self.old {
            if let Err(error) = move_no_replace(kept, path) {
                tracing::error!(path = %kept.display(), %error, "Previous model file could not be put back");
            }
        }
    }
}

/// Settings of the installed entry stay. What describes the files comes from the registry.
fn updated_entry(old: &serde_json::Value, new: &serde_json::Value) -> serde_json::Value {
    let mut entry = old.clone();
    for key in [
        "name",
        "description",
        "tasks",
        "capabilities",
        "release_date",
    ] {
        if let Some(value) = new.get(key) {
            entry[key] = value.clone();
        }
    }
    for key in ["path", "params", "bits_per_weight"] {
        if let Some(value) = new["local"].get(key).filter(|value| !value.is_null()) {
            entry["local"][key] = value.clone();
        }
    }
    for (key, value) in new["extra"].as_object().into_iter().flatten() {
        if key.ends_with("_path")
            || matches!(key.as_str(), "sha256" | "size_bytes")
            || old["extra"].get(key).is_none()
        {
            entry["extra"][key] = value.clone();
        }
    }
    entry
}

pub fn download_from_folder_for_cli(
    root: &Path,
    server: &Path,
    catalog: &Path,
    id: Option<&str>,
    folder: Option<&Path>,
) -> Result<()> {
    let saved = read_regular(server)?
        .and_then(|bytes| serde_json::from_slice::<crate::schema::ServerFile>(&bytes).ok())
        .and_then(|file| file.server.engines_dir);
    crate::engine_inventory::set_saved_engines_dir(saved.as_deref());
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
            is_dense_face_model(&model) || model.engine == "litert",
            "Folder installation is available for dense face ONNX and LiteRT bundles"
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

fn verify_file(path: &Path, file: &File) -> Result<()> {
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
    } else if file.filename.ends_with(".basalt") {
        use crate::inference::engines::basalt::{PACK_HEADER_SIZE, PACK_SIGNATURE};
        ensure!(
            meta.len() >= PACK_HEADER_SIZE as u64,
            "Incomplete Basalt pack header"
        );
        let mut signature = [0; PACK_SIGNATURE.len()];
        input.read_exact(&mut signature)?;
        ensure!(
            &signature == PACK_SIGNATURE,
            "Downloaded file is not a Basalt v2 pack"
        );
    } else if file.filename.ends_with(".tflite") {
        let mut header = [0; 8];
        input.read_exact(&mut header)?;
        ensure!(&header[4..] == b"TFL3", "Downloaded file is not TFLite");
    } else if file.filename.ends_with(".cact") {
        let mut magic = [0; 4];
        input.read_exact(&mut magic)?;
        ensure!(
            magic == crate::detect::NEEDLE3_MAGIC.to_le_bytes(),
            "Downloaded file is not a Needle 3 container"
        );
    } else if ![".onnx", ".txt", ".model"]
        .iter()
        .any(|extension| file.filename.ends_with(extension))
    {
        // The other files have no header of their own to look for; the hash below covers them.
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

#[cfg(test)]
pub(super) fn install_with(
    model: &LocalModel,
    root: &Path,
    server_path: &Path,
    catalog_path: &Path,
    download: impl FnMut(&File, &Path) -> Result<()>,
) -> Result<PathBuf> {
    place_with(model, root, server_path, catalog_path, false, download)
}

pub(super) fn place_with(
    model: &LocalModel,
    root: &Path,
    server_path: &Path,
    catalog_path: &Path,
    replace: bool,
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
    if let Some(path) = model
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
    ensure!(
        server_before.is_some() == catalog_before.is_some(),
        "Server and catalog configuration are incomplete; run setup first"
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
        "Model installation requires a schema 3 catalog"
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
    let position = existing.models.iter().position(|entry| {
        entry.id == model.id
            || (entry.local.is_some() && canonical_local_model_id(&entry.id) == model.id)
    });
    if replace {
        ensure!(
            adapter.is_none(),
            "Uninstall this image adapter and install it again to update it"
        );
        let installed = position
            .and_then(|at| existing.models[at].local.as_ref())
            .context("Install this model before updating it")?;
        ensure!(
            Path::new(&installed.path)
                .parent()
                .and_then(|dir| dir.canonicalize().ok())
                .is_some_and(|dir| dir.starts_with(&models) && dir != models),
            "Model files are outside managed storage"
        );
    }
    if let Some(entry) = position.filter(|_| !replace).map(|at| &existing.models[at]) {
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
            crate::inference::engines::registry::basalt_package()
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
            "basalt" | "litert" | crate::inference::engines::trellis::NAME
        ) || image_model_task(model).is_some()
            || is_needle_model(model)
        {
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
                [a] if a == "Image Upscale" => defaults.tasks == ["image-to-image"],
                [a] if a == "Video Generation" => {
                    defaults.tasks == ["text-to-video"]
                        || defaults.tasks == ["text-to-video", "text-image-to-video"]
                }
                [a] if a == "Decision" => {
                    defaults.tasks == ["text-to-decision"]
                        || (projector.is_some()
                            && defaults.tasks == ["text-to-decision", "text-image-to-decision"])
                }
                [a] if a == "Embedding" => defaults.tasks == ["text-to-embedding"],
                [a] if a == "Reranking" => defaults.tasks == ["text-to-ranking"],
                [a] if a == "Moderation" => defaults.tasks == ["text-to-moderation"],
                [a] if a == "Prompted Segmentation" => defaults.tasks == ["image-to-segmentation"],
                [a] if a == "Nlu" => defaults.tasks == ["text-to-intent"],
                [a] if a == "Voice Activity Detection" => defaults.tasks == ["audio-to-vad"],
                [a] if a == "Wake Word Detection" => defaults.tasks == ["audio-to-wakeword"],
                [a] if a == crate::inference::engines::gnm::CAPABILITY => {
                    defaults.tasks == [crate::inference::engines::gnm::TASK]
                }
                [a] if a == "Portrait Matting" => {
                    (defaults.tasks == ["image-to-matting"]
                        || defaults.tasks == ["image-to-matting", "video-to-video"])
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
    // Pin the verified weights so every later start-up and load can check them.
    entry["extra"]["sha256"] = serde_json::json!(file.sha256.to_ascii_lowercase());
    entry["extra"]["size_bytes"] = serde_json::json!(file.size_bytes);
    let entries = catalog_value["models"]
        .as_array_mut()
        .context("Invalid catalog models")?;
    let mut leftovers = Vec::new();
    match position.filter(|_| replace) {
        Some(at) => {
            let updated = updated_entry(&entries[at], &entry);
            crate::api::management::strings(&entries[at], &mut leftovers);
            entries[at] = updated;
        }
        None => entries.push(entry),
    }
    let mut used = Vec::new();
    crate::api::management::strings(&catalog_value["models"], &mut used);
    // Files of the old version that no model names any more.
    let leftovers: Vec<PathBuf> = leftovers
        .into_iter()
        .filter(|text| !used.contains(text))
        .map(PathBuf::from)
        .filter(|path| {
            path.is_absolute()
                && path
                    .parent()
                    .and_then(|dir| dir.canonicalize().ok())
                    .is_some_and(|dir| dir == model_dir)
                && std::fs::symlink_metadata(path).is_ok_and(|meta| meta.is_file())
        })
        .collect();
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
    let mut outdated = Vec::new();
    for file in &version.files {
        let path = bundle_path(&model_dir, file);
        if !path.exists() {
            continue;
        }
        let Err(error) = verify_file(&path, file) else {
            continue;
        };
        if !replace {
            return Err(error.context("Conflicting model file; existing file preserved"));
        }
        for (at, entry) in catalog_value["models"]
            .as_array()
            .into_iter()
            .flatten()
            .enumerate()
        {
            let mut texts = Vec::new();
            crate::api::management::strings(entry, &mut texts);
            ensure!(
                Some(at) == position || !texts.iter().any(|text| Path::new(text) == path),
                "{} also uses {}, so it cannot be replaced",
                entry["id"].as_str().unwrap_or("Another model"),
                file.filename
            );
        }
        outdated.push(path);
    }
    let mut staged_files = Vec::new();
    let mut swap = Swap::default();
    let staged_result = (|| -> Result<()> {
        for file in &version.files {
            crate::inference::engines::download::check_cancelled()?;
            let target = bundle_path(&model_dir, file);
            if target.exists() && !outdated.contains(&target) {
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
            if outdated.contains(target) {
                let folder = target.parent().context("Missing model file directory")?;
                let kept = unique_path(folder, "model-old");
                move_no_replace(target, &kept)
                    .with_context(|| format!("Cannot replace {}", target.display()))?;
                swap.old.push((kept, target.clone()));
            }
            publish_new(staged, target)?;
            if replace {
                swap.new.push(target.clone());
            }
        }
        Ok(())
    })();
    staged_result?;
    if let Some(local) = config
        .models
        .last()
        .filter(|model| !replace && model.uses_llama_context())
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
    swap.finish();
    for path in leftovers {
        if let Err(error) = std::fs::remove_file(&path) {
            tracing::warn!(path = %path.display(), %error, "Old model file remains after an update");
        }
    }
    Ok(dest)
}

pub(crate) fn move_no_replace(source: &Path, target: &Path) -> Result<()> {
    Ok(rename_no_replace(source, target)?)
}

/// Moves a file or folder, failing instead of replacing an existing `target`.
pub(crate) fn rename_no_replace(source: &Path, target: &Path) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn MoveFileW(existing: *const u16, new: *const u16) -> i32;
        }
        let target: Vec<u16> = target.as_os_str().encode_wide().chain(Some(0)).collect();
        let source: Vec<u16> = source.as_os_str().encode_wide().chain(Some(0)).collect();
        if unsafe { MoveFileW(source.as_ptr(), target.as_ptr()) } == 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(())
    }
    #[cfg(any(target_os = "linux", target_os = "android", target_os = "macos"))]
    {
        use std::os::unix::ffi::OsStrExt;
        let from = std::ffi::CString::new(source.as_os_str().as_bytes())?;
        let to = std::ffi::CString::new(target.as_os_str().as_bytes())?;
        #[cfg(not(target_os = "macos"))]
        let status = unsafe {
            libc::renameat2(
                libc::AT_FDCWD,
                from.as_ptr(),
                libc::AT_FDCWD,
                to.as_ptr(),
                libc::RENAME_NOREPLACE,
            )
        };
        #[cfg(target_os = "macos")]
        let status = unsafe { libc::renamex_np(from.as_ptr(), to.as_ptr(), libc::RENAME_EXCL) };
        if status == 0 {
            return Ok(());
        }
        let error = std::io::Error::last_os_error();
        // Some filesystems, such as folders Docker Desktop mounts from Windows,
        // reject the no-replace flag.
        match error.kind() {
            std::io::ErrorKind::InvalidInput | std::io::ErrorKind::Unsupported => {
                move_without_flag(source, target)
            }
            _ => Err(error),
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
        Err(std::io::ErrorKind::Unsupported.into())
    }
}

#[cfg_attr(windows, allow(dead_code))]
pub(super) fn move_without_flag(source: &Path, target: &Path) -> std::io::Result<()> {
    if std::fs::symlink_metadata(source)?.is_dir() {
        // Folders cannot be hard-linked. A plain rename refuses a folder with
        // files in it, so only an empty one created after this check could be lost.
        return match std::fs::symlink_metadata(target) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                std::fs::rename(source, target)
            }
            Err(error) => Err(error),
            Ok(_) => Err(std::io::ErrorKind::AlreadyExists.into()),
        };
    }
    // A hard link never overwrites.
    std::fs::hard_link(source, target)?;
    std::fs::remove_file(source).inspect_err(|_| {
        let _ = std::fs::remove_file(target);
    })
}
