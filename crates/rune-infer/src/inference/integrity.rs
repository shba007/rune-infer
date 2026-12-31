//! Refuses to load a local model whose weights differ from the pinned `extra.sha256` and
//! `extra.size_bytes`, so a swapped or tampered file is never handed to an engine.

use crate::config::ModelConfig;
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{LazyLock, Mutex},
    time::SystemTime,
};

/// A file is hashed once per process; a changed size or modification time hashes it again.
type Fingerprint = (u64, Option<SystemTime>, String);

static VERIFIED: LazyLock<Mutex<HashMap<PathBuf, Fingerprint>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Files whose hash did not match, so that one bad file is not hashed again on every request.
static REJECTED: LazyLock<Mutex<HashMap<PathBuf, Fingerprint>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

fn reviewed_listing() -> &'static [crate::model_registry::LocalModel] {
    static LISTING: LazyLock<Vec<crate::model_registry::LocalModel>> =
        LazyLock::new(|| crate::model_registry::bundled_listing().unwrap_or_default());
    &LISTING
}

/// The weights hash a model must have: the reviewed registry entry when one lists this file,
/// else the pin in the catalog.
fn expected_pin(
    model: &ModelConfig,
    listing: &[crate::model_registry::LocalModel],
) -> (Option<String>, Option<u64>, &'static str) {
    let name = Path::new(&model.model_path)
        .file_name()
        .and_then(|name| name.to_str());
    let reviewed =
        crate::model_registry::resolve_installable_model(listing, &model.id).and_then(|entry| {
            let version = entry.versions.get(&entry.latest)?.clone();
            version
                .files
                .into_iter()
                .find(|file| file.id == "model" && Some(file.filename.as_str()) == name)
        });
    match reviewed {
        Some(file) => (Some(file.sha256), Some(file.size_bytes), "registry"),
        None => (model.sha256.clone(), model.size_bytes, "catalog pin"),
    }
}

/// Refuses a model whose weights differ from the reviewed hash (the registry's when it lists this
/// file, else the catalog pin). Runs each time a model is loaded; a file is hashed once per process.
pub fn verify(model: &ModelConfig) -> Result<(), String> {
    let (sha256, size, _) = expected_pin(model, reviewed_listing());
    if sha256.is_none() && size.is_none() {
        return Ok(());
    }
    check(
        &model.id,
        Path::new(&model.model_path),
        sha256.as_deref(),
        size,
    )
}

/// What is already known to be wrong with a model's weights, from file metadata and earlier
/// hash results. Never hashes, so it is cheap enough for listings and heartbeats.
pub fn known_failure(model: &ModelConfig) -> Option<&'static str> {
    let (sha256, size, _) = expected_pin(model, reviewed_listing());
    known(Path::new(&model.model_path), sha256.as_deref(), size)
}

fn known(path: &Path, sha256: Option<&str>, size: Option<u64>) -> Option<&'static str> {
    if sha256.is_none() && size.is_none() {
        return None;
    }
    let meta = std::fs::symlink_metadata(path).ok()?;
    if !meta.is_file() {
        return Some("Weights are not a regular file");
    }
    if size.is_some_and(|expected| expected != meta.len()) {
        return Some("Weights size differs from the pinned size");
    }
    let key = (
        meta.len(),
        meta.modified().ok(),
        sha256?.to_ascii_lowercase(),
    );
    let rejected = REJECTED.lock().unwrap_or_else(|poison| poison.into_inner());
    (rejected.get(path) == Some(&key)).then_some("Weights failed their SHA-256 check")
}

fn check(id: &str, path: &Path, sha256: Option<&str>, size: Option<u64>) -> Result<(), String> {
    let fail = |reason: &str| {
        Err(format!(
            "Model '{id}' failed its integrity check ({reason}); refusing to load {}",
            path.display()
        ))
    };
    let meta = std::fs::symlink_metadata(path).map_err(|error| format!("Model '{id}': {error}"))?;
    if !meta.is_file() {
        return fail("not a regular file");
    }
    if size.is_some_and(|expected| expected != meta.len()) {
        return fail("size differs from extra.size_bytes");
    }
    let Some(expected) = sha256 else {
        return Ok(());
    };
    let expected = expected.to_ascii_lowercase();
    let key = (meta.len(), meta.modified().ok(), expected.clone());
    let mut verified = VERIFIED.lock().unwrap_or_else(|poison| poison.into_inner());
    if verified.get(path) == Some(&key) {
        return Ok(());
    }
    let rejected = || REJECTED.lock().unwrap_or_else(|poison| poison.into_inner());
    if rejected().get(path) == Some(&key) {
        return fail("SHA-256 differs from extra.sha256");
    }
    let actual = crate::inference::engines::download::file_sha256(path)
        .map_err(|error| format!("Model '{id}': cannot hash {}: {error}", path.display()))?;
    if actual != expected {
        verified.remove(path);
        rejected().insert(path.to_path_buf(), key);
        return fail("SHA-256 differs from extra.sha256");
    }
    rejected().remove(path);
    verified.insert(path.to_path_buf(), key);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    #[test]
    fn a_pinned_file_loads_only_while_its_hash_and_size_match() {
        let dir = std::env::temp_dir().join(format!("rune-integrity-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model.bin");
        std::fs::write(&path, b"weights").unwrap();
        let hash = hex::encode(Sha256::digest(b"weights"));

        assert!(check("m", &path, Some(&hash), Some(7)).is_ok());
        assert!(check("m", &path, Some(&hash.to_uppercase()), None).is_ok());
        assert!(
            check("m", &path, Some(&hash), Some(8))
                .unwrap_err()
                .contains("size")
        );
        assert!(
            check("m", &path, Some(&"0".repeat(64)), None)
                .unwrap_err()
                .contains("SHA-256")
        );

        std::fs::write(&path, b"tamper!").unwrap();
        assert!(
            check("m", &path, Some(&hash), Some(7))
                .unwrap_err()
                .contains("SHA-256")
        );
        assert!(
            check("m", &dir, None, None)
                .unwrap_err()
                .contains("regular file")
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_failed_hash_is_remembered_until_the_file_is_repaired() {
        let dir =
            std::env::temp_dir().join(format!("rune-integrity-repair-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model.bin");
        std::fs::write(&path, b"broken!").unwrap();
        let hash = hex::encode(Sha256::digest(b"weights"));

        // Nothing is known before the first hash.
        assert_eq!(known(&path, Some(&hash), Some(7)), None);
        assert!(check("m", &path, Some(&hash), Some(7)).is_err());
        assert_eq!(
            known(&path, Some(&hash), Some(7)),
            Some("Weights failed their SHA-256 check")
        );
        assert_eq!(
            known(&path, Some(&hash), Some(9)),
            Some("Weights size differs from the pinned size")
        );
        assert_eq!(known(&path, None, None), None);

        // A repaired file has a new size or modification time, so it is hashed again.
        let repaired = std::time::SystemTime::now() + std::time::Duration::from_secs(5);
        std::fs::write(&path, b"weights").unwrap();
        std::fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(repaired)
            .unwrap();
        assert_eq!(known(&path, Some(&hash), Some(7)), None);
        assert!(check("m", &path, Some(&hash), Some(7)).is_ok());
        std::fs::remove_dir_all(dir).unwrap();
    }
}
