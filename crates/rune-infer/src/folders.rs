//! Where the worker keeps model downloads and engines, as chosen by its owner.
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::engine_inventory;

const MODELS: &str = "model_install_root";
const ENGINES: &str = "engines_dir";
const STORES: &str = "model_storage_roots";

#[derive(Serialize)]
pub(crate) struct Folder {
    pub path: PathBuf,
    /// Whether the owner chose it.
    pub custom: bool,
    /// Set when the worker was started with this folder, which then cannot be changed here.
    pub fixed: bool,
}

#[derive(Serialize)]
pub(crate) struct Folders {
    pub models: Folder,
    pub engines: Folder,
}

/// An absent folder stays as it is, and an empty one returns to the default.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Change {
    pub models: Option<String>,
    pub engines: Option<String>,
}

pub(crate) fn current(server: &crate::config::ServerConfig, home: &Path) -> Folders {
    Folders {
        models: Folder {
            path: server
                .model_install_root
                .clone()
                .unwrap_or_else(|| home.join("models")),
            custom: server.model_install_root.is_some(),
            fixed: false,
        },
        engines: Folder {
            path: engine_inventory::bin_dir(home),
            custom: server.engines_dir.is_some(),
            fixed: engine_inventory::engines_dir_fixed(),
        },
    }
}

/// Writes the choice into `server.json`, leaving everything else, `{{VAR}}` included, as written.
/// Files already in the old folders are not moved.
pub(crate) fn save(server_file: &Path, change: &Change) -> Result<()> {
    ensure!(
        change.engines.is_none() || !engine_inventory::engines_dir_fixed(),
        "The engine folder was set when the worker started, so it cannot be changed here"
    );
    let text = std::fs::read_to_string(server_file).context("Cannot read server.json")?;
    let mut document: Value = serde_json::from_str(&text).context("Invalid server.json")?;
    let server = document
        .get_mut("server")
        .and_then(Value::as_object_mut)
        .context("server.json has no server section")?;
    for (key, chosen) in [(MODELS, &change.models), (ENGINES, &change.engines)] {
        let Some(chosen) = chosen else { continue };
        let chosen = chosen.trim();
        let previous = server.remove(key);
        if !chosen.is_empty() {
            let path = Path::new(chosen);
            ensure!(path.is_absolute(), "Give the folder's full path");
            crate::model_registry::regular_dir(path)
                .with_context(|| format!("Cannot use {chosen}"))?;
            server.insert(key.into(), json!(chosen));
        }
        // The models left behind stay listed with the files on disk.
        if key == MODELS
            && let Some(previous) = previous
            && server.get(MODELS) != Some(&previous)
        {
            let stores = server.entry(STORES).or_insert_with(|| json!([]));
            if let Some(stores) = stores.as_array_mut()
                && !stores.contains(&previous)
            {
                stores.push(previous);
            }
        }
    }
    let mut text = serde_json::to_string_pretty(&document)?;
    text.push('\n');
    serde_json::from_str::<crate::schema::ServerFile>(&text)
        .context("The changed server.json would be invalid")?;
    let staged = server_file.with_extension("json.new");
    let mut file = std::fs::File::create(&staged)?;
    file.write_all(text.as_bytes())?;
    file.sync_all()?;
    drop(file);
    std::fs::rename(&staged, server_file).context("Cannot replace server.json")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_chosen_folder_is_saved_and_can_be_reset() {
        let root = std::env::temp_dir().join(crate::setup::generate_api_key());
        std::fs::create_dir_all(&root).unwrap();
        let file = root.join("server.json");
        let server = crate::config::ServerConfig {
            api_key: Some("{{RUNE_API_KEY}}".into()),
            ..Default::default()
        };
        std::fs::write(
            &file,
            serde_json::to_vec(&json!({"schema_version": 3, "server": server})).unwrap(),
        )
        .unwrap();
        let read =
            || -> Value { serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap() };
        let models = |path: &str| Change {
            models: Some(path.into()),
            engines: None,
        };
        let (first, second) = (root.join("a"), root.join("b"));

        assert!(save(&file, &models("relative/folder")).is_err());
        save(&file, &models(first.to_str().unwrap())).unwrap();
        assert!(first.is_dir());
        assert_eq!(read()["server"][MODELS], json!(first));
        assert_eq!(read()["server"]["api_key"], "{{RUNE_API_KEY}}");

        save(&file, &models(second.to_str().unwrap())).unwrap();
        assert_eq!(read()["server"][STORES], json!([first]));

        save(&file, &models("")).unwrap();
        assert!(read()["server"].get(MODELS).is_none());
        assert_eq!(read()["server"][STORES], json!([first, second]));
        std::fs::remove_dir_all(root).unwrap();
    }
}
