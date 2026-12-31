//! `latest.json`, the file a released desktop app reads to find a newer version.
use std::{fs, path::Path};

use crate::Result;

/// The update platform, and the release asset an app on it installs.
pub const APP_ASSETS: [(&str, &str); 3] = [
    ("windows-x86_64", "rune-infer-desktop-windows-x64-setup.exe"),
    ("linux-x86_64", "rune-infer-desktop-linux-x64.AppImage"),
    (
        "darwin-aarch64",
        "rune-infer-desktop-macos-arm64.app.tar.gz",
    ),
];

/// Lists every asset in `dir` that has its signature beside it. Windows has to be one of them.
pub fn app_manifest(dir: &Path, repository: &str, version: &str) -> Result<String> {
    let mut platforms = serde_json::Map::new();
    for (platform, asset) in APP_ASSETS {
        let signature = dir.join(format!("{asset}.sig"));
        if !signature.is_file() {
            continue;
        }
        platforms.insert(
            platform.into(),
            serde_json::json!({
                "signature": fs::read_to_string(signature)?.trim(),
                "url": format!("https://github.com/{repository}/releases/download/v{version}/{asset}"),
            }),
        );
    }
    if !platforms.contains_key(APP_ASSETS[0].0) {
        return Err("The signed Windows app is missing from this release".into());
    }
    let manifest = serde_json::json!({ "version": version, "platforms": platforms });
    Ok(format!("{}\n", serde_json::to_string_pretty(&manifest)?))
}
