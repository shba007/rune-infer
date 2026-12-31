use std::fs;

use infer_xtask::app_manifest::{APP_ASSETS, app_manifest};

#[test]
fn lists_only_signed_assets_and_insists_on_windows() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    let sign = |index: usize| {
        fs::write(
            dir.join(format!("{}.sig", APP_ASSETS[index].1)),
            " signed\n",
        )
        .unwrap()
    };
    sign(1);
    assert!(app_manifest(dir, "owner/name", "1.2.3").is_err());
    sign(0);
    let written = app_manifest(dir, "owner/name", "1.2.3").unwrap();
    let manifest: serde_json::Value = serde_json::from_str(&written).unwrap();
    assert_eq!(manifest["version"], "1.2.3");
    assert_eq!(
        manifest["platforms"]["windows-x86_64"]["signature"],
        "signed"
    );
    assert_eq!(
        manifest["platforms"]["windows-x86_64"]["url"],
        "https://github.com/owner/name/releases/download/v1.2.3/rune-infer-desktop-windows-x64-setup.exe"
    );
    assert!(manifest["platforms"]["linux-x86_64"].is_object());
    assert!(manifest["platforms"].get("darwin-aarch64").is_none());
}
