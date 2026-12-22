use super::{download, registry};
use anyhow::{Context, ensure};
use std::path::{Path, PathBuf};

pub(crate) const NAME: &str = crate::config::EngineKind::SpeechCpp.as_str();
pub(crate) const EXECUTABLE: &str = "speech";
pub(crate) const DIALOGUE_CAPABILITY: &str = "Spoken Dialogue";
pub(crate) const DIALOGUE_TASK: &str = "audio-to-audio";
pub(crate) const LIVE_ONLY: &str = "Open a dialogue session at /v1/live/sessions for speech.cpp.";

pub(crate) fn requires_live_session(model: &crate::config::ModelConfig) -> bool {
    model.is_local() && model.engine_plan() == [crate::config::EngineKind::SpeechCpp]
}

fn installed_binary() -> anyhow::Result<Option<PathBuf>> {
    let directory = download::engine_bin()
        .map_err(anyhow::Error::msg)?
        .join(NAME);
    Ok(download::find_executable_recursive(
        &directory,
        &format!("{EXECUTABLE}{}", std::env::consts::EXE_SUFFIX),
    ))
}

pub(crate) fn dialogue_binary() -> anyhow::Result<PathBuf> {
    let binary = installed_binary()?.context("Install speech.cpp in the Engines tab")?;
    verify_binary(&binary)?;
    Ok(binary)
}

pub(crate) fn reported_version(output: &str) -> Option<&str> {
    let (version, _) = output.strip_prefix("speech.cpp ")?.split_once(',')?;
    Some(version)
}

pub(crate) fn verify_binary(binary: &Path) -> anyhow::Result<()> {
    let pin = registry::speech_package().context("speech.cpp requires Windows or Linux x64")?;
    let output = crate::engine_inventory::probe_engine_version(binary)
        .context("Cannot start speech.cpp. Check its shared libraries")?;
    ensure!(
        reported_version(&output) == Some(pin.version.as_str()),
        "Expected speech.cpp {}, got {output}",
        pin.version
    );
    Ok(())
}

pub(crate) fn ensure_binary_installed() -> Result<PathBuf, Box<dyn std::error::Error>> {
    let pin = registry::speech_package().context("speech.cpp requires Windows or Linux x64")?;
    let directory = download::engine_bin()?.join(NAME);
    let filename = format!("{EXECUTABLE}{}", std::env::consts::EXE_SUFFIX);
    if let Some(binary) = download::find_executable_recursive(&directory, &filename) {
        verify_binary(&binary)?;
        return Ok(binary);
    }
    let name = pin
        .package
        .url
        .rsplit('/')
        .next()
        .context("Missing speech.cpp archive filename")?;
    std::fs::create_dir_all(&directory)?;
    download::download_and_extract_sized(
        &download::create_download_client()?,
        &pin.package.url,
        &directory,
        name,
        "[speech.cpp]",
        &pin.package.sha256,
        Some(pin.package.size_bytes),
    )?;
    let binary = download::find_executable_recursive(&directory, &filename)
        .context("speech.cpp archive is missing the executable")?;
    download::make_executable(&binary)?;
    verify_binary(&binary)?;
    Ok(binary)
}

// The Linux ZIP includes an unversioned symlink. Only extract the two regular
// files needed by the worker, using fixed destinations and the pinned digest.
#[cfg(target_os = "linux")]
pub(super) fn extract_linux_package(
    archive: &Path,
    stage: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let pin = registry::speech_package().context("Missing speech.cpp package")?;
    if download::file_sha256(archive)? != pin.package.sha256 {
        return Err("Unexpected speech.cpp archive checksum".into());
    }
    let mut zip = zip::ZipArchive::new(std::fs::File::open(archive)?)?;
    for name in ["speech", "libspeech.so.4"] {
        let mut entry = zip.by_name(name)?;
        if !entry.is_file() || entry.is_symlink() {
            return Err("Expected a regular speech.cpp file".into());
        }
        let mut out = std::fs::File::create_new(stage.join(name))?;
        std::io::copy(&mut entry, &mut out)?;
    }
    download::make_executable(&stage.join(EXECUTABLE))?;
    verify_binary(&stage.join(EXECUTABLE))?;
    Ok(())
}
