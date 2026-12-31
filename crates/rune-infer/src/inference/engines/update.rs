mod staging;
#[cfg(test)]
mod tests;

use super::audio::unsloth as audio_unsloth;
use super::sd_server::unsloth as sd_unsloth;
use super::whisper::unsloth as whisper_unsloth;
use super::{
    audio::windows_audio_assets,
    download,
    llama_server::install::{self, UNSLOTH_DIRECTORY, UNSLOTH_NAME, standard_directory},
};
use crate::{config::EngineKind, inference::AppState};
use std::{
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};
type UpdateResult<T> = Result<T, String>;
pub(crate) type ProgressReporter = Arc<dyn Fn(UpdateEvent) + Send + Sync>;

pub(crate) enum UpdateEvent {
    Progress(String),
    Download(download::DownloadProgress),
}

pub(crate) fn install_engine(
    state: Arc<AppState>,
    stop: Arc<AtomicBool>,
    name: &str,
    events: ProgressReporter,
) -> UpdateResult<String> {
    place_engine(state, stop, name, None, events)
}

/// Installs the reviewed package beside the installed engine and swaps the two once the new
/// one starts and reports the expected release.
pub(crate) fn replace_engine(
    state: Arc<AppState>,
    stop: Arc<AtomicBool>,
    installed: &crate::engine_inventory::EngineRow,
    events: ProgressReporter,
) -> UpdateResult<String> {
    place_engine(state, stop, installed.name, Some(installed), events)
}

fn place_engine(
    state: Arc<AppState>,
    stop: Arc<AtomicBool>,
    name: &str,
    installed: Option<&crate::engine_inventory::EngineRow>,
    events: ProgressReporter,
) -> UpdateResult<String> {
    let kind = crate::engine_inventory::install_engine_kind(name)
        .ok_or("Engine installation unavailable")?;
    let bin = crate::engine_inventory::bin_dir(&crate::engine_inventory::managed_root()?);
    let litert_directory = super::litert::directory_name();
    let onnx_directory = super::onnx::runtime::directory_name();
    let directory = match kind {
        EngineKind::LlamaServer if name == UNSLOTH_NAME => UNSLOTH_DIRECTORY,
        EngineKind::LlamaServer => standard_directory(&bin),
        EngineKind::LlamaServerPrism => "llama-prism",
        EngineKind::AudioCpp if name == audio_unsloth::NAME => audio_unsloth::NAME,
        EngineKind::AudioCpp => "audiocpp",
        EngineKind::SdServer if name == sd_unsloth::NAME => sd_unsloth::NAME,
        EngineKind::SdServer => "sd-server",
        EngineKind::Crispasr => "crispasr",
        EngineKind::NemoSpeech => "nemo-speech",
        EngineKind::SherpaOnnx => "sherpa-onnx",
        EngineKind::WhisperCpp if name == whisper_unsloth::NAME => whisper_unsloth::DIRECTORY,
        EngineKind::WhisperCpp => "whisper-cpp",
        EngineKind::Keyhole => "keyhole",
        EngineKind::Needle => "needle",
        EngineKind::Woof => return Err(super::woof::MANUAL_SETUP.into()),
        EngineKind::Basalt => "basalt",
        EngineKind::SpeechCpp => super::speech::NAME,
        EngineKind::TrellisCpp => super::trellis::NAME,
        EngineKind::Encoder => return Err("Encoder is built in and uses synthetic output".into()),
        EngineKind::Gnm => return Err("GNM is built into Rune Infer".into()),
        EngineKind::Litert => &litert_directory,
        EngineKind::Onnx => &onnx_directory,
    };
    if !crate::engine_inventory::INSTALL_PLATFORM {
        return Err(
            "Atomic no-overwrite engine installation is not available on this platform".into(),
        );
    }
    let emit = |message: String| {
        events(UpdateEvent::Progress(message));
    };
    let cancelled = if installed.is_some() {
        "Update cancelled"
    } else {
        "Installation cancelled"
    };
    let _reservation = staging::reserve(&state, kind, &stop, &events, cancelled)?;
    if crate::engine_inventory::WINDOWS_X64
        && kind == EngineKind::Litert
        && std::env::var_os("LITERT_LIBRARY_PATH").is_none()
    {
        let current = bin.join(directory).join("libLiteRt.dll");
        if super::litert::validate_runtime(&current).is_ok() {
            emit("Installing pinned LiteRT WebGPU and DXC sidecars".into());
            download::with_install_bin(bin.clone(), || crate::setup::install_engine(kind))
                .map_err(|error| error.to_string())?;
            return Ok("Installed verified LiteRT GPU + CPU runtime".into());
        }
    }
    if crate::engine_inventory::WINDOWS_X64
        && kind == EngineKind::Onnx
        && std::env::var_os("ONNX_RUNTIME_LIBRARY_PATH").is_none()
    {
        let current = bin.join(directory).join("onnxruntime.dll");
        if super::onnx::runtime::runtime_version(&current).as_deref()
            == Some(super::onnx::runtime::version_label(false).as_str())
        {
            emit("Installing pinned ONNX CUDA dependencies".into());
            download::with_install_bin(bin.clone(), || crate::setup::install_engine(kind))
                .map_err(|error| error.to_string())?;
            return Ok("Installed verified ONNX CPU + CUDA runtime".into());
        }
    }
    let paired_bin = bin.clone();
    stage_engine_install(
        bin,
        directory,
        kind,
        installed.is_some(),
        &stop,
        &events,
        |stage| {
            if kind == EngineKind::LlamaServer {
                let client =
                    download::create_download_client().map_err(|error| error.to_string())?;
                let release = super::registry::llama_distribution_release(&client, name)
                    .map_err(|error| error.to_string())?;
                install::install_release(&client, &release, stage.join(directory))
                    .map_err(|error| error.to_string())
            } else if name == whisper_unsloth::NAME {
                whisper_unsloth::install(&paired_bin, &stage.join(directory))
                    .map_err(|e| e.to_string())
            } else if name == sd_unsloth::NAME {
                sd_unsloth::install(&stage.join(directory)).map_err(|e| e.to_string())
            } else if name == audio_unsloth::NAME {
                audio_unsloth::install(&stage.join(directory)).map_err(|e| e.to_string())
            } else {
                download::with_install_bin(stage, || crate::setup::install_engine(kind))
            }
        },
        |path| {
            if let Some(installed) = installed {
                validate_install_binary(kind, path)?;
                let mut replacement = installed.clone();
                replacement.version = crate::engine_inventory::installed_version(name, path, true)
                    .ok_or("The new engine does not report its version")?;
                if crate::engine_releases::release_status(&replacement) != "Up to date" {
                    return Err(format!(
                        "The new engine reports {}, not release {}",
                        replacement.version, installed.latest
                    ));
                }
                return Ok(());
            }
            if name == audio_unsloth::NAME {
                if !audio_unsloth::verified_binary(path) {
                    return Err("Unsloth audio.cpp does not report the pinned release".into());
                }
                return audio_unsloth::cuda_ready(path)
                    .then_some(())
                    .ok_or_else(|| {
                        "Unsloth audio.cpp could not initialize its CUDA backend".into()
                    });
            }
            if name == sd_unsloth::NAME {
                if !sd_unsloth::verified_binary(path) {
                    return Err("Unsloth sd-server does not report the pinned release".into());
                }
                return sd_unsloth::cuda_ready(path).then_some(()).ok_or_else(|| {
                    "Unsloth sd-server could not initialize CUDA. Check the CUDA runtime on PATH."
                        .into()
                });
            }
            if name == whisper_unsloth::NAME {
                return whisper_unsloth::bundled_server(
                    path.parent().ok_or("Missing engine directory")?,
                )
                .map(|_| ())
                .map_err(|error| error.to_string());
            }
            validate_install_binary(kind, path)
        },
    )
}

fn stage_engine_install(
    bin: PathBuf,
    directory: &str,
    kind: EngineKind,
    replace: bool,
    stop: &AtomicBool,
    events: &ProgressReporter,
    installer: impl FnOnce(PathBuf) -> UpdateResult<PathBuf>,
    validate: impl FnOnce(&Path) -> UpdateResult<()>,
) -> UpdateResult<String> {
    let emit = |message: String| {
        events(UpdateEvent::Progress(message));
    };
    std::fs::create_dir_all(&bin).map_err(|e| e.to_string())?;
    let meta = std::fs::symlink_metadata(&bin).map_err(|e| e.to_string())?;
    if !meta.is_dir() || meta.file_type().is_symlink() {
        return Err("Engine directory is not a regular directory".into());
    }
    let bin = std::fs::canonicalize(&bin).map_err(|e| e.to_string())?;
    let destination = bin.join(directory);
    let incomplete = if replace {
        let meta = std::fs::symlink_metadata(&destination).map_err(|e| e.to_string())?;
        if !meta.is_dir() || meta.file_type().is_symlink() {
            return Err("Managed engine directory is not a regular directory".into());
        }
        ensure_no_links(&destination)?;
        false
    } else {
        incomplete_installation(&destination, kind)?
    };
    let id = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|e| e.to_string())?
        .as_nanos();
    let stage = bin.join(format!(".engine-install-{}-{id}", std::process::id()));
    std::fs::create_dir(&stage).map_err(|e| e.to_string())?;
    let result = (|| {
        emit(
            match kind {
                EngineKind::Needle => "Checking approved Needle distribution and SHA-256",
                EngineKind::Litert | EngineKind::Onnx if super::linux_cpu::SUPPORTED => {
                    "Checking pinned Linux CPU runtime and SHA-256"
                }
                EngineKind::Litert => "Checking the pinned LiteRT CPU + GPU runtime and SHA-256",
                EngineKind::Onnx => {
                    "Checking the pinned ONNX Runtime and NVIDIA CUDA 12 dependencies"
                }
                _ => "Checking release · stable preferred",
            }
            .into(),
        );
        let tx = events.clone();
        let path = download::with_progress(
            move |p| staging::report(&tx, p),
            || installer(stage.clone()),
        )?;
        let engine_dir = stage.join(directory);
        let resolved_engine = std::fs::canonicalize(&engine_dir)
            .map_err(|_| "Installer did not produce a managed engine in the staging directory")?;
        let resolved_binary = std::fs::canonicalize(&path).map_err(|e| e.to_string())?;
        if resolved_engine.parent() != Some(stage.as_path())
            || !resolved_binary.starts_with(&resolved_engine)
            || !resolved_binary.is_file()
        {
            return Err(
                "Installer resolved an external executable; no managed installation was made"
                    .into(),
            );
        }
        ensure_no_links(&engine_dir)?;
        validate(&resolved_binary)?;
        if stop.load(Ordering::Relaxed) {
            return Err("Installation cancelled".into());
        }
        emit("Installing verified engine".into());
        if replace {
            preserve_extras(&destination, &engine_dir)?;
            let backup = bin.join(format!(".{directory}-backup-{}-{id}", std::process::id()));
            publish_repaired_engine(&engine_dir, &destination, &backup)?;
            // The extra files of the old bundle were copied and the new engine has started.
            if let Err(error) = std::fs::remove_dir_all(&backup) {
                tracing::warn!(path = %backup.display(), %error, "Old engine files remain after an update");
            }
            Ok(format!("Updated {kind}"))
        } else if incomplete {
            if !incomplete_installation(&destination, kind)? {
                return Err(
                    "Incomplete engine directory changed during installation; retry".into(),
                );
            }
            let backup = bin.join(format!(
                ".{directory}-incomplete-{}-{id}",
                std::process::id()
            ));
            publish_repaired_engine(&engine_dir, &destination, &backup)?;
            Ok(format!(
                "Installed {kind}; previous files preserved at {}",
                backup.display()
            ))
        } else {
            publish_new_engine(&engine_dir, &destination).map_err(|e| {
                format!("Cannot publish installation without overwriting existing files: {e}")
            })?;
            Ok(format!("Installed {kind}"))
        }
    })();
    staging::cleanup(&bin, &stage);
    result
}

fn incomplete_installation(destination: &Path, kind: EngineKind) -> UpdateResult<bool> {
    let meta = match std::fs::symlink_metadata(destination) {
        Ok(meta) => meta,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(format!("Cannot inspect engine directory: {error}")),
    };
    if !meta.is_dir() || meta.file_type().is_symlink() {
        return Err(
            "Existing engine location is not a regular directory; installation refused".into(),
        );
    }
    ensure_no_links(destination)?;
    let executable = match kind {
        EngineKind::LlamaServer | EngineKind::LlamaServerPrism => "llama-server",
        EngineKind::AudioCpp
            if destination
                .file_name()
                .is_some_and(|name| name == audio_unsloth::NAME) =>
        {
            audio_unsloth::EXECUTABLE
        }
        EngineKind::AudioCpp => "audiocpp_cli",
        EngineKind::SdServer => "sd-server",
        EngineKind::Crispasr => "crispasr",
        EngineKind::NemoSpeech => "nemo-speech",
        EngineKind::SherpaOnnx => "sherpa-onnx-keyword-spotter",
        EngineKind::WhisperCpp
            if destination
                .file_name()
                .is_some_and(|name| name == whisper_unsloth::DIRECTORY) =>
        {
            "whisper-server"
        }
        EngineKind::WhisperCpp => "whisper-cli",
        EngineKind::Needle => "needle",
        EngineKind::Woof => super::woof::EXECUTABLE,
        EngineKind::Keyhole => "keyhole-engine",
        EngineKind::Basalt => "basalt",
        EngineKind::SpeechCpp => super::speech::EXECUTABLE,
        EngineKind::TrellisCpp => super::trellis::EXECUTABLE,
        EngineKind::Encoder => return Err("Encoder is built in".into()),
        EngineKind::Gnm => return Err("GNM is built into Rune Infer".into()),
        EngineKind::Litert => super::litert::library_name()?,
        EngineKind::Onnx => super::onnx::runtime::library_name()?,
    };
    if [executable.to_string(), format!("{executable}.exe")]
        .iter()
        .any(|name| download::find_executable_recursive(destination, name).is_some())
    {
        return Err("Engine executable already exists; use update instead of install".into());
    }
    Ok(true)
}

fn publish_repaired_engine(source: &Path, destination: &Path, backup: &Path) -> UpdateResult<()> {
    publish_new_engine(destination, backup)
        .map_err(|e| format!("Cannot preserve previous engine files: {e}"))?;
    if let Err(error) = publish_new_engine(source, destination) {
        return match publish_new_engine(backup, destination) {
            Ok(()) => Err(format!(
                "Cannot install engine; previous files restored: {error}"
            )),
            Err(restore) => Err(format!(
                "Cannot install engine: {error}. Previous files preserved at {} (restore failed: {restore})",
                backup.display()
            )),
        };
    }
    Ok(())
}

fn publish_new_engine(source: &Path, destination: &Path) -> std::io::Result<()> {
    // Windows refuses to move a folder while a file in it is open, which antivirus scans and
    // version checks do for a moment after unpacking.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    loop {
        match crate::model_registry::rename_no_replace(source, destination) {
            Err(error)
                if cfg!(windows)
                    && matches!(error.raw_os_error(), Some(5 | 32))
                    && std::time::Instant::now() < deadline =>
            {
                std::thread::sleep(std::time::Duration::from_millis(250));
            }
            result => return result,
        }
    }
}

fn validate_install_binary(kind: EngineKind, path: &Path) -> UpdateResult<()> {
    if kind == EngineKind::Keyhole {
        return super::llama_server::keyhole::installed_version(path)
            .map(|_| ())
            .ok_or_else(|| "Keyhole installation checksum mismatch".into());
    }
    if kind == EngineKind::Basalt {
        return super::basalt::verify_binary(path).map_err(|error| error.to_string());
    }
    if kind == EngineKind::SpeechCpp {
        return super::speech::verify_binary(path).map_err(|error| error.to_string());
    }
    if kind == EngineKind::TrellisCpp {
        return super::trellis::verify_binary(path).map_err(|error| error.to_string());
    }
    if kind == EngineKind::Onnx {
        return (super::onnx::runtime::runtime_version(path).as_deref()
            == Some(super::onnx::runtime::version_label(!super::linux_cpu::SUPPORTED).as_str()))
        .then_some(())
        .ok_or_else(|| "ONNX Runtime bundle is incomplete or unverified".into());
    }
    if kind == EngineKind::Litert {
        return super::litert::validate_runtime(path).map_err(|e| e.to_string());
    }
    if kind == EngineKind::Needle {
        let output = candidate_output(path, "--help")?;
        if !output.contains("--model")
            || !output.contains("--tools")
            || !output.contains("--prompt")
        {
            return Err("Needle startup check returned an unexpected CLI interface".into());
        }
        return Ok(());
    }
    let version =
        candidate_version(path).map_err(|e| format!("Cannot verify engine startup: {e}"))?;
    if kind == EngineKind::SdServer && super::sd_server::reported_version(&version).is_none() {
        return Err("Cannot verify SD-server commit identity from its version output".into());
    }
    if kind == EngineKind::WhisperCpp && !version.contains("whisper.cpp version:") {
        return Err("Cannot verify whisper.cpp version".into());
    }
    if kind == EngineKind::Crispasr && crispasr_version(&version).is_none() {
        return Err("Cannot verify CrispASR version".into());
    }
    Ok(())
}

pub(crate) fn update_llama(
    state: Arc<AppState>,
    name: &str,
    stop: Arc<AtomicBool>,
    expected_tag: String,
    expected_build: Option<String>,
    expected_registry_release: Option<u64>,
    events: ProgressReporter,
) -> UpdateResult<String> {
    if !cfg!(all(windows, target_arch = "x86_64")) {
        return Err("llama-server updates are currently supported on Windows x64 only".into());
    }
    let bin = download::engine_bin()?;
    let (kind, directory) = match name {
        UNSLOTH_NAME => (EngineKind::LlamaServer, UNSLOTH_DIRECTORY),
        "llama-server" => (EngineKind::LlamaServer, standard_directory(&bin)),
        "llama-server-prism" => (EngineKind::LlamaServerPrism, "llama-prism"),
        _ => return Err("Unsupported llama-server engine kind".into()),
    };
    let _reservation = staging::reserve(&state, kind, &stop, &events, "Update cancelled")?;
    let client = download::create_download_client().map_err(|e| e.to_string())?;
    let release = super::registry::llama_distribution_release(&client, name)
        .map_err(|error| error.to_string())?;
    let (build, commit) = if kind == EngineKind::LlamaServerPrism {
        let (build, commit) =
            checked_prism_build(&release, &expected_tag, expected_build.as_deref())?;
        (build, Some(commit))
    } else {
        (
            checked_llama_build(&release, &expected_tag, expected_build.as_deref())?,
            release["rune_commit"].as_str().map(str::to_owned),
        )
    };
    let current = bin.join(directory);
    for directory in [bin.as_path(), current.as_path()] {
        let meta = std::fs::symlink_metadata(directory).map_err(|e| e.to_string())?;
        if !meta.is_dir() || meta.file_type().is_symlink() {
            return Err("Managed engine location is not a regular directory".into());
        }
    }
    ensure_no_links(&current)?;
    let exe = download::find_executable_recursive(&current, "llama-server.exe")
        .ok_or("Managed llama-server executable not found")?;
    let installed_output = candidate_version(&exe)?;
    let installed = llama_binary_build(&installed_output)
        .ok_or("Cannot verify installed llama-server build")?;
    if kind == EngineKind::LlamaServer {
        match checked_registry_order(&release, expected_registry_release, installed, build)? {
            std::cmp::Ordering::Less => (),
            std::cmp::Ordering::Equal | std::cmp::Ordering::Greater => {
                return Ok(
                    "Installed registry release is current or newer; no download needed".into(),
                );
            }
        }
    } else {
        let selected_number = release["rune_registry_release"]
            .as_u64()
            .ok_or("Registry release number missing")?;
        if expected_registry_release != Some(selected_number) {
            return Err("The selected registry release changed; check versions again".into());
        }
        let versions: std::collections::BTreeMap<String, u64> =
            serde_json::from_value(release["rune_registry_revisions"].clone())
                .map_err(|_| "Invalid registry version order")?;
        if versions.get(&expected_tag) != Some(&selected_number) {
            return Err("Selected registry release identity does not match its order".into());
        }
        let installed_commit = installed_output
            .split_once("commit ")
            .and_then(|(_, tail)| tail.split(|c: char| !c.is_ascii_hexdigit()).next())
            .ok_or("Cannot verify installed Prism commit")?;
        match super::registry::compare_prism_revision(
            &versions,
            installed,
            installed_commit,
            &expected_tag,
        )
        .ok_or("Installed Prism build is not in the registry; update refused")?
        {
            std::cmp::Ordering::Less => (),
            _ => {
                return Ok(
                    "Installed registry release is current or newer; no download needed".into(),
                );
            }
        }
    }
    stage_engine_update(
        bin,
        directory,
        &stop,
        &events,
        |stage| {
            super::llama_server::install::install_release(&client, &release, stage)
                .map_err(|e| e.to_string())
        },
        |path| {
            let output = candidate_version(path)?;
            if !llama_version_matches(&output, build, commit.as_deref()) {
                return Err(format!(
                    "Replacement does not match selected llama-server release {expected_tag} (build b{build})"
                ));
            }
            Ok(())
        },
    )
}

fn checked_registry_order(
    release: &serde_json::Value,
    expected: Option<u64>,
    installed: u64,
    selected: u64,
) -> UpdateResult<std::cmp::Ordering> {
    let selected_number = release["rune_registry_release"]
        .as_u64()
        .ok_or("Registry release number missing")?;
    if expected != Some(selected_number) {
        return Err("The selected registry release changed; check versions again".into());
    }
    let versions: std::collections::BTreeMap<u64, u64> =
        serde_json::from_value(release["rune_registry_versions"].clone())
            .map_err(|_| "Invalid registry version order")?;
    if versions.get(&selected) != Some(&selected_number) {
        return Err("Selected registry release identity does not match its order".into());
    }
    super::registry::compare_llama_build(&versions, installed, selected)
        .ok_or_else(|| "Installed llama-server build is not in the registry; update refused".into())
}

fn checked_llama_build(
    release: &serde_json::Value,
    tag: &str,
    build_tag: Option<&str>,
) -> UpdateResult<u64> {
    if release["tag_name"].as_str() != Some(tag) || release["rune_build_tag"].as_str() != build_tag
    {
        return Err(
            "The selected release or binary build has changed; check versions again".into(),
        );
    }
    let build = build_tag
        .unwrap_or(tag)
        .strip_prefix('b')
        .filter(|value| !value.is_empty() && value.bytes().all(|c| c.is_ascii_digit()))
        .and_then(|value| value.parse().ok())
        .ok_or("Release has no verifiable llama-server build identity; update refused")?;
    Ok(build)
}

fn checked_prism_build(
    release: &serde_json::Value,
    tag: &str,
    build_tag: Option<&str>,
) -> UpdateResult<(u64, String)> {
    if release["tag_name"].as_str() != Some(tag) || release["rune_build_tag"].as_str() != build_tag
    {
        return Err("The selected Prism release has changed; check versions again".into());
    }
    let (build, commit) = tag
        .strip_prefix("prism-b")
        .and_then(|value| value.split_once('-'))
        .ok_or("Prism release has no verifiable build and commit identity")?;
    if build.is_empty()
        || !build.bytes().all(|c| c.is_ascii_digit())
        || !(7..=40).contains(&commit.len())
        || !commit.bytes().all(|c| c.is_ascii_hexdigit())
    {
        return Err("Prism release has an invalid build or commit identity".into());
    }
    Ok((
        build.parse().map_err(|_| "Invalid Prism build number")?,
        commit.to_ascii_lowercase(),
    ))
}

fn llama_version_matches(output: &str, build: u64, commit: Option<&str>) -> bool {
    if llama_binary_build(output) != Some(build) {
        return false;
    }
    commit.is_none_or(|expected| {
        let actual = output
            .split_once("commit ")
            .map(|(_, tail)| {
                tail.split(|c: char| !c.is_ascii_hexdigit())
                    .next()
                    .unwrap_or("")
                    .to_ascii_lowercase()
            })
            .unwrap_or_default();
        actual.len() >= 7 && (actual.starts_with(expected) || expected.starts_with(&actual))
    })
}

fn llama_binary_build(output: &str) -> Option<u64> {
    let tail = output.split("build ").nth(1)?;
    tail.split(|c: char| !c.is_ascii_digit())
        .next()?
        .parse()
        .ok()
}

fn stage_engine_update(
    bin: PathBuf,
    directory: &str,
    stop: &AtomicBool,
    events: &ProgressReporter,
    installer: impl FnOnce(PathBuf) -> UpdateResult<PathBuf>,
    validate: impl FnOnce(&Path) -> UpdateResult<()>,
) -> UpdateResult<String> {
    let meta = std::fs::symlink_metadata(&bin).map_err(|e| e.to_string())?;
    if !meta.is_dir() || meta.file_type().is_symlink() {
        return Err("Engine directory is not a regular directory".into());
    }
    let bin = std::fs::canonicalize(bin).map_err(|e| e.to_string())?;
    let current = bin.join(directory);
    let meta = std::fs::symlink_metadata(&current).map_err(|e| e.to_string())?;
    if !meta.is_dir() || meta.file_type().is_symlink() {
        return Err("Managed engine directory is not a regular directory".into());
    }
    ensure_no_links(&current)?;
    staging::with_update_stage(&bin, directory, |stage, backup| {
        if stop.load(Ordering::Relaxed) {
            return Err("Update cancelled".into());
        }
        events(UpdateEvent::Progress(
            "Downloading verified release packages".into(),
        ));
        let tx = events.clone();
        let path = download::with_progress(
            move |progress| {
                tx(UpdateEvent::Download(progress));
            },
            || installer(stage.to_owned()),
        )?;
        let path = std::fs::canonicalize(path).map_err(|e| e.to_string())?;
        if !path.starts_with(stage) || !path.is_file() {
            return Err("Installer returned an external executable; update refused".into());
        }
        ensure_no_links(stage)?;
        events(UpdateEvent::Progress("Checking replacement engine".into()));
        validate(&path)?;
        preserve_extras(&current, stage)?;
        if stop.load(Ordering::Relaxed) {
            return Err("Update cancelled".into());
        }
        events(UpdateEvent::Progress("Installing verified engine".into()));
        publish_repaired_engine(stage, &current, backup)?;
        Ok(format!(
            "Updated {directory}; previous files preserved at {}",
            backup.display()
        ))
    })
}

pub(crate) fn update_keyhole(
    state: Arc<AppState>,
    stop: Arc<AtomicBool>,
    expected_tag: String,
    events: ProgressReporter,
) -> UpdateResult<String> {
    use super::llama_server::keyhole;
    let pin = super::registry::keyhole_package().ok_or("Keyhole release unavailable")?;
    if expected_tag != pin.version {
        return Err("Keyhole release changed; refresh the engine list".into());
    }
    let _reservation = staging::reserve(
        &state,
        EngineKind::Keyhole,
        &stop,
        &events,
        "Update cancelled",
    )?;
    let bin = download::engine_bin()?;
    if keyhole::binary()
        .ok()
        .and_then(|p| keyhole::installed_version(&p))
        .is_some()
    {
        return Ok("Keyhole is current".into());
    }
    stage_engine_update(
        bin,
        "keyhole",
        &stop,
        &events,
        |stage| keyhole::install_package(&stage).map_err(|e| e.to_string()),
        |path| validate_install_binary(EngineKind::Keyhole, path),
    )
}
pub(crate) fn update_basalt(
    state: Arc<AppState>,
    stop: Arc<AtomicBool>,
    expected_tag: String,
    events: ProgressReporter,
) -> UpdateResult<String> {
    use super::basalt;

    if !basalt::supported_host() {
        return Err("Basalt requires Windows or Linux x64, NVIDIA Blackwell and CUDA 13".into());
    }
    let release = super::registry::basalt_package().ok_or("Basalt release unavailable")?;
    if expected_tag != release.tag {
        return Err("The selected Basalt release changed; check versions again".into());
    }
    let _reservation = staging::reserve(
        &state,
        EngineKind::Basalt,
        &stop,
        &events,
        "Update cancelled",
    )?;
    let bin = download::engine_bin()?;
    let current = bin.join(basalt::NAME);
    for directory in [&bin, &current] {
        let meta = std::fs::symlink_metadata(directory).map_err(|e| e.to_string())?;
        if !meta.is_dir() || meta.file_type().is_symlink() {
            return Err("Managed engine location is not a regular directory".into());
        }
    }
    ensure_no_links(&current)?;
    let binary = basalt::binary_in(&current).ok_or("Managed Basalt executable not found")?;
    let installed = crate::engine_inventory::probe_engine_version(&binary)
        .and_then(|version| semantic_version(&version))
        .ok_or("Cannot verify installed Basalt version")?;
    let selected = semantic_version(&release.tag).ok_or("Invalid registry Basalt version")?;
    if installed >= selected {
        return Ok("Installed registry release is current or newer; no download needed".into());
    }
    stage_engine_update(
        bin,
        basalt::NAME,
        &stop,
        &events,
        |stage| basalt::install_package(&stage).map_err(|error| error.to_string()),
        |binary| basalt::verify_binary(binary).map_err(|error| error.to_string()),
    )
}

pub(crate) fn update_nemo(
    state: Arc<AppState>,
    stop: Arc<AtomicBool>,
    expected_tag: String,
    expected_registry_release: Option<u64>,
    events: ProgressReporter,
) -> UpdateResult<String> {
    if !cfg!(all(windows, target_arch = "x86_64")) {
        return Err("NeMo Speech updates are currently supported on Windows x64 only".into());
    }
    let _reservation = staging::reserve(
        &state,
        EngineKind::NemoSpeech,
        &stop,
        &events,
        "Update cancelled",
    )?;
    let client = download::create_download_client().map_err(|e| e.to_string())?;
    let release = super::registry::nemo_release(&client).map_err(|e| e.to_string())?;
    let expected = checked_nemo_release(&release, &expected_tag)?;
    let bin = download::engine_bin()?;
    let current = bin.join("nemo-speech");
    for directory in [bin.as_path(), current.as_path()] {
        let meta = std::fs::symlink_metadata(directory).map_err(|e| e.to_string())?;
        if !meta.is_dir() || meta.file_type().is_symlink() {
            return Err("Managed engine location is not a regular directory".into());
        }
    }
    ensure_no_links(&current)?;
    let exe = download::find_executable_recursive(&current, "nemo-speech.exe")
        .ok_or("Managed NeMo Speech executable not found")?;
    let installed = nemo_binary_version(&candidate_version(&exe)?)
        .ok_or("Cannot verify installed NeMo Speech version")?;
    match checked_nemo_registry_order(
        &release,
        expected_registry_release,
        installed,
        &expected_tag,
    )? {
        std::cmp::Ordering::Less => (),
        std::cmp::Ordering::Equal | std::cmp::Ordering::Greater => {
            return Ok("Installed registry release is current or newer; no download needed".into());
        }
    }
    stage_engine_update(
        bin,
        "nemo-speech",
        &stop,
        &events,
        |stage| {
            super::nemo_speech::NemoSpeechEngine::install_release(&client, &release, stage)
                .map_err(|e| e.to_string())
        },
        |path| {
            if nemo_binary_version(&candidate_version(path)?) != Some(expected) {
                return Err(format!(
                    "Replacement does not match selected NeMo Speech release {expected_tag}"
                ));
            }
            Ok(())
        },
    )
}

fn checked_nemo_registry_order(
    release: &serde_json::Value,
    expected_release: Option<u64>,
    installed: (u64, u64, u64),
    selected: &str,
) -> UpdateResult<std::cmp::Ordering> {
    let number = release["rune_registry_release"]
        .as_u64()
        .ok_or("NeMo registry release number missing")?;
    if expected_release != Some(number) {
        return Err("The selected registry release changed; check versions again".into());
    }
    let versions: std::collections::BTreeMap<String, u64> =
        serde_json::from_value(release["rune_registry_revisions"].clone())
            .map_err(|_| "Invalid NeMo registry version order")?;
    if versions.get(selected.trim_start_matches('v')) != Some(&number) {
        return Err("NeMo registry release identity does not match its order".into());
    }
    let installed = format!("{}.{}.{}", installed.0, installed.1, installed.2);
    super::registry::compare_nemo_revision(&versions, &installed, selected).ok_or_else(|| {
        "Installed NeMo Speech version is not in the registry; update refused".into()
    })
}

fn checked_nemo_release(release: &serde_json::Value, tag: &str) -> UpdateResult<(u64, u64, u64)> {
    if release["tag_name"].as_str() != Some(tag) {
        return Err("The selected NeMo Speech release has changed; check versions again".into());
    }
    if tag.split_whitespace().count() != 1 {
        return Err("NeMo Speech release has no verifiable version".into());
    }
    semantic_version(tag).ok_or("NeMo Speech release has no verifiable version".into())
}

fn nemo_binary_version(output: &str) -> Option<(u64, u64, u64)> {
    let version = output
        .trim()
        .strip_prefix("nemo-speech ")?
        .split_whitespace()
        .next()?;
    semantic_version(version)
}

pub(crate) fn update_sd(
    state: Arc<AppState>,
    stop: Arc<AtomicBool>,
    expected_tag: String,
    expected_registry_release: Option<u64>,
    events: ProgressReporter,
) -> UpdateResult<String> {
    if !cfg!(all(windows, target_arch = "x86_64")) {
        return Err("SD-server updates are currently supported on Windows x64 only".into());
    }
    let _reservation = staging::reserve(
        &state,
        EngineKind::SdServer,
        &stop,
        &events,
        "Update cancelled",
    )?;
    let client = download::create_download_client().map_err(|e| e.to_string())?;
    let release = super::registry::sd_release(&client).map_err(|e| e.to_string())?;
    if release["tag_name"].as_str() != Some(expected_tag.as_str()) {
        return Err("The selected SD-server release has changed; check versions again".into());
    }
    let selected = super::sd_server::release_commit(&expected_tag)
        .ok_or("Selected SD-server release has no verifiable commit identity")?;
    let bin = download::engine_bin()?;
    let current = bin.join("sd-server");
    for directory in [bin.as_path(), current.as_path()] {
        let meta = std::fs::symlink_metadata(directory).map_err(|e| e.to_string())?;
        if !meta.is_dir() || meta.file_type().is_symlink() {
            return Err("Managed engine location is not a regular directory".into());
        }
    }
    ensure_no_links(&current)?;
    let exe = download::find_executable_recursive(&current, "sd-server.exe")
        .ok_or("Managed SD-server executable not found")?;
    let installed = super::sd_server::reported_version(&candidate_version(&exe)?)
        .ok_or("Cannot verify installed SD-server commit")?;
    let number = release["rune_registry_release"]
        .as_u64()
        .ok_or("SD-server registry release missing")?;
    if expected_registry_release != Some(number) {
        return Err("The selected registry release changed; check versions again".into());
    }
    let versions: std::collections::BTreeMap<String, u64> =
        serde_json::from_value(release["rune_registry_revisions"].clone())
            .map_err(|_| "Invalid SD-server registry order")?;
    if versions.get(selected) != Some(&number) {
        return Err("SD-server release identity does not match its order".into());
    }
    let order = super::registry::compare_sd_registry(&versions, &installed, &expected_tag)
        .ok_or("Installed SD-server commit is not in the registry; update refused")?;
    if order == std::cmp::Ordering::Greater {
        return Err("Selected SD-server registry release is older; downgrade refused".into());
    }
    if super::sd_server::revision_matches(&installed, &expected_tag) == Some(true) {
        return Ok("Already up to date; no download needed".into());
    }
    let installed_commit = installed
        .strip_prefix("commit ")
        .ok_or("Missing installed commit")?;
    events(UpdateEvent::Progress(
        "Verifying selected release ancestry".into(),
    ));
    let comparison_url = release["rune_comparison_url"]
        .as_str()
        .ok_or("Registry comparison source missing")?;
    let comparison =
        download::compare_sd_commits(&client, comparison_url, installed_commit, selected)
            .map_err(|e| format!("Cannot verify SD-server release order; update refused: {e}"))?;
    if !sd_update_is_forward(installed_commit, &comparison)? {
        return Ok("Already up to date; no download needed".into());
    }
    stage_engine_update(
        bin,
        "sd-server",
        &stop,
        &events,
        |stage| {
            super::sd_server::SdServerEngine::install_release(&client, &release, stage)
                .map_err(|e| e.to_string())
        },
        |path| {
            let version = super::sd_server::reported_version(&candidate_version(path)?)
                .ok_or("Cannot verify replacement SD-server commit")?;
            if super::sd_server::revision_matches(&version, &expected_tag) != Some(true) {
                return Err("Replacement SD-server commit does not match selected release".into());
            }
            Ok(())
        },
    )
}

fn sd_update_is_forward(installed: &str, comparison: &serde_json::Value) -> UpdateResult<bool> {
    if !(7..=40).contains(&installed.len()) || !installed.bytes().all(|c| c.is_ascii_hexdigit()) {
        return Err("Invalid installed SD-server commit identity".into());
    }
    let base = comparison["base_commit"]["sha"].as_str().unwrap_or("");
    if base.len() != 40
        || !base.bytes().all(|c| c.is_ascii_hexdigit())
        || !base
            .to_ascii_lowercase()
            .starts_with(&installed.to_ascii_lowercase())
    {
        return Err(
            "SD-server comparison does not identify the installed commit; update refused".into(),
        );
    }
    let merge = comparison["merge_base_commit"]["sha"]
        .as_str()
        .unwrap_or("");
    match (
        comparison["status"].as_str(),
        comparison["ahead_by"].as_u64(),
        comparison["behind_by"].as_u64(),
    ) {
        (Some("ahead"), Some(ahead), Some(0)) if ahead > 0 && merge.eq_ignore_ascii_case(base) => {
            Ok(true)
        }
        (Some("identical"), Some(0), Some(0)) if merge.eq_ignore_ascii_case(base) => Ok(false),
        (Some("behind"), _, _) => {
            Err("Selected SD-server release is older than installed; downgrade refused".into())
        }
        _ => Err(
            "Selected SD-server release is divergent or its ancestry is unknown; update refused"
                .into(),
        ),
    }
}

pub(crate) fn update_needle(
    state: Arc<AppState>,
    stop: Arc<AtomicBool>,
    expected: String,
    events: ProgressReporter,
) -> UpdateResult<String> {
    use super::needle;
    if !cfg!(all(windows, target_arch = "x86_64")) {
        return Err("Needle updates are currently supported on Windows x64 only".into());
    }
    let selected = expected
        .strip_prefix("revision ")
        .filter(|value| value.len() == 40 && value.bytes().all(|c| c.is_ascii_hexdigit()))
        .ok_or("Selected Needle revision is invalid; check versions again")?;
    let _reservation = staging::reserve(
        &state,
        EngineKind::Needle,
        &stop,
        &events,
        "Update cancelled",
    )?;
    let bin = download::engine_bin()?;
    let current = bin.join("needle");
    for directory in [bin.as_path(), current.as_path()] {
        let meta = std::fs::symlink_metadata(directory).map_err(|e| e.to_string())?;
        if !meta.is_dir() || meta.file_type().is_symlink() {
            return Err("Managed engine location is not a regular directory".into());
        }
    }
    ensure_no_links(&current)?;
    let installed = needle::installed_revision(&current.join("needle.exe"))
        .ok_or("Cannot verify installed Needle receipt and binary checksum; update refused")?;
    if installed.eq_ignore_ascii_case(&expected) {
        return Ok("Already up to date; no download needed".into());
    }
    let client = download::create_download_client().map_err(|e| e.to_string())?;
    let metadata = needle::latest_metadata(&client).map_err(|e| e.to_string())?;
    if metadata["sha"].as_str() != Some(selected) {
        return Err("Selected Needle revision has changed; check versions again".into());
    }
    events(UpdateEvent::Progress(
        "Verifying selected revision ancestry".into(),
    ));
    needle::verify_forward_update(&client, installed.trim_start_matches("revision "), selected)
        .map_err(|e| e.to_string())?;
    stage_engine_update(
        bin,
        "needle",
        &stop,
        &events,
        |stage| {
            needle::NeedleEngine::install_release(&client, &metadata, stage)
                .map_err(|e| e.to_string())
        },
        |path| {
            validate_install_binary(EngineKind::Needle, path)?;
            if needle::installed_revision(path).as_deref() != Some(expected.as_str()) {
                return Err("Replacement Needle receipt or binary checksum does not match selected revision".into());
            }
            Ok(())
        },
    )
}

pub(crate) fn update_audio(
    state: Arc<AppState>,
    stop: Arc<AtomicBool>,
    expected_tag: String,
    expected_registry_release: Option<u64>,
    events: ProgressReporter,
) -> UpdateResult<String> {
    let emit = |message: String| {
        events(UpdateEvent::Progress(message));
    };
    if !cfg!(all(windows, target_arch = "x86_64")) {
        return Err("audio.cpp updates are currently supported on Windows x64 only".into());
    }
    let _reservation = staging::reserve(
        &state,
        EngineKind::AudioCpp,
        &stop,
        &events,
        "Update cancelled",
    )?;
    let bin = download::engine_bin()?;
    let current = bin.join("audiocpp");
    let exe_name = if cfg!(windows) {
        "audiocpp_cli.exe"
    } else {
        "audiocpp_cli"
    };
    let current_exe = current.join(exe_name);
    let current_exe = if current_exe.is_file() {
        current_exe
    } else {
        download::find_executable_recursive(&current, exe_name)
            .ok_or("Installed audio.cpp executable not found")?
    };
    let installed_version = candidate_version(&current_exe)
        .map_err(|e| format!("Cannot verify installed audio.cpp version: {e}"))?;
    emit("Checking release assets".into());
    let client = download::create_download_client().map_err(|e| e.to_string())?;
    let release = super::registry::audio_release(&client).map_err(|e| e.to_string())?;
    if !audio_update_needed(
        &release,
        &expected_tag,
        expected_registry_release,
        &installed_version,
    )? {
        return Ok("Installed registry release is current or newer; no download needed".into());
    }
    let assets = release["assets"]
        .as_array()
        .ok_or("Release has no assets")?;
    let selected = windows_audio_assets(assets, download::detect_host_cuda_version())
        .map_err(|e| e.to_string())?;
    let packages: Vec<_> = selected
        .into_iter()
        .map(|asset| {
            let (name, url) =
                download::extract_release_asset_info(asset).map_err(|e| e.to_string())?;
            let sha = download::asset_sha256(std::slice::from_ref(asset), &name)
                .map_err(|e| e.to_string())?;
            let size = asset["size"]
                .as_u64()
                .ok_or("Registry artifact size missing")?;
            Ok((name, url, sha, size))
        })
        .collect::<UpdateResult<_>>()?;
    let bin_info = std::fs::symlink_metadata(&bin).map_err(|e| e.to_string())?;
    if !bin_info.is_dir() || bin_info.file_type().is_symlink() {
        return Err("Engine directory is not a regular directory".into());
    }
    let metadata = std::fs::symlink_metadata(&current).map_err(|e| e.to_string())?;
    if !metadata.is_dir() || metadata.file_type().is_symlink() {
        return Err("Managed audio.cpp directory is not a regular directory".into());
    }
    staging::update_archive(
        &bin,
        &current,
        BackupKind::Audio,
        &stop,
        &events,
        &expected_tag,
        |stage| {
            for (name, url, sha, size) in packages {
                if stop.load(Ordering::Relaxed) {
                    return Err("Update cancelled".into());
                }
                staging::download_package(
                    &client,
                    stage,
                    &name,
                    &url,
                    &sha,
                    Some(size),
                    "[EngineUpdate]",
                    &events,
                )?;
            }
            download::flatten_dlls(stage);
            let exe = if cfg!(windows) {
                "audiocpp_cli.exe"
            } else {
                "audiocpp_cli"
            };
            let staged_exe = stage.join(exe);
            if !staged_exe.is_file() {
                let nested = download::find_executable_recursive(stage, exe)
                    .ok_or("Verified archive does not contain the expected engine executable")?;
                std::fs::copy(nested, &staged_exe).map_err(|e| e.to_string())?;
            }
            download::make_executable(&staged_exe).map_err(|e| e.to_string())?;
            preserve_extras(&current, stage)?;
            emit("Checking replacement engine".into());
            let actual = candidate_version(&staged_exe)?;
            if !version_matches(&actual, &expected_tag) {
                return Err(format!(
                    "Replacement version does not match release {expected_tag}"
                ));
            }
            Ok(())
        },
    )
}
pub(crate) fn update_whisper(
    state: Arc<AppState>,
    stop: Arc<AtomicBool>,
    expected_tag: String,
    events: ProgressReporter,
) -> UpdateResult<String> {
    let emit = |message: String| {
        events(UpdateEvent::Progress(message));
    };
    if !cfg!(windows) {
        return Err("whisper.cpp updates are currently supported on Windows only".into());
    }
    let _reservation = staging::reserve(
        &state,
        EngineKind::WhisperCpp,
        &stop,
        &events,
        "Update cancelled",
    )?;
    let bin = download::engine_bin()?;
    let current = bin.join("whisper-cpp");
    for path in [&bin, &current] {
        let meta = std::fs::symlink_metadata(path).map_err(|e| e.to_string())?;
        if !meta.is_dir() || meta.file_type().is_symlink() {
            return Err("Managed engine directory is not a regular directory".into());
        }
    }
    ensure_no_links(&current)?;
    let exe = "whisper-cli.exe";
    let direct = current.join(exe);
    let current_exe = if direct.is_file() {
        direct
    } else {
        download::find_executable_recursive(&current, exe)
            .ok_or("Installed whisper.cpp executable not found")?
    };
    let installed = candidate_version(&current_exe)
        .map_err(|e| format!("Cannot verify installed whisper.cpp version: {e}"))?;
    if !installed.contains("whisper.cpp version:") {
        return Err(
            "Cannot determine installed whisper.cpp version; use a supported managed build".into(),
        );
    }
    if let (Some(installed), Some(available)) = (
        semantic_version(&installed),
        semantic_version(&expected_tag),
    ) {
        if installed > available {
            return Ok(
                "Installed version is newer than the available release; no download needed".into(),
            );
        }
    }
    emit("Checking release assets".into());
    let client = download::create_download_client().map_err(|e| e.to_string())?;
    let release = super::whisper::resolve_release(&client).map_err(|e| e.to_string())?;
    let asset = super::whisper::platform_asset(&release)
        .ok_or("No verified compatible whisper.cpp release is available")?;
    if release["tag_name"].as_str() != Some(expected_tag.as_str()) {
        return Err("The selected release has changed; check versions again".into());
    }
    let (name, url) = download::extract_release_asset_info(asset).map_err(|e| e.to_string())?;
    let digest =
        download::asset_sha256(std::slice::from_ref(asset), &name).map_err(|e| e.to_string())?;
    let package = super::whisper::PackageIdentity::from_asset(asset).map_err(|e| e.to_string())?;
    if whisper_package_is_current(&installed, &expected_tag, &current, &package) {
        return Ok("Already up to date; no download needed".into());
    }
    staging::update_archive(
        &bin,
        &current,
        BackupKind::Whisper,
        &stop,
        &events,
        &expected_tag,
        |stage| {
            staging::download_package(
                &client,
                stage,
                &name,
                &url,
                &digest,
                None,
                "[WhisperUpdate]",
                &events,
            )?;
            let staged = download::find_executable_recursive(stage, exe)
                .ok_or("Verified archive does not contain whisper-cli.exe")?;
            download::make_executable(&staged).map_err(|e| e.to_string())?;
            emit("Checking replacement engine".into());
            let actual = candidate_version(&staged)?;
            if !actual.contains("whisper.cpp version:") || !version_matches(&actual, &expected_tag)
            {
                return Err(format!(
                    "Replacement version does not match release {expected_tag}"
                ));
            }
            super::whisper::record_installation(stage, &package).map_err(|e| e.to_string())?;
            preserve_extras(&current, stage)?;
            Ok(())
        },
    )
}

pub(crate) fn update_crispasr(
    state: Arc<AppState>,
    stop: Arc<AtomicBool>,
    expected_tag: String,
    expected_registry_release: Option<u64>,
    events: ProgressReporter,
) -> UpdateResult<String> {
    let emit = |message: String| {
        events(UpdateEvent::Progress(message));
    };
    if !cfg!(all(windows, target_arch = "x86_64")) {
        return Err("CrispASR updates are currently supported on Windows x86-64 only".into());
    }
    let _reservation = staging::reserve(
        &state,
        EngineKind::Crispasr,
        &stop,
        &events,
        "Update cancelled",
    )?;
    let bin = download::engine_bin()?;
    let current = bin.join("crispasr");
    for path in [&bin, &current] {
        let meta = std::fs::symlink_metadata(path).map_err(|e| e.to_string())?;
        if !meta.is_dir() || meta.file_type().is_symlink() {
            return Err("Managed engine directory is not a regular directory".into());
        }
    }
    ensure_no_links(&current)?;
    let exe = "crispasr.exe";
    let direct = current.join(exe);
    let current_exe = if direct.is_file() {
        direct
    } else {
        download::find_executable_recursive(&current, exe)
            .ok_or("Installed CrispASR executable not found")?
    };
    let installed = candidate_version(&current_exe)
        .map_err(|e| format!("Cannot verify installed CrispASR version: {e}"))?;
    let installed_version = crispasr_version(&installed)
        .ok_or("Cannot determine installed CrispASR version; use a supported managed build")?;
    let asset_name = crispasr_asset_name(&installed).unwrap_or_else(|_| crispasr_hardware_asset());
    emit(format!("Selected hardware build: {asset_name}"));
    emit("Checking release assets".into());
    let client = download::create_download_client().map_err(|e| e.to_string())?;
    let release = super::registry::crispasr_release(&client).map_err(|e| e.to_string())?;
    let order = checked_crispasr_registry_order(
        &release,
        &expected_tag,
        expected_registry_release,
        installed_version,
    )?;
    if order != std::cmp::Ordering::Less {
        return Ok("Installed registry release is current or newer; no download needed".into());
    }
    let asset = release["assets"]
        .as_array()
        .and_then(|items| {
            items
                .iter()
                .find(|asset| asset["name"].as_str() == Some(asset_name))
        })
        .ok_or(
            "The selected release has no verified asset matching the installed CrispASR backend",
        )?;
    let (name, url) = download::extract_release_asset_info(asset).map_err(|e| e.to_string())?;
    let digest =
        download::asset_sha256(std::slice::from_ref(asset), &name).map_err(|e| e.to_string())?;
    let size = asset["size"]
        .as_u64()
        .ok_or("Registry artifact size missing")?;
    staging::update_archive(
        &bin,
        &current,
        BackupKind::Crispasr,
        &stop,
        &events,
        &expected_tag,
        |stage| {
            staging::download_package(
                &client,
                stage,
                &name,
                &url,
                &digest,
                Some(size),
                "[CrispAsrUpdate]",
                &events,
            )?;
            let staged = download::find_executable_recursive(stage, exe)
                .ok_or("Verified archive does not contain crispasr.exe")?;
            download::make_executable(&staged).map_err(|e| e.to_string())?;
            emit("Checking replacement engine".into());
            let actual = candidate_version(&staged)?;
            if !crispasr_version(&actual)
                .is_some_and(|version| version_matches(version, &expected_tag))
                || crispasr_asset_name(&actual)? != asset_name
            {
                return Err(format!(
                    "Replacement version does not match release {expected_tag}"
                ));
            }
            preserve_extras(&current, stage)?;
            Ok(())
        },
    )
}

fn checked_crispasr_registry_order(
    release: &serde_json::Value,
    expected_tag: &str,
    expected_release: Option<u64>,
    installed: &str,
) -> UpdateResult<std::cmp::Ordering> {
    if release["tag_name"].as_str() != Some(expected_tag) {
        return Err("The selected release has changed; check versions again".into());
    }
    let number = release["rune_registry_release"]
        .as_u64()
        .ok_or("Registry release number missing")?;
    if expected_release != Some(number) {
        return Err("The selected registry release changed; check versions again".into());
    }
    let versions: std::collections::BTreeMap<String, u64> =
        serde_json::from_value(release["rune_registry_revisions"].clone())
            .map_err(|_| "Invalid CrispASR registry version order")?;
    if versions.get(expected_tag.trim_start_matches('v')) != Some(&number) {
        return Err("Registry release identity does not match its order".into());
    }
    super::registry::compare_nemo_revision(&versions, installed, expected_tag)
        .ok_or("Installed CrispASR version is not in the registry; update refused".into())
}

fn whisper_package_is_current(
    installed: &str,
    tag: &str,
    directory: &Path,
    package: &super::whisper::PackageIdentity,
) -> bool {
    version_matches(installed, tag)
        && (!package.is_gpu() || super::whisper::installation_matches(directory, package))
}

fn crispasr_version(output: &str) -> Option<&str> {
    output.lines().find_map(|line| {
        let (name, value) = line.trim().split_once(':')?;
        (name.trim().eq_ignore_ascii_case("version") && semantic_version(value.trim()).is_some())
            .then_some(value.trim())
    })
}

fn crispasr_asset_name(version: &str) -> UpdateResult<&'static str> {
    let field = |key: &str| {
        version.lines().find_map(|line| {
            let (name, value) = line.trim().split_once(':')?;
            name.trim()
                .eq_ignore_ascii_case(key)
                .then_some(value.trim())
        })
    };
    let backends = field("ggml backends").ok_or(
        "Cannot identify the installed CrispASR backend; select a compatible build manually",
    )?;
    let backends: Vec<_> = backends.split(',').map(str::trim).collect();
    if backends.contains(&"cuda") {
        return match field("cuda toolkit").and_then(|value| value.split_whitespace().next()) {
            Some(value) if value.starts_with("13.") => Ok("crispasr-windows-x86_64-cuda13.zip"),
            Some(value) if value.starts_with("12.8.") => Ok("crispasr-windows-x86_64-cuda.zip"),
            Some(value) if value.starts_with("12.6.") => Ok("crispasr-windows-x86_64-cuda126.zip"),
            _ => Err("Cannot identify the installed CrispASR CUDA toolkit".into()),
        };
    }
    if backends.contains(&"vulkan") {
        return Ok("crispasr-windows-x86_64-vulkan.zip");
    }
    if backends == ["cpu"] {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            return Ok("crispasr-windows-x86_64-cpu.zip");
        }
        return Ok("crispasr-windows-x86_64-cpu-legacy.zip");
    }
    Err("Cannot identify the installed CrispASR backend; select a compatible build manually".into())
}

fn crispasr_hardware_asset() -> &'static str {
    let cuda = download::detect_host_cuda_version();
    let capability = crate::embedding::system_command("nvidia-smi")
        .ok()
        .and_then(|mut command| {
            command
                .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
                .output()
                .ok()
        })
        .filter(|output| output.status.success())
        .and_then(|output| String::from_utf8(output.stdout).ok())
        .and_then(|text| {
            text.lines()
                .next()?
                .trim()
                .split_once('.')
                .and_then(|(a, b)| Some((a.parse::<u32>().ok()?, b.parse::<u32>().ok()?)))
        });
    crispasr_hardware_asset_for(cuda, capability, cpu_has_avx2())
}

fn cpu_has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

fn crispasr_hardware_asset_for(
    cuda: Option<(u32, u32)>,
    capability: Option<(u32, u32)>,
    avx2: bool,
) -> &'static str {
    if avx2 {
        if let (Some(cuda), Some(cap)) = (cuda, capability) {
            if cuda >= (13, 0) && cap >= (7, 5) {
                return "crispasr-windows-x86_64-cuda13.zip";
            }
            if cuda >= (12, 8) && cap >= (7, 5) {
                return "crispasr-windows-x86_64-cuda.zip";
            }
            if cuda >= (12, 6) && cap >= (6, 0) {
                return "crispasr-windows-x86_64-cuda126.zip";
            }
        }
    }
    if avx2 {
        "crispasr-windows-x86_64-cpu.zip"
    } else {
        "crispasr-windows-x86_64-cpu-legacy.zip"
    }
}

fn audio_update_needed(
    release: &serde_json::Value,
    expected_tag: &str,
    expected_release: Option<u64>,
    installed_version: &str,
) -> UpdateResult<bool> {
    if release["tag_name"].as_str() != Some(expected_tag) {
        return Err("The selected release has changed; check versions again".into());
    }
    let (installed, custom) = super::registry::audio_identity(installed_version)
        .ok_or("Cannot verify installed audio.cpp identity; update refused")?;
    let number = release["rune_registry_release"]
        .as_u64()
        .ok_or("Registry release number missing")?;
    if expected_release != Some(number) {
        return Err("The selected registry release changed; check versions again".into());
    }
    let versions: std::collections::BTreeMap<String, u64> =
        serde_json::from_value(release["rune_registry_revisions"].clone())
            .map_err(|_| "Invalid audio.cpp registry version order")?;
    if versions.get(expected_tag.trim_start_matches('v')) != Some(&number) {
        return Err("Registry release identity does not match its order".into());
    }
    let order = super::registry::compare_nemo_revision(&versions, installed, expected_tag)
        .ok_or("Installed audio.cpp version is not in the registry; update refused")?;
    Ok(order == std::cmp::Ordering::Less || (order == std::cmp::Ordering::Equal && custom))
}

fn semantic_version(text: &str) -> Option<(u64, u64, u64)> {
    text.split_whitespace().find_map(|word| {
        let mut parts = word.trim_start_matches('v').split('.');
        let version = (
            parts.next()?.parse().ok()?,
            parts.next()?.parse().ok()?,
            parts.next()?.parse().ok()?,
        );
        if parts.next().is_some() {
            None
        } else {
            Some(version)
        }
    })
}

pub(crate) fn remove_managed_bundle(bin: &Path, binary: &Path) -> UpdateResult<()> {
    let relative = binary.strip_prefix(bin).map_err(|e| e.to_string())?;
    let mut components = relative.components();
    let Some(std::path::Component::Normal(directory)) = components.next() else {
        return Err("Invalid engine bundle directory".into());
    };
    if components.next().is_none() {
        return Err("Standalone executables are not managed engine bundles".into());
    }
    let bin = std::fs::canonicalize(bin).map_err(|e| e.to_string())?;
    let bundle = bin.join(directory);
    let metadata = std::fs::symlink_metadata(&bundle).map_err(|e| e.to_string())?;
    if !metadata.is_dir() || metadata.file_type().is_symlink() {
        return Err("Invalid managed engine bundle".into());
    }
    let resolved = std::fs::canonicalize(&bundle).map_err(|e| e.to_string())?;
    let binary = std::fs::canonicalize(binary).map_err(|e| e.to_string())?;
    if resolved.parent() != Some(bin.as_path()) || !binary.starts_with(&resolved) {
        return Err("Engine bundle resolves outside managed storage".into());
    }
    ensure_no_links(&resolved)?;
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|e| e.to_string())?
        .as_nanos();
    let staged = bin.join(format!(".engine-removal-{}-{stamp}", std::process::id()));
    crate::model_registry::move_no_replace(&resolved, &staged).map_err(|e| e.to_string())?;
    if let Err(error) = std::fs::remove_dir_all(&staged) {
        tracing::warn!(path = %staged.display(), %error, "Engine removed from inventory; temporary files remain");
        return Err("Engine removed from inventory; temporary files could not be deleted".into());
    }
    Ok(())
}

fn ensure_no_links(directory: &Path) -> UpdateResult<()> {
    for entry in std::fs::read_dir(directory).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        let kind = entry.file_type().map_err(|e| e.to_string())?;
        if kind.is_symlink() {
            if !is_library_alias(&entry.path()) {
                return Err("Engine directory contains a symbolic link; update refused".into());
            }
            continue;
        }
        if kind.is_dir() {
            ensure_no_links(&entry.path())?;
        } else if !kind.is_file() {
            return Err("Engine directory has a special file; update refused".into());
        }
    }
    Ok(())
}

/// `libx.so.1` naming `libx.so.1.2`, or a program naming `bin/program`, as Linux packages have.
/// The target must be below the folder of the link, so it never leaves the engine.
fn is_library_alias(link: &Path) -> bool {
    let Ok(target) = std::fs::read_link(link) else {
        return false;
    };
    is_runtime_file(link)
        && target
            .components()
            .all(|part| matches!(part, std::path::Component::Normal(_)))
        && link.canonicalize().is_ok_and(|file| {
            file.is_file()
                && link
                    .parent()
                    .and_then(|dir| dir.canonicalize().ok())
                    .is_some_and(|dir| file.starts_with(dir))
        })
}

/// A program or shared library, which belongs to one release of an engine.
fn is_runtime_file(path: &Path) -> bool {
    let name = path
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .to_ascii_lowercase();
    let library = name.contains(".so.")
        || [".dll", ".exe", ".so", ".dylib"]
            .iter()
            .any(|suffix| name.ends_with(suffix));
    #[cfg(unix)]
    let library = library || {
        use std::os::unix::fs::PermissionsExt;
        !name.contains('.')
            && std::fs::metadata(path).is_ok_and(|meta| meta.permissions().mode() & 0o111 != 0)
    };
    library
}

fn version_matches(output: &str, tag: &str) -> bool {
    let version = tag.trim_start_matches('v');
    !version.is_empty() && output.split_whitespace().any(|part| part == version)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BackupKind {
    Audio,
    Whisper,
    Crispasr,
}

fn cleanup_backup_for(backup: &Path, current: &Path, kind: BackupKind) -> UpdateResult<bool> {
    for path in [backup, current] {
        let metadata = std::fs::symlink_metadata(path).map_err(|e| e.to_string())?;
        if !metadata.is_dir() || metadata.file_type().is_symlink() {
            return Err("Engine and backup must be regular directories".into());
        }
    }
    let backup = std::fs::canonicalize(backup).map_err(|e| e.to_string())?;
    let current = std::fs::canonicalize(current).map_err(|e| e.to_string())?;
    if backup.parent() != current.parent()
        || !backup
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|n| {
                n.starts_with(match kind {
                    BackupKind::Whisper => ".whisper-backup-",
                    BackupKind::Audio => ".audio-backup-",
                    BackupKind::Crispasr => ".crispasr-backup-",
                })
            })
    {
        return Err("Backup path is outside the managed engine directory".into());
    }
    fn clean(
        directory: &Path,
        current: &Path,
        root: &Path,
        current_root: &Path,
        backup_kind: BackupKind,
    ) -> UpdateResult<()> {
        for entry in std::fs::read_dir(directory).map_err(|e| e.to_string())? {
            let entry = entry.map_err(|e| e.to_string())?;
            let kind = entry.file_type().map_err(|e| e.to_string())?;
            if kind.is_symlink() {
                continue;
            }
            let path = entry.path();
            let checked = std::fs::canonicalize(&path).map_err(|e| e.to_string())?;
            if !checked.starts_with(root) {
                return Err("Backup entry escaped its directory".into());
            }
            let counterpart = current.join(entry.file_name());
            if kind.is_dir() {
                clean(&checked, &counterpart, root, current_root, backup_kind)?;
                if std::fs::read_dir(&checked)
                    .map_err(|e| e.to_string())?
                    .next()
                    .is_none()
                {
                    std::fs::remove_dir(&checked).map_err(|e| e.to_string())?;
                }
            } else if kind.is_file() {
                let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
                let known_executable = if backup_kind == BackupKind::Crispasr {
                    matches!(name.as_str(), "crispasr.exe" | "crispasr-quantize.exe")
                } else if backup_kind == BackupKind::Whisper {
                    matches!(name.as_str(), "whisper-cli.exe" | "whisper-server.exe")
                } else {
                    matches!(
                        name.as_str(),
                        "audiocpp_cli.exe"
                            | "audiocpp_gguf.exe"
                            | "audiocpp_server.exe"
                            | "audiocpp_cli"
                            | "audiocpp_gguf"
                            | "audiocpp_server"
                    )
                };
                let known_dll = (backup_kind != BackupKind::Audio && name == "whisper.dll")
                    || (backup_kind == BackupKind::Crispasr
                        && matches!(
                            name.as_str(),
                            "crispasr.dll" | "openblas.dll" | "vcomp140.dll"
                        ))
                    || matches!(
                        name.as_str(),
                        "ggml.dll"
                            | "ggml-base.dll"
                            | "ggml-cuda.dll"
                            | "ggml-cpu.dll"
                            | "ggml-cpu-alderlake.dll"
                            | "ggml-cpu-cannonlake.dll"
                            | "ggml-cpu-cascadelake.dll"
                            | "ggml-cpu-haswell.dll"
                            | "ggml-cpu-icelake.dll"
                            | "ggml-cpu-sandybridge.dll"
                            | "ggml-cpu-skylakex.dll"
                            | "ggml-cpu-sse42.dll"
                            | "ggml-cpu-x64.dll"
                            | "cublas64_12.dll"
                            | "cublas64_13.dll"
                            | "cublaslt64_12.dll"
                            | "cublaslt64_13.dll"
                            | "cufft64_11.dll"
                            | "cufft64_12.dll"
                            | "cudart64_12.dll"
                            | "cudart64_13.dll"
                            | "msvcp140.dll"
                            | "msvcp140_1.dll"
                            | "msvcp140_2.dll"
                            | "msvcp140_atomic_wait.dll"
                            | "msvcp140_codecvt_ids.dll"
                            | "vcruntime140.dll"
                            | "vcruntime140_1.dll"
                            | "vcruntime140_threads.dll"
                    );
                let duplicate = if !known_executable
                    && !known_dll
                    && std::fs::symlink_metadata(&counterpart)
                        .is_ok_and(|m| m.is_file() && !m.file_type().is_symlink())
                {
                    let target = std::fs::canonicalize(&counterpart).map_err(|e| e.to_string())?;
                    target.starts_with(current_root)
                        && download::file_sha256(&checked).map_err(|e| e.to_string())?
                            == download::file_sha256(&target).map_err(|e| e.to_string())?
                } else {
                    false
                };
                let managed_receipt =
                    backup_kind == BackupKind::Whisper && name == super::whisper::INSTALL_RECEIPT;
                if known_executable || known_dll || duplicate || managed_receipt {
                    std::fs::remove_file(&checked).map_err(|e| e.to_string())?;
                }
            }
        }
        Ok(())
    }
    clean(&backup, &current, &backup, &current, kind)?;
    if std::fs::read_dir(&backup)
        .map_err(|e| e.to_string())?
        .next()
        .is_none()
    {
        std::fs::remove_dir(&backup).map_err(|e| e.to_string())?;
        Ok(true)
    } else {
        Ok(false)
    }
}

fn candidate_version(path: &Path) -> UpdateResult<String> {
    candidate_output(path, "--version")
}

fn candidate_output(path: &Path, argument: &str) -> UpdateResult<String> {
    use std::io::Read;
    use std::process::{Command, Stdio};
    let mut command = Command::new(path);
    command
        .arg(argument)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000);
    }
    let mut child = command.spawn().map_err(|e| e.to_string())?;
    let started = std::time::Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) if status.success() => {
                let mut output = String::new();
                child
                    .stdout
                    .take()
                    .ok_or("Missing version output")?
                    .take(4096)
                    .read_to_string(&mut output)
                    .map_err(|e| e.to_string())?;
                child
                    .stderr
                    .take()
                    .ok_or("Missing version diagnostics")?
                    .take(4096)
                    .read_to_string(&mut output)
                    .map_err(|e| e.to_string())?;
                return Ok(output);
            }
            Ok(Some(_)) => return Err("Replacement engine failed its startup check".into()),
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(error.to_string());
            }
            Ok(None) if started.elapsed() >= Duration::from_secs(5) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err("Replacement engine startup check timed out".into());
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(40)),
        }
    }
}

fn preserve_extras(source: &Path, target: &Path) -> UpdateResult<()> {
    for entry in std::fs::read_dir(source).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        let kind = entry.file_type().map_err(|e| e.to_string())?;
        let destination = target.join(entry.file_name());
        if kind.is_symlink() {
            if is_library_alias(&entry.path()) {
                continue;
            }
            return Err("Engine directory contains a symbolic link; update refused".into());
        }
        if kind.is_dir() {
            if !destination.exists() {
                std::fs::create_dir(&destination).map_err(|e| e.to_string())?;
            }
            if !destination.is_dir() {
                return Err("Engine update has conflicting files".into());
            }
            preserve_extras(&entry.path(), &destination)?;
        } else if kind.is_file() {
            if is_runtime_file(&entry.path()) && !destination.exists() {
                continue;
            }
            if !destination.exists() {
                std::fs::copy(entry.path(), destination).map_err(|e| e.to_string())?;
            } else if !destination.is_file() {
                return Err("Engine update has conflicting files".into());
            }
        } else {
            return Err("Engine directory has a special file; update refused".into());
        }
    }
    Ok(())
}
fn publish(current: &Path, staged: &Path, backup: &Path) -> UpdateResult<()> {
    if backup.exists() {
        return Err("Backup destination already exists".into());
    }
    std::fs::rename(current, backup).map_err(|e| format!("Cannot back up current engine: {e}"))?;
    if let Err(error) = std::fs::rename(staged, current) {
        return match std::fs::rename(backup, current) {
            Ok(()) => Err(format!("Cannot install update; original restored: {error}")),
            Err(restore) => Err(format!(
                "Cannot install update: {error}. Restore original from {}: {restore}",
                backup.display()
            )),
        };
    }
    Ok(())
}
