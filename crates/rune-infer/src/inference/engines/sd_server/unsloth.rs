use super::super::download;
use super::super::registry::{cuda_compute_capabilities, preferred_sd};
use crate::config::ModelConfig;
use anyhow::{Context, Result, ensure};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

pub(crate) const NAME: &str = "sd-server-unsloth";
const EXECUTABLE: &str = "sd-server.exe";

pub(crate) fn supported_host() -> bool {
    static SUPPORTED: OnceLock<bool> = OnceLock::new();
    *SUPPORTED.get_or_init(|| {
        let Some(pin) = preferred_sd() else {
            return false;
        };
        if download::detect_host_cuda_version().is_none_or(|driver| driver < pin.cuda_toolkit) {
            return false;
        }
        let capabilities = cuda_compute_capabilities();
        !capabilities.is_empty()
            && capabilities
                .iter()
                .all(|cap| pin.compute_capabilities.contains(cap))
    })
}

pub(super) fn installed_binary() -> Result<PathBuf> {
    ensure!(
        supported_host(),
        "Unsloth sd-server requires a supported NVIDIA GPU and CUDA driver"
    );
    let directory = download::engine_bin()
        .map_err(anyhow::Error::msg)?
        .join(NAME);
    let binary = download::find_executable_recursive(&directory, EXECUTABLE)
        .with_context(|| download::engine_unavailable(NAME))?;
    ensure!(
        installed_binary_valid(&binary),
        "Unsloth sd-server does not report a valid Unsloth release"
    );
    ensure!(
        cuda_ready(&binary),
        "Unsloth sd-server could not initialize its CUDA backend"
    );
    Ok(binary)
}

pub(super) fn preferred_binary(model: &ModelConfig) -> Option<Result<PathBuf>> {
    let pin = preferred_sd()?;
    if std::env::var_os("SD_SERVER_PATH").is_some() || !pin.preferred_models.contains(&model.id) {
        return None;
    }
    Some(installed_binary())
}

pub(crate) fn installed_binary_valid(binary: &Path) -> bool {
    crate::engine_inventory::probe_engine_version(binary)
        .is_some_and(|version| version_is_unsloth(&version))
        || verified_binary(binary)
}

fn version_is_unsloth(version: &str) -> bool {
    reported_tag(version).is_some()
}

pub(crate) fn verified_binary(binary: &Path) -> bool {
    let Some(pin) = preferred_sd() else {
        return false;
    };
    crate::engine_inventory::probe_engine_version(binary).is_some_and(|version| {
        version.trim()
            == format!(
                "stable-diffusion.cpp version {}, commit {}",
                pin.tag, pin.commit
            )
    })
}

pub(crate) fn reported_tag(output: &str) -> Option<&str> {
    let (tag, commit) = output
        .trim()
        .strip_prefix("stable-diffusion.cpp version ")?
        .split_once(", commit ")?;
    let (_, revision) = tag.rsplit_once("-u")?;
    (super::valid_commit(revision) && super::valid_commit(commit) && commit.starts_with(revision))
        .then_some(tag)
}

pub(crate) fn installed_build_date(binary: &Path, reported_tag: &str) -> Option<String> {
    let info = std::fs::read_to_string(binary.parent()?.join("UNSLOTH_BUILD.txt")).ok()?;
    let field = |label: &str| {
        info.lines()
            .find_map(|line| line.strip_prefix(label).map(str::trim))
    };
    if field("tag:")? != reported_tag {
        return None;
    }
    field("built_at:").map(str::to_owned)
}

/// The build date in the folder of a program that reports only its commit.
pub(crate) fn commit_build_date(binary: &Path, commit: &str) -> Option<String> {
    let info = std::fs::read_to_string(binary.parent()?.join("UNSLOTH_BUILD.txt")).ok()?;
    let field = |label: &str| {
        info.lines()
            .find_map(|line| line.strip_prefix(label).map(str::trim))
    };
    (field("source_commit:")? == commit).then(|| field("built_at:").map(str::to_owned))?
}

pub(crate) fn cuda_ready(binary: &Path) -> bool {
    crate::engine_inventory::probe_engine_command(binary, &["--list-devices"]).is_some_and(
        |(stdout, stderr)| {
            stdout.lines().chain(stderr.lines()).any(|line| {
                line.split_once('\t').is_some_and(|(name, _)| {
                    name.trim()
                        .strip_prefix("CUDA")
                        .is_some_and(|index| index.parse::<u32>().is_ok())
                })
            })
        },
    )
}

pub(crate) fn install(destination: &Path) -> Result<PathBuf> {
    let pin = preferred_sd().context("Unsloth sd-server requires Windows x64")?;
    ensure!(
        supported_host(),
        "Unsloth sd-server requires a supported NVIDIA GPU and CUDA {}.{} driver",
        pin.cuda_toolkit.0,
        pin.cuda_toolkit.1
    );
    let archive = pin
        .package
        .url
        .rsplit('/')
        .next()
        .context("Missing archive filename")?;
    std::fs::create_dir_all(destination)?;
    let client = download::create_download_client().map_err(|error| anyhow::anyhow!("{error}"))?;
    download::download_and_extract_sized(
        &client,
        &pin.package.url,
        destination,
        archive,
        "[SdServerUnsloth]",
        &pin.package.sha256,
        Some(pin.package.size_bytes),
    )
    .map_err(|error| anyhow::anyhow!("{error}"))?;
    download::find_executable_recursive(destination, EXECUTABLE)
        .context("Unsloth archive does not contain sd-server.exe")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn installed_build_date_requires_the_reported_fork_tag() {
        let root = std::env::temp_dir().join(format!(
            "rune-sd-version-{}",
            crate::setup::generate_api_key()
        ));
        std::fs::create_dir_all(&root).unwrap();
        let tag = "master-982-0518b34-ue027360";
        let binary = root.join(EXECUTABLE);
        let report = format!("stable-diffusion.cpp version {tag}, commit e0273601680bb786a");
        std::fs::write(
            root.join("UNSLOTH_BUILD.txt"),
            format!("tag: {tag}\nbuilt_at: 2026-12-03T05:00:34Z\n"),
        )
        .unwrap();
        assert_eq!(reported_tag(&report), Some(tag));
        assert_eq!(
            installed_build_date(&binary, tag).as_deref(),
            Some("2026-12-03T05:00:34Z")
        );
        assert!(installed_build_date(&binary, "master-982-0518b34-u1234567").is_none());
        assert!(reported_tag(&report.replace(", commit e027360", ", commit 0123456")).is_none());
        assert!(version_is_unsloth(&report));
        assert!(!version_is_unsloth(
            "stable-diffusion.cpp version master-1247-bb5af6a, commit bb5af6a123"
        ));
        std::fs::remove_dir_all(root).unwrap();
    }
}
