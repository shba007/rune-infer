use super::RuntimeFlavor;
use crate::inference::engines::download;
use std::error::Error;
use std::path::PathBuf;

pub(crate) const UNSLOTH_NAME: &str = "llama-server-unsloth";
pub(crate) const UNSLOTH_DIRECTORY: &str = "llama-unsloth";
pub(crate) const UPSTREAM_DIRECTORY: &str = "llama-upstream";

const STANDARD_DIRECTORY: &str = "llama-standard";

pub(crate) fn standard_directory(bin: &std::path::Path) -> &'static str {
    if bin.join(STANDARD_DIRECTORY).is_dir() || is_legacy_unsloth(&bin.join(UPSTREAM_DIRECTORY)) {
        STANDARD_DIRECTORY
    } else {
        UPSTREAM_DIRECTORY
    }
}

pub(crate) fn is_legacy_unsloth(directory: &std::path::Path) -> bool {
    std::fs::read(directory.join(".rune-engine.json"))
        .ok()
        .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
        .is_some_and(|receipt| {
            receipt["engine"].as_str() == Some(UNSLOTH_NAME)
                || receipt["version"].as_str().is_some_and(is_unsloth_tag)
        })
}

fn is_unsloth_tag(tag: &str) -> bool {
    tag.strip_prefix('b')
        .and_then(|version| version.split_once("-mix-"))
        .is_some_and(|(build, _)| !build.is_empty() && build.bytes().all(|b| b.is_ascii_digit()))
}

pub(super) fn unsloth_binary(path: &std::path::Path) -> bool {
    path.ancestors().any(|directory| {
        directory.file_name().is_some_and(|name| {
            name == UNSLOTH_DIRECTORY
                || (name == UPSTREAM_DIRECTORY && is_legacy_unsloth(directory))
        })
    })
}

pub fn ensure_binary_installed(flavor: RuntimeFlavor) -> Result<PathBuf, Box<dyn Error>> {
    resolve_binary(flavor, true)
}

pub(super) fn resolve_binary(
    flavor: RuntimeFlavor,
    install: bool,
) -> Result<PathBuf, Box<dyn Error>> {
    let exe_name = if cfg!(windows) {
        "llama-server.exe"
    } else {
        "llama-server"
    };

    if flavor == RuntimeFlavor::Vulkan {
        let path = download::engine_bin()?.join("llama-vulkan").join(exe_name);
        if path.is_file() {
            return Ok(path);
        }
        return Err(format!(
            "The model requires llama-server Vulkan at '{}'",
            path.display()
        )
        .into());
    }

    let bin = download::engine_bin()?;
    if flavor == RuntimeFlavor::Decision {
        if let Ok(custom) = std::env::var("LLAMA_DECISION_PATH") {
            let p = PathBuf::from(custom);
            if crate::embedding::root().is_some() && !p.is_absolute() {
                return Err("LLAMA_DECISION_PATH must be absolute when Infer is embedded".into());
            }
            if p.exists() {
                return Ok(p);
            }
        }
        if let Some(path) = managed_binary(&bin.join("llama-decision"), exe_name) {
            return Ok(path);
        }
    }
    let custom_var = if flavor == RuntimeFlavor::Prism {
        "LLAMA_PRISM_PATH"
    } else {
        "LLAMA_SERVER_PATH"
    };
    if let Ok(custom) = std::env::var(custom_var) {
        let p = PathBuf::from(custom);
        if crate::embedding::root().is_some() && !p.is_absolute() {
            return Err(format!("{custom_var} must be absolute when Infer is embedded").into());
        }
        if p.exists() {
            return Ok(p);
        }
    }

    let root_bin = bin.join(exe_name);
    if flavor != RuntimeFlavor::Prism && root_bin.is_file() {
        return Ok(root_bin);
    }

    let base_dir = if flavor == RuntimeFlavor::Prism {
        bin.join("llama-prism")
    } else {
        if let Some(path) = managed_binary(&bin.join(UNSLOTH_DIRECTORY), exe_name) {
            return Ok(path);
        }
        let upstream = bin.join(UPSTREAM_DIRECTORY);
        if is_legacy_unsloth(&upstream)
            && let Some(path) = managed_binary(&upstream, exe_name)
        {
            return Ok(path);
        }
        bin.join(standard_directory(&bin))
    };
    let exe_path = base_dir.join(exe_name);
    if let Some(nested) = managed_binary(&base_dir, exe_name) {
        if nested == exe_path || !cfg!(windows) || crate::embedding::root().is_some() {
            return Ok(nested);
        }
        let _ = std::fs::copy(&nested, &exe_path);
        return Ok(exe_path);
    }

    if flavor != RuntimeFlavor::Prism
        && crate::embedding::root().is_none()
        && let Ok(path_var) = std::env::var("PATH")
    {
        for dir in std::env::split_paths(&path_var) {
            let candidate = dir.join(exe_name);
            if candidate.exists() {
                return Ok(candidate);
            }
        }
    }

    if !install {
        let name = if flavor == RuntimeFlavor::Prism {
            "llama-server-prism"
        } else {
            "llama-server"
        };
        return Err(download::engine_unavailable(name).into());
    }

    tracing::info!(
        "[LlamaServerEngine] Runtime '{:?}' resolving dependencies from official releases...",
        flavor
    );
    let client = download::create_download_client()?;
    if flavor == RuntimeFlavor::Upstream
        && let Some(release) = super::super::registry::unsloth_release(&client)?
    {
        return install_release(&client, &release, bin.join(UNSLOTH_DIRECTORY));
    }
    let release = if flavor == RuntimeFlavor::Prism {
        super::super::registry::prism_release(&client)?
    } else {
        super::super::registry::llama_release(&client)?
    };
    install_release(&client, &release, base_dir)
}

pub(crate) fn managed_binary(directory: &std::path::Path, executable: &str) -> Option<PathBuf> {
    let direct = directory.join(executable);
    if direct.is_file() {
        Some(direct)
    } else {
        download::find_executable_recursive(directory, executable)
    }
}

pub(crate) fn install_release(
    client: &reqwest::blocking::Client,
    release_data: &serde_json::Value,
    base_dir: PathBuf,
) -> Result<PathBuf, Box<dyn Error>> {
    std::fs::create_dir_all(&base_dir)?;
    let exe_name = if cfg!(windows) {
        "llama-server.exe"
    } else {
        "llama-server"
    };
    let exe_path = base_dir.join(exe_name);
    let target_release = download::preferred_release(release_data)?;

    let assets = target_release["assets"]
        .as_array()
        .ok_or("Invalid release data: missing assets")?;

    let host_cuda = download::detect_host_cuda_version();
    let mut download_urls = Vec::new();

    if let Some(name) = target_release["rune_preselected_asset"].as_str() {
        let asset = assets
            .iter()
            .find(|asset| asset["name"].as_str() == Some(name))
            .ok_or("Selected llama-server archive is missing")?;
        download_urls.push(download::extract_release_asset_info(asset)?);
    } else if cfg!(target_os = "windows") {
        let mut selected_cuda_asset = None;
        let mut selected_cudart_asset = None;

        if let Some(host) = host_cuda {
            for asset in assets {
                let name = asset["name"].as_str().unwrap_or("");
                if !download::matches_arch(name) {
                    continue;
                }
                let is_cuda_bin = !name.starts_with("cudart")
                    && (name.contains("bin-win-cuda")
                        || name.contains("bin-cuda")
                        || name.contains("bin-win-cu"));
                if is_cuda_bin {
                    if let Some(parsed_ver) = download::extract_cuda_version(name) {
                        if parsed_ver.0 == host.0 {
                            if let Some(url) = asset["browser_download_url"].as_str() {
                                selected_cuda_asset = Some((name, url));
                                if let Some(cda) = assets.iter().find(|a| {
                                    let cn = a["name"].as_str().unwrap_or("");
                                    cn.contains("cudart")
                                        && download::extract_cuda_version(cn) == Some(parsed_ver)
                                }) {
                                    if let (Some(cn), Some(cu)) =
                                        (cda["name"].as_str(), cda["browser_download_url"].as_str())
                                    {
                                        selected_cudart_asset = Some((cn, cu));
                                    }
                                }
                                if parsed_ver == host {
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }

        if let Some((name, url)) = selected_cuda_asset {
            download_urls.push((name.to_string(), url.to_string()));
            if let Some((c_name, c_url)) = selected_cudart_asset {
                download_urls.push((c_name.to_string(), c_url.to_string()));
            }
        } else {
            let fallback_asset = assets.iter().find(|a| {
                let n = a["name"].as_str().unwrap_or("");
                download::matches_arch(n)
                    && (n.contains("bin-win-vulkan")
                        || n.contains("bin-win-cpu")
                        || n.contains("bin-win-x64"))
            });
            if let Some(fallback) = fallback_asset {
                if let Ok(info) = download::extract_release_asset_info(fallback) {
                    download_urls.push(info);
                }
            }
        }
    } else if cfg!(target_os = "macos") {
        let arch = if cfg!(target_arch = "aarch64") {
            "arm64"
        } else {
            "x64"
        };
        if let Some(asset) = assets.iter().find(|a| {
            a["name"]
                .as_str()
                .unwrap_or("")
                .contains(&format!("bin-macos-{arch}"))
        }) {
            if let Ok(info) = download::extract_release_asset_info(asset) {
                download_urls.push(info);
            }
        }
    } else {
        let linux_assets = || {
            assets.iter().filter_map(|asset| {
                let name = asset["name"].as_str()?;
                (download::matches_arch(name)
                    && (name.contains("bin-linux") || name.contains("bin-ubuntu")))
                .then_some((asset, name))
            })
        };
        let cuda = host_cuda.and_then(|host| {
            linux_assets()
                .filter_map(|(asset, name)| {
                    let version = download::extract_cuda_version(name)?;
                    (version <= host).then_some((version, asset))
                })
                .max_by_key(|(version, _)| *version)
                .map(|(_, asset)| asset)
        });
        let cpu = || {
            linux_assets()
                .find(|(_, name)| !name.contains("cuda") && !name.contains("vulkan"))
                .map(|(asset, _)| asset)
        };
        if let Some(asset) = cuda.or_else(cpu) {
            download_urls.push(download::extract_release_asset_info(asset)?);
        }
    }

    if download_urls.is_empty() {
        return Err("No compatible llama-server release asset found for this platform. Please set LLAMA_SERVER_PATH in .env".into());
    }

    for (name, _) in &download_urls {
        download::asset_sha256(assets, name)?;
    }

    let receipt_files: Vec<_> = download_urls
        .iter()
        .filter_map(|(name, _)| {
            assets
                .iter()
                .find(|asset| asset["name"].as_str() == Some(name))
                .map(|asset| {
                    serde_json::json!({
                        "name": name, "sha256": asset["digest"], "size_bytes": asset["size"]
                    })
                })
        })
        .collect();
    for (name, url) in download_urls {
        let size = if release_data["rune_registry"].as_bool() == Some(true) {
            Some(
                assets
                    .iter()
                    .find(|a| a["name"].as_str() == Some(&name))
                    .and_then(|a| a["size"].as_u64())
                    .ok_or("Registry artifact size missing")?,
            )
        } else {
            None
        };
        download::download_and_extract_sized(
            client,
            &url,
            &base_dir,
            &name,
            "[LlamaServerEngine]",
            &download::asset_sha256(assets, &name)?,
            size,
        )?;
    }

    download::flatten_dlls(&base_dir);

    let installed = managed_binary(&base_dir, exe_name).ok_or_else(|| {
        format!(
            "Could not locate '{}' in '{}' after extraction",
            exe_name,
            base_dir.display()
        )
    })?;
    let exe_path = if cfg!(windows) && installed != exe_path {
        std::fs::copy(installed, &exe_path)?;
        exe_path
    } else {
        installed
    };
    download::make_executable(&exe_path)?;

    if release_data["rune_registry"].as_bool() == Some(true) {
        use std::io::Write;
        let receipt_path = base_dir.join(".rune-engine.json");
        let mut receipt = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(receipt_path)?;
        let engine = match target_release["tag_name"].as_str() {
            Some(tag) if tag.starts_with("prism-") => "llama-server-prism",
            Some(tag) if is_unsloth_tag(tag) => UNSLOTH_NAME,
            _ => "llama-server",
        };
        let receipt_data = serde_json::json!({
            "schema_version": 1,
            "engine": engine,
            "version": target_release["tag_name"],
            "release_number": target_release["rune_registry_release"],
            "files": receipt_files,
        });
        receipt.write_all(&serde_json::to_vec_pretty(&receipt_data)?)?;
    }

    Ok(exe_path)
}
