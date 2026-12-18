use super::download;
use std::{error::Error, path::PathBuf};

#[derive(serde::Deserialize)]
pub(crate) struct Package {
    pub library: String,
    pub sha256: String,
    url: String,
    bytes: u64,
    archive_sha256: Option<String>,
    member: Option<String>,
}

fn read_package(document: &str, engine: &str, arch: &str) -> Result<Package, String> {
    let key = format!("engines.v2.json: extensions.linux_cpu.{engine}.{arch}");
    let registry: serde_json::Value =
        serde_json::from_str(document).map_err(|e| format!("{key}: invalid registry JSON: {e}"))?;
    let entry = registry
        .get("extensions")
        .and_then(|v| v.get("linux_cpu"))
        .and_then(|v| v.get(engine))
        .and_then(|v| v.get(arch))
        .ok_or_else(|| format!("{key}: missing Linux runtime package"))?;
    let pin: Package = serde_json::from_value(entry.clone())
        .map_err(|e| format!("{key}: invalid package: {e}"))?;
    let valid_hash = |s: &str| {
        s.len() == 64
            && s.bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    };
    if !valid_hash(&pin.sha256)
        || pin
            .archive_sha256
            .as_deref()
            .is_some_and(|h| !valid_hash(h))
    {
        return Err(format!("{key}: expected lowercase SHA-256 checksums"));
    }
    if pin.member.is_some() != pin.archive_sha256.is_some() {
        return Err(format!(
            "{key}: archive_sha256 and member must be supplied together"
        ));
    }
    if std::path::Path::new(&pin.library).file_name() != Some(pin.library.as_ref()) {
        return Err(format!("{key}: library must be a single filename"));
    }
    if pin.bytes == 0
        || !reqwest::Url::parse(&pin.url)
            .is_ok_and(|url| url.scheme() == "https" && !url.path().ends_with('/'))
    {
        return Err(format!(
            "{key}: expected positive bytes and an HTTPS download URL"
        ));
    }
    Ok(pin)
}

pub(crate) fn package(engine: &str) -> Result<&'static Package, String> {
    use std::sync::OnceLock;
    static LITERT: OnceLock<Result<Package, String>> = OnceLock::new();
    static ONNX: OnceLock<Result<Package, String>> = OnceLock::new();
    let cache = match engine {
        "litert" => &LITERT,
        "onnx" => &ONNX,
        _ => return Err(format!("Unknown Linux CPU runtime: {engine}")),
    };
    cache
        .get_or_init(|| {
            read_package(
                crate::registry_document::ENGINES,
                engine,
                std::env::consts::ARCH,
            )
        })
        .as_ref()
        .map_err(Clone::clone)
}

pub(crate) const SUPPORTED: bool = cfg!(all(
    target_os = "linux",
    target_env = "gnu",
    any(target_arch = "x86_64", target_arch = "aarch64")
));

pub(crate) fn install(
    engine: &str,
    directory: &str,
    override_name: &str,
) -> Result<PathBuf, Box<dyn Error>> {
    let pin = package(engine)?;
    let root = download::engine_bin()?.join(directory);
    let custom = std::env::var_os(override_name);
    let path = custom
        .as_ref()
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join(&pin.library));
    let verify = |file: &std::path::Path| -> Result<(), Box<dyn Error>> {
        if !std::fs::symlink_metadata(file)?.is_file() || download::file_sha256(file)? != pin.sha256
        {
            return Err(format!("Unverified {engine} Linux library at {}", file.display()).into());
        }
        Ok(())
    };
    if custom.is_some() || path.try_exists()? {
        verify(&path)?;
        return Ok(path.canonicalize()?);
    }
    crate::model_registry::regular_dir(&root).map_err(|e| e.to_string())?;
    let client = download::create_download_client()?;
    let stage = root.join(format!(
        ".stage-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    std::fs::create_dir(&stage)?;
    let result = (|| -> Result<PathBuf, Box<dyn Error>> {
        let payload = stage.join("download");
        download::download_verified_sized(
            &client,
            &pin.url,
            &payload,
            engine,
            pin.archive_sha256.as_ref().unwrap_or(&pin.sha256),
            pin.bytes,
        )?;
        let source = if let Some(member) = &pin.member {
            // Extract only the pinned regular file. Never follow aliases from the archive.
            let library = stage.join(&pin.library);
            let status = std::process::Command::new("tar")
                .arg("-xOzf")
                .arg(&payload)
                .arg("--")
                .arg(member)
                .stdout(std::fs::File::create_new(&library)?)
                .status()?;
            if !status.success() {
                return Err("Could not extract Linux runtime library".into());
            }
            library
        } else {
            payload
        };
        verify(&source)?;
        download::check_cancelled()?;
        std::fs::hard_link(&source, &path)?;
        Ok(path.canonicalize()?)
    })();
    let _ = std::fs::remove_dir_all(stage);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundled_linux_runtimes_cover_supported_hosts() {
        for engine in ["litert", "onnx"] {
            for arch in ["x86_64", "aarch64"] {
                read_package(crate::registry_document::ENGINES, engine, arch).unwrap();
            }
        }
    }

    #[test]
    fn invalid_download_metadata_fails_before_install() {
        let doc: serde_json::Value =
            serde_json::from_str(crate::registry_document::ENGINES).unwrap();
        for (field, invalid) in [
            ("url", serde_json::json!("http://example.org/file")),
            ("bytes", serde_json::json!(0)),
            ("sha256", serde_json::json!("invalid")),
            ("archive_sha256", serde_json::Value::Null),
            ("member", serde_json::Value::Null),
        ] {
            let mut entry = doc["extensions"]["linux_cpu"]["onnx"]["x86_64"].clone();
            entry[field] = invalid;
            let broken = serde_json::json!({"extensions":{"linux_cpu":{"onnx":{"x86_64":entry}}}});
            assert!(
                read_package(&broken.to_string(), "onnx", "x86_64").is_err(),
                "{field}"
            );
        }
    }

    #[test]
    fn bad_package_is_isolated_and_identifies_the_failed_lookup() {
        let mut doc: serde_json::Value =
            serde_json::from_str(crate::registry_document::ENGINES).unwrap();
        doc["extensions"]["linux_cpu"]["onnx"]["x86_64"]["library"] = "../bad.so".into();
        let broken = doc.to_string();
        assert!(read_package(&broken, "litert", "x86_64").is_ok());
        for input in [
            "{",
            "{}",
            &broken,
            r#"{"extensions":{"linux_cpu":{"onnx":{"x86_64":{}}}}}"#,
        ] {
            assert!(
                read_package(input, "onnx", "x86_64")
                    .is_err_and(|e| e.contains("linux_cpu.onnx.x86_64"))
            );
        }
        assert!(package("unknown").is_err());
    }
}
