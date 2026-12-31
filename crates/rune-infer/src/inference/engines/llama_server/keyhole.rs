use super::{Command, Error, LlamaServerEngine, Path, Usage, upstream_usage};
use crate::config::ModelConfig;
use serde_json::Value;
use std::path::PathBuf;

use crate::inference::engines::{download, registry};
use std::fs;
const WARM: &str = "qwen4-35b-warm-wiki-1200.bin";

pub(crate) fn installed_version(path: &Path) -> Option<String> {
    let pin = registry::keyhole_package()?;
    let warm = path.with_file_name(WARM);
    (download::file_sha256(path).ok()? == pin.binary_sha256
        && download::file_sha256(&warm).ok()? == pin.warm_sha256)
        .then(|| pin.version.clone())
}

pub(crate) fn ensure_installed() -> Result<PathBuf, Box<dyn Error>> {
    let dir = download::engine_bin()?.join("keyhole");
    if let Ok(path) = binary() {
        installed_version(&path).ok_or("Keyhole executable or warm-up checksum mismatch")?;
        return Ok(path);
    }
    install_package(&dir)
}

pub(crate) fn install_package(dir: &Path) -> Result<PathBuf, Box<dyn Error>> {
    let pin = registry::keyhole_package().ok_or("Keyhole requires Linux or Windows x64")?;
    let file = &pin.package;
    let name = file
        .url
        .rsplit('/')
        .next()
        .ok_or("Missing Keyhole archive name")?;
    fs::create_dir_all(dir)?;
    let scratch = dir.join(".keyhole-unpack");
    fs::create_dir(&scratch)?;
    let result = (|| -> Result<PathBuf, Box<dyn Error>> {
        download::download_and_extract_sized(
            &download::create_download_client()?,
            &file.url,
            &scratch,
            name,
            "[Keyhole]",
            &file.sha256,
            Some(file.size_bytes),
        )?;
        let exe = format!("keyhole-engine{}", std::env::consts::EXE_SUFFIX);
        let src =
            download::find_executable_recursive(&scratch, &exe).ok_or("Missing Keyhole binary")?;
        let warm = download::find_executable_recursive(&scratch, WARM)
            .ok_or("Missing Keyhole warm-up file")?;
        if download::file_sha256(&src)? != pin.binary_sha256
            || download::file_sha256(&warm)? != pin.warm_sha256
        {
            return Err("Keyhole file checksum mismatch".into());
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&src, fs::Permissions::from_mode(0o755))?;
        }
        let dst = dir.join(exe);
        if dst.try_exists()? || dir.join(WARM).try_exists()? {
            return Err("Existing Keyhole files preserved".into());
        }
        fs::rename(warm, dir.join(WARM))?;
        fs::rename(src, &dst)?;
        Ok(dst)
    })();
    fs::remove_dir_all(scratch)?;
    result
}
pub(crate) fn binary() -> Result<PathBuf, Box<dyn Error>> {
    let root = crate::inference::engines::download::engine_bin()?.join("keyhole");
    let exe = root.join(format!("keyhole-engine{}", std::env::consts::EXE_SUFFIX));
    if !exe.is_file() {
        return Err(format!("Install native Keyhole at {}", exe.display()).into());
    }
    Ok(exe)
}

impl LlamaServerEngine {
    pub(crate) fn keyhole(model: &ModelConfig) -> Result<Self, Box<dyn Error>> {
        let bin = binary()?;
        let warm = bin.with_file_name(WARM);
        let weights = Path::new(&model.model_path);
        let first = weights
            .file_name()
            .and_then(|n| n.to_str())
            .and_then(|n| n.strip_suffix("-00001-of-00002.gguf"))
            .ok_or("Keyhole requires Qwen4's first GGUF shard")?;
        let ple = weights.with_file_name(format!("{first}-00002-of-00002.gguf"));
        for file in [&warm, &ple] {
            if !file.is_file() {
                return Err(format!("Missing Keyhole component {}", file.display()).into());
            }
        }
        let context = model
            .configured_context_length()
            .filter(|n| *n > 0)
            .ok_or("Set Keyhole local.context_length")?;
        let port = Self::find_free_port()?;
        let mut cmd = Command::new(&bin);
        crate::inference::process::no_window(&mut cmd);
        crate::embedding::configure_child(&mut cmd, &bin);
        cmd.arg("serve")
            .arg(weights)
            .arg(warm)
            .arg("--ple")
            .arg(ple)
            .arg("--port")
            .arg(port.to_string())
            .arg("--ctx")
            .arg(context.to_string());
        if let Some(path) = &model.mmproj_path {
            cmd.arg("--vision").arg(path);
        }
        if let Some(args) = model.runtime.as_ref().and_then(|r| r.extra_args.as_deref()) {
            let mut args = args.split_whitespace();
            while let Some(flag) = args.next() {
                if !matches!(flag, "--vram-gb" | "--ram-gb") {
                    return Err(format!("Unsupported Keyhole setting {flag}").into());
                }
                let gb = args
                    .next()
                    .ok_or("Missing Keyhole memory budget")?
                    .parse::<u32>()?;
                cmd.arg(flag).arg(gb.to_string());
            }
        }
        Self::start_chat_server(cmd, &bin, model.id.clone(), context, Some("keyhole"), port)
    }

    // A stopped reasoning-only response is unusable. Spend only the unused
    // completion budget on one direct answer. Never repeat a tool invocation.
    pub(super) fn retry_keyhole(
        &self,
        endpoint: &str,
        body: &Value,
        usage: &mut Usage,
    ) -> Result<String, Box<dyn Error>> {
        let mut retry = body.clone();
        direct_answer(&mut retry, usage.completion_tokens)?;
        let response: Value = self
            .client
            .post(endpoint)
            .json(&retry)
            .send()?
            .error_for_status()?
            .json()?;
        let answer = response["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("")
            .trim();
        if answer.is_empty() {
            return Err("Keyhole returned no final answer after retry".into());
        }
        if let Some(next) = upstream_usage(&response) {
            usage.prompt_tokens = usage.prompt_tokens.saturating_add(next.prompt_tokens);
            usage.completion_tokens = usage
                .completion_tokens
                .saturating_add(next.completion_tokens);
            usage.total_tokens = usage.total_tokens.saturating_add(next.total_tokens);
        }
        if response["choices"][0]["finish_reason"] == "length" {
            return Err("Keyhole retry reached the output limit".into());
        }
        Ok(answer.to_owned())
    }
}

fn direct_answer(body: &mut Value, used: u32) -> Result<(), Box<dyn Error>> {
    let remaining = body["max_tokens"]
        .as_u64()
        .unwrap_or_default()
        .saturating_sub(used.into());
    if used == 0 || remaining == 0 || body["reasoning_effort"] == "none" {
        return Err("Keyhole stopped without a final answer or a verified remaining budget".into());
    }
    body["stream"] = false.into();
    body["reasoning_effort"] = "none".into();
    body["max_tokens"] = remaining.into();
    if let Some(map) = body.as_object_mut() {
        map.remove("stream_options");
        map.remove("chat_template_kwargs");
    }
    Ok(())
}

#[test]
fn direct_retry_is_bounded() {
    let mut body = serde_json::json!({"reasoning_effort":"low","stream":true,"stream_options":{},"max_tokens":4096});
    assert!(direct_answer(&mut body, 4096).is_err());
    direct_answer(&mut body, 1110).unwrap();
    assert_eq!(
        body,
        serde_json::json!({"reasoning_effort":"none","stream":false,"max_tokens":2986})
    );
    assert!(direct_answer(&mut body, 1).is_err());
}
