use super::{download, engine_model_path};
pub(crate) mod edit;
pub(crate) mod unsloth;
pub(crate) mod upscale;
pub(crate) mod video;
use crate::config::ModelConfig;
use crate::inference::process::{
    ProcessGuard, SafeBlockingClient, http_probe_success, spawn_resident,
};
use crate::inference::traits::InferenceEngine;
use crate::inference::types::{InferenceOutput, InferenceTaskRequest, InferenceTaskResponse};
use crate::types::{ImageData, ImageGenerationResponse, Usage};
use std::error::Error;
use std::io::BufRead;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

fn native_sampling_args(steps: u32, cfg_scale: f32, method: Option<&str>) -> serde_json::Value {
    let mut sampling = serde_json::json!({
        "sample_steps": steps,
        "guidance": {"txt_cfg": cfg_scale},
    });
    if let Some(method) = method.filter(|value| !value.trim().is_empty()) {
        sampling["sample_method"] = serde_json::json!(method.trim());
    }
    sampling
}

fn attach_lora_directory(cmd: &mut Command, model: &ModelConfig) -> Result<(), Box<dyn Error>> {
    let Some(first) = model.lora.first() else {
        return Ok(());
    };
    let directory = Path::new(&first.path)
        .parent()
        .ok_or("LoRA directory is missing")?;
    for adapter in &model.lora {
        let path = Path::new(&adapter.path);
        if !path.is_absolute()
            || path.parent() != Some(directory)
            || !path.is_file()
            || !adapter.scale.is_finite()
            || adapter.scale <= 0.0
        {
            return Err(
                "Image LoRAs require existing absolute paths in one directory and positive scales"
                    .into(),
            );
        }
    }
    cmd.arg("--lora-model-dir")
        .arg(directory)
        .arg("--lora-apply-mode")
        .arg("at_runtime");
    Ok(())
}

fn image_generation_prompt(
    prompt: &str,
    mut extras: serde_json::Map<String, serde_json::Value>,
    adapters: &[crate::config::LoraConfig],
) -> Result<String, Box<dyn Error>> {
    if prompt.contains("<sd_cpp_extra_args>") {
        if !adapters.is_empty() {
            return Err(
                "Inline sd-server arguments are unsupported for a configured image LoRA".into(),
            );
        }
        return Ok(prompt.to_owned());
    }
    if !adapters.is_empty() {
        let loras = adapters
            .iter()
            .map(|adapter| serde_json::json!({"path": adapter.path, "multiplier": adapter.scale}))
            .collect();
        extras.insert("lora".into(), serde_json::Value::Array(loras));
    }
    Ok(format!(
        "{}<sd_cpp_extra_args>{}</sd_cpp_extra_args>",
        prompt.trim(),
        serde_json::Value::Object(extras)
    ))
}

pub(crate) fn companion_path_available(path: &Path) -> bool {
    path.is_file()
        || (path.is_dir()
            && [
                "model.safetensors.index.json",
                "model_index.json",
                "unet/diffusion_pytorch_model.safetensors",
            ]
            .iter()
            .any(|marker| path.join(marker).is_file()))
}

fn attach_tokenizer(cmd: &mut Command, tokenizer: Option<&str>) -> Result<(), Box<dyn Error>> {
    if let Some(tokenizer) = tokenizer {
        if !Path::new(tokenizer).is_file() {
            return Err(format!("SD-server tokenizer file not found: {tokenizer}").into());
        }
        cmd.arg("--tokenizer").arg(engine_model_path(tokenizer));
    }
    Ok(())
}

fn valid_commit(value: &str) -> bool {
    (7..=40).contains(&value.len()) && value.bytes().all(|c| c.is_ascii_hexdigit())
}

pub(crate) fn reported_version(output: &str) -> Option<String> {
    output.lines().find_map(|line| {
        let (version, commit) = line
            .trim()
            .strip_prefix("stable-diffusion.cpp version ")?
            .split_once(", commit ")?;
        let commit = commit.trim();
        (!version.trim().is_empty() && valid_commit(commit))
            .then(|| format!("commit {}", commit.to_ascii_lowercase()))
    })
}

pub(crate) fn release_commit(release: &str) -> Option<&str> {
    let (build, commit) = release.strip_prefix("master-")?.split_once('-')?;
    if build.is_empty() || !build.bytes().all(|c| c.is_ascii_digit()) || !valid_commit(commit) {
        return None;
    }
    Some(commit)
}

pub(crate) fn revision_matches(installed: &str, release: &str) -> Option<bool> {
    let installed = installed.strip_prefix("commit ")?;
    if !valid_commit(installed) {
        return None;
    }
    let commit = release_commit(release)?;
    let installed = installed.to_ascii_lowercase();
    let commit = commit.to_ascii_lowercase();
    Some(installed.starts_with(&commit) || commit.starts_with(&installed))
}

fn release_assets<'a>(
    assets: &'a [serde_json::Value],
    os: &str,
    arch: &str,
    host_cuda: Option<(u32, u32)>,
) -> Result<Vec<&'a serde_json::Value>, Box<dyn Error>> {
    let matching_arch = |part: &str| match arch {
        "x86_64" => matches!(part, "x64" | "x86_64" | "amd64"),
        "aarch64" => matches!(part, "arm64" | "aarch64"),
        _ => false,
    };
    let platform = |asset: &'a serde_json::Value| -> Option<String> {
        let name = asset["name"].as_str()?.to_ascii_lowercase();
        let stem = name
            .strip_suffix(".zip")
            .or_else(|| name.strip_suffix(".tar.gz"))?;
        let platform = stem.strip_prefix("sd-")?.split_once("-bin-")?.1;
        let parts: Vec<_> = platform.split('-').collect();
        let arches: Vec<_> = parts
            .iter()
            .filter(|part| matches!(**part, "x64" | "x86_64" | "amd64" | "arm64" | "aarch64"))
            .collect();
        if arches.len() != 1 || !matching_arch(arches[0]) {
            return None;
        }
        let compatible = match os {
            "windows" => {
                parts.len() == 3 && matches!(parts[0], "win" | "windows") && matching_arch(parts[2])
            }
            "macos" => {
                (parts.len() == 4
                    && parts[0] == "darwin"
                    && parts[1] == "macos"
                    && matching_arch(parts[3]))
                    || (parts.len() == 2 && parts[0] == "macos" && matching_arch(parts[1]))
            }
            "linux" => {
                let base = if parts.first() == Some(&"linux") && parts.get(1) == Some(&"ubuntu") {
                    parts.get(3..)?
                } else if parts.first() == Some(&"linux") {
                    parts.get(1..)?
                } else {
                    return None;
                };
                (base.len() == 1 && matching_arch(base[0]))
                    || (base.len() == 2
                        && matching_arch(base[0])
                        && matches!(base[1], "cpu" | "vulkan"))
            }
            _ => false,
        };
        compatible.then(|| platform.to_string())
    };
    if os == "windows" {
        if let Some(host) = host_cuda {
            let mut cuda: Vec<_> = assets
                .iter()
                .filter_map(|asset| {
                    let platform = platform(asset)?;
                    platform.split('-').nth(1)?.strip_prefix("cuda")?;
                    let required = download::extract_cuda_version(&platform)?;
                    (required <= host).then_some((required, platform, asset))
                })
                .collect();
            cuda.sort_by_key(|entry| std::cmp::Reverse(entry.0));
            for (_, platform, binary) in cuda {
                let runtime = format!("cudart-sd-bin-{}.zip", platform.replacen("cuda", "cu", 1));
                if let Some(companion) = assets.iter().find(|asset| {
                    asset["name"]
                        .as_str()
                        .is_some_and(|name| name.eq_ignore_ascii_case(&runtime))
                }) {
                    return Ok(vec![companion, binary]);
                }
            }
        }
    }
    assets
        .iter()
        .find(|asset| {
            platform(asset).is_some_and(|platform| {
                os != "windows"
                    || platform
                        .split('-')
                        .nth(1)
                        .is_some_and(|backend| matches!(backend, "cpu" | "vulkan"))
            })
        })
        .map(|asset| vec![asset])
        .ok_or_else(|| {
            format!(
        "No compatible SD-server archive with verified platform and runtime pairing for {os}/{arch}"
    ).into()
        })
}

pub struct SdServerEngine {
    id: String,
    binary: PathBuf,
    distribution: Option<&'static str>,
    port: u16,
    client: SafeBlockingClient,
    _process: Arc<Mutex<ProcessGuard>>,
    default_steps: u32,
    default_cfg: f32,
    diagnostics: Arc<Mutex<SdDiagnostics>>,
    execution_lock: Mutex<()>,
    model: ModelConfig,
    pub(crate) active_job_id: Arc<Mutex<Option<String>>>,
    is_generating: Arc<std::sync::atomic::AtomicBool>,
    last_stderr_lines: Arc<Mutex<Vec<String>>>,
}

#[derive(Default)]
struct SdDiagnostics {
    fatal: Option<String>,
    weight_failures: Vec<String>,
    prefix_retries: usize,
}

impl SdDiagnostics {
    fn observe(&mut self, line: &str) {
        if weight_preparation_failure(line) {
            self.weight_failures.push(line.to_owned());
        }
        if prefix_cache_retry(line) {
            self.prefix_retries += 1;
        }
    }
}

/// Wan reads a T5 encoder and MiniMax H3 a language model, so the encoder file decides.
/// A file that does not show it is a language model keeps the rule that video models use T5.
fn text_encoder_flag(video: bool, encoder: &Path) -> &'static str {
    if video && !is_language_model(encoder) {
        "--t5xxl"
    } else {
        "--llm"
    }
}

fn is_language_model(encoder: &Path) -> bool {
    use std::io::Read;

    let Ok(info) = crate::detect::read_gguf(encoder) else {
        return false;
    };
    if !info.architecture.is_empty() {
        return !info.architecture.contains("t5");
    }
    // Files converted for sd-server can lack metadata; their tensor names come first.
    let mut header = Vec::new();
    std::fs::File::open(encoder)
        .and_then(|file| file.take(64 * 1024).read_to_end(&mut header))
        .is_ok()
        && header
            .windows(b"model.layers.".len())
            .any(|name| name == b"model.layers.")
}

fn prefix_cache_retry(line: &str) -> bool {
    line.starts_with("[W] Qwen Image 2.1: insufficient memory for prefix caching; retrying without it for this sampling run")
        && line.contains("qwen_image_2_1.hpp:")
}

fn weight_preparation_failure(line: &str) -> bool {
    (line.contains("[E]") || line.contains("[ERROR"))
        && line.contains("failed during weight preparation")
}

fn runtime_failure(diagnostics: &Mutex<SdDiagnostics>) -> Option<String> {
    diagnostics
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .fatal
        .clone()
}

fn checked_result<T>(
    diagnostics: &Mutex<SdDiagnostics>,
    result: Result<T, Box<dyn Error>>,
) -> Result<T, Box<dyn Error>> {
    let mut state = diagnostics.lock().unwrap_or_else(|p| p.into_inner());
    if state.weight_failures.len() > state.prefix_retries && state.fatal.is_none() {
        state.fatal = Some(format!(
            "sd-server failed during weight preparation: {}. Unload and reload the model before retrying; check available GPU memory.",
            state.weight_failures[0]
        ));
    }
    match &state.fatal {
        Some(error) => Err(error.clone().into()),
        None => result,
    }
}

impl SdServerEngine {
    fn spawn_child(
        bin_path: &Path,
        model: &ModelConfig,
        port: u16,
        diagnostics: Arc<Mutex<SdDiagnostics>>,
        last_stderr_lines: Arc<Mutex<Vec<String>>>,
    ) -> Result<std::process::Child, Box<dyn Error>> {
        let mut cmd = Command::new(bin_path);
        crate::embedding::configure_child(&mut cmd, bin_path);
        crate::embedding::no_window(&mut cmd);

        cmd.arg("--diffusion-model")
            .arg(engine_model_path(&model.model_path))
            .arg("--listen-ip")
            .arg("127.0.0.1")
            .arg("--listen-port")
            .arg(port.to_string())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        if let Some(ref llm) = model.text_encoder_path {
            if Path::new(llm).exists() {
                tracing::info!("[SdServerEngine] Attaching text encoder / LLM: {}", llm);
                let video = model.modality == crate::config::Modality::VideoGeneration
                    && model.embeddings_connectors_path.is_none();
                let flag = text_encoder_flag(video, Path::new(llm));
                cmd.arg(flag).arg(engine_model_path(llm));
            }
        }

        attach_tokenizer(&mut cmd, model.tokenizer_path.as_deref())?;

        if let Some(ref vae) = model.vae_path {
            if Path::new(vae).exists() {
                tracing::info!("[SdServerEngine] Attaching VAE: {}", vae);
                cmd.arg("--vae").arg(engine_model_path(vae));
            }
        }

        for (flag, path, label) in [
            (
                "--embeddings-connectors",
                &model.embeddings_connectors_path,
                "LTX connectors",
            ),
            ("--audio-vae", &model.audio_vae_path, "LTX audio VAE"),
        ] {
            if let Some(path) = path
                && Path::new(path).exists()
            {
                tracing::info!("[SdServerEngine] Attaching {label}: {path}");
                cmd.arg(flag).arg(engine_model_path(path));
            }
        }

        if let Some(ref vision) = model.llm_vision_path {
            if Path::new(vision).exists() {
                tracing::info!("[SdServerEngine] Attaching vision tower: {}", vision);
                cmd.arg("--llm_vision").arg(engine_model_path(vision));
            }
        }

        let steps = model.default_steps.unwrap_or(20);
        let cfg = model.default_cfg_scale.unwrap_or(4.5);
        let sampler = model.default_sample_method.as_deref().unwrap_or("euler");

        cmd.arg("--steps").arg(steps.to_string());
        cmd.arg("--cfg-scale").arg(cfg.to_string());
        cmd.arg("--sampling-method").arg(sampler);

        if let Some(ref r) = model.runtime {
            if let Some(ref extras) = r.extra_args {
                for arg in extras.split_whitespace() {
                    cmd.arg(arg);
                }
            }
        }
        attach_lora_directory(&mut cmd, model)?;

        let mut child = spawn_resident(cmd).map_err(|e| {
            format!(
                "Failed to spawn sd-server binary at '{}': {e}",
                bin_path.display()
            )
        })?;

        let stderr_pipe = child.stderr.take();
        let stdout_pipe = child.stdout.take();
        if let Some(pipe) = stdout_pipe {
            let diag = diagnostics.clone();
            std::thread::spawn(move || {
                for line in std::io::BufReader::new(pipe).lines().map_while(Result::ok) {
                    let trimmed = line.trim();
                    if trimmed.is_empty() || trimmed.contains("|==") {
                        continue;
                    }
                    if prefix_cache_retry(trimmed)
                        || trimmed.starts_with("[W]")
                        || trimmed.starts_with("[E]")
                        || trimmed.starts_with("[ERROR")
                    {
                        tracing::warn!("[sd-server] {trimmed}");
                        diag.lock()
                            .unwrap_or_else(|p| p.into_inner())
                            .observe(trimmed);
                    } else if trimmed.contains("auto-fit")
                        || trimmed.contains("total params memory size")
                        || trimmed.contains("Using SageAttention")
                        || trimmed.contains("get_learned_condition completed")
                        || trimmed.contains("encode_first_stage completed")
                        || trimmed.contains("sampling completed")
                        || trimmed.contains("decode_first_stage completed")
                        || trimmed.contains("generate_image completed")
                    {
                        tracing::info!("[sd-server] {trimmed}");
                    }
                }
            });
        }
        if let Some(pipe) = stderr_pipe {
            let lines_clone = last_stderr_lines;
            let diag = diagnostics;
            std::thread::spawn(move || {
                let reader = std::io::BufReader::new(pipe);
                for line in reader.lines().map_while(Result::ok) {
                    tracing::info!("[sd-server] {}", line);
                    diag.lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .observe(&line);
                    let mut l = lines_clone.lock().unwrap_or_else(|p| p.into_inner());
                    if l.len() >= 30 {
                        l.remove(0);
                    }
                    l.push(line);
                }
            });
        }
        Ok(child)
    }

    pub fn new(model: &ModelConfig) -> Result<Self, Box<dyn Error>> {
        if let Some(preferred) = unsloth::preferred_binary(model) {
            match preferred
                .map_err(|error| -> Box<dyn Error> { error.into() })
                .and_then(|binary| Self::start(model, binary, Some(unsloth::NAME)))
            {
                Ok(engine) => return Ok(engine),
                Err(error) => {
                    tracing::warn!(
                        model = %model.id,
                        %error,
                        "Unsloth sd-server unavailable; trying standard sd-server"
                    );
                    return Self::start_standard(model).map_err(|fallback| {
                        format!("{}: {error}; standard sd-server: {fallback}", unsloth::NAME).into()
                    });
                }
            }
        }
        match Self::start_standard(model) {
            Ok(engine) => Ok(engine),
            Err(standard_err) if std::env::var_os("SD_SERVER_PATH").is_none() => {
                if Self::resolve_binary(false).is_err()
                    && let Ok(binary) = unsloth::installed_binary()
                {
                    tracing::info!(
                        model = %model.id,
                        "Standard sd-server is not installed; using installed Unsloth sd-server"
                    );
                    return Self::start(model, binary, Some(unsloth::NAME));
                }
                Err(standard_err)
            }
            Err(standard_err) => Err(standard_err),
        }
    }

    fn start_standard(model: &ModelConfig) -> Result<Self, Box<dyn Error>> {
        Self::start(model, Self::resolve_binary(false)?, None)
    }

    fn start(
        model: &ModelConfig,
        binary: PathBuf,
        distribution: Option<&'static str>,
    ) -> Result<Self, Box<dyn Error>> {
        let port = Self::find_free_port()?;
        tracing::info!(
            "[SdServerEngine] Launching managed {} for '{}' on port {}...",
            crate::engine_inventory::display_name(distribution.unwrap_or("sd-server")),
            model.id,
            port
        );
        let last_stderr_lines = Arc::new(Mutex::new(Vec::new()));
        let diagnostics = Arc::new(Mutex::new(SdDiagnostics::default()));
        let child = Self::spawn_child(
            &binary,
            model,
            port,
            diagnostics.clone(),
            last_stderr_lines.clone(),
        )?;
        let guard = ProcessGuard::try_new(child, format!("sd-server-{}", model.id))?;
        Self::wait_for_server(port, &guard, &last_stderr_lines)?;

        let client = reqwest::blocking::Client::builder()
            .timeout(Duration::from_secs(600))
            .build()?;

        tracing::info!("[SdServerEngine] Managed sd-server is ready and healthy.");

        Ok(Self {
            id: model.id.clone(),
            binary,
            distribution,
            port,
            client: SafeBlockingClient::new(client),
            _process: guard,
            default_steps: model.default_steps.unwrap_or(20),
            default_cfg: model.default_cfg_scale.unwrap_or(4.5),
            diagnostics,
            execution_lock: Mutex::new(()),
            model: model.clone(),
            active_job_id: Arc::new(Mutex::new(None)),
            is_generating: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            last_stderr_lines,
        })
    }

    fn ensure_running(&self) -> Result<(), Box<dyn Error>> {
        let is_dead = {
            let mut guard = self._process.lock().unwrap_or_else(|p| p.into_inner());
            guard.try_wait()?.is_some()
        };
        if is_dead {
            tracing::info!(
                "[SdServerEngine] Managed process for '{}' on port {} is not running; restarting...",
                self.id,
                self.port
            );
            let child = Self::spawn_child(
                &self.binary,
                &self.model,
                self.port,
                self.diagnostics.clone(),
                self.last_stderr_lines.clone(),
            )?;
            let mut guard = self._process.lock().unwrap_or_else(|p| p.into_inner());
            guard.replace_child(child)?;
            drop(guard);
            Self::wait_for_server(self.port, &self._process, &self.last_stderr_lines)?;
        }
        Ok(())
    }

    fn find_free_port() -> Result<u16, Box<dyn Error>> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        Ok(listener.local_addr()?.port())
    }

    pub(crate) fn ensure_binary_installed() -> Result<PathBuf, Box<dyn Error>> {
        Self::resolve_binary(true)
    }

    fn resolve_binary(install: bool) -> Result<PathBuf, Box<dyn Error>> {
        let exe_name = if cfg!(windows) {
            "sd-server.exe"
        } else {
            "sd-server"
        };

        if let Ok(custom) = std::env::var("SD_SERVER_PATH") {
            let p = PathBuf::from(custom);
            if crate::embedding::root().is_some() && !p.is_absolute() {
                return Err("SD_SERVER_PATH must be absolute when Infer is embedded".into());
            }
            if p.exists() {
                return Ok(p);
            }
        }

        let base_dir = download::engine_bin()?.join("sd-server");
        let exe_path = base_dir.join(exe_name);
        if exe_path.exists() {
            return Ok(exe_path);
        }

        if let Some(nested) = download::find_executable_recursive(&base_dir, exe_name) {
            return Ok(nested);
        }

        let root_bin = download::engine_bin()?.join(exe_name);
        if root_bin.exists() {
            return Ok(root_bin);
        }

        if crate::embedding::root().is_none()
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
            return Err(download::engine_unavailable("sd-server").into());
        }

        tracing::info!("[SdServerEngine] Resolving sd-server runtime from the registry...");
        std::fs::create_dir_all(&base_dir)?;

        let client = download::create_download_client()?;
        let release_val = super::registry::sd_release(&client)?;

        Self::install_release(&client, &release_val, base_dir)
    }

    pub(crate) fn install_release(
        client: &reqwest::blocking::Client,
        release: &serde_json::Value,
        base_dir: PathBuf,
    ) -> Result<PathBuf, Box<dyn Error>> {
        std::fs::create_dir_all(&base_dir)?;
        let exe_name = if cfg!(windows) {
            "sd-server.exe"
        } else {
            "sd-server"
        };
        let exe_path = base_dir.join(exe_name);
        let assets = download::preferred_release(release)?["assets"]
            .as_array()
            .ok_or("Selected release has no engine assets")?;

        let selected = release_assets(
            assets,
            std::env::consts::OS,
            std::env::consts::ARCH,
            download::detect_host_cuda_version(),
        )?;
        let download_urls = selected
            .into_iter()
            .map(download::extract_release_asset_info)
            .collect::<Result<Vec<_>, _>>()?;

        for (name, _) in &download_urls {
            download::asset_sha256(assets, name)?;
        }

        for (archive_name, download_url) in download_urls {
            download::download_and_extract_sized(
                client,
                &download_url,
                &base_dir,
                &archive_name,
                "[SdServerEngine]",
                &download::asset_sha256(assets, &archive_name)?,
                assets
                    .iter()
                    .find(|asset| asset["name"].as_str() == Some(&archive_name))
                    .and_then(|asset| asset["size"].as_u64()),
            )?;
        }

        download::flatten_dlls(&base_dir);

        if !exe_path.exists() {
            if let Some(nested) = download::find_executable_recursive(&base_dir, exe_name) {
                download::expose_program(&nested, &exe_path);
            }
        }

        download::make_executable(&exe_path)?;

        if !exe_path.exists() {
            return Err(format!("Could not locate '{}' after extraction", exe_name).into());
        }

        tracing::info!(
            "[SdServerEngine] ✓ sd-server installed successfully at {}",
            exe_path.display()
        );
        Ok(exe_path)
    }

    fn wait_for_server(
        port: u16,
        guard_mutex: &Arc<Mutex<ProcessGuard>>,
        stderr_lines: &Arc<Mutex<Vec<String>>>,
    ) -> Result<(), Box<dyn Error>> {
        let start = Instant::now();
        let timeout = Duration::from_secs(120);

        while start.elapsed() < timeout {
            if let Ok(mut guard) = guard_mutex.try_lock() {
                if let Ok(Some(status)) = guard.try_wait() {
                    let logs = stderr_lines.lock().unwrap().join("\n");
                    return Err(format!(
                        "sd-server terminated prematurely with {status}\n--- [sd-server stderr] ---\n{logs}\n---------------------------"
                    ).into());
                }
            }

            if http_probe_success(port, "/v1/models") {
                return Ok(());
            }

            std::thread::sleep(Duration::from_millis(500));
        }

        Err("Timed out waiting for managed sd-server".into())
    }
}

impl InferenceEngine for SdServerEngine {
    fn id(&self) -> &str {
        &self.id
    }

    fn inventory_name(&self) -> Option<&'static str> {
        self.distribution
    }

    fn supports_cancellation(&self) -> bool {
        true
    }

    fn cancel(&self) {
        if let Ok(mut job) = self.active_job_id.lock() {
            if let Some(id) = job.take() {
                let port = self.port;
                std::thread::spawn(move || {
                    let client = reqwest::blocking::Client::new();
                    let _ = client
                        .post(format!("http://127.0.0.1:{port}/sdcpp/v1/jobs/{id}/cancel"))
                        .timeout(Duration::from_secs(2))
                        .send();
                });
                return;
            }
        }
        if self
            .is_generating
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            tracing::warn!(
                "[SdServerEngine] Cancelling in-flight generation for '{}' on port {}",
                self.id,
                self.port
            );
            if let Ok(mut guard) = self._process.lock() {
                let _ = guard.terminate();
            }
        }
    }

    fn execute(
        &self,
        task: &InferenceTaskRequest,
        _on_token: Option<&mut dyn FnMut(&str) -> bool>,
    ) -> Result<InferenceOutput, Box<dyn Error>> {
        let _execution = self
            .execution_lock
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        self.ensure_running()?;
        self.is_generating
            .store(true, std::sync::atomic::Ordering::Relaxed);
        struct GenGuard<'a>(&'a std::sync::atomic::AtomicBool);
        impl Drop for GenGuard<'_> {
            fn drop(&mut self) {
                self.0.store(false, std::sync::atomic::Ordering::Relaxed);
            }
        }
        let _gen_guard = GenGuard(&self.is_generating);
        if let Some(error) = runtime_failure(&self.diagnostics) {
            return Err(error.into());
        }
        {
            let mut state = self.diagnostics.lock().unwrap_or_else(|p| p.into_inner());
            state.weight_failures.clear();
            state.prefix_retries = 0;
        }
        let result = (|| match task {
            InferenceTaskRequest::ImageEdit { .. } => self.execute_edit(task),
            InferenceTaskRequest::VideoGeneration { .. } => self.execute_video(task),
            InferenceTaskRequest::ImageGeneration {
                prompt,
                negative_prompt,
                size,
                response_format,
                steps,
                cfg_scale,
                seed,
                sample_method,
            } => {
                let endpoint = format!("http://127.0.0.1:{}/v1/images/generations", self.port);
                let (width, height) = if let Some(s) = size {
                    let parts: Vec<&str> = if s.contains('x') {
                        s.split('x').collect()
                    } else if s.contains('×') {
                        s.split('×').collect()
                    } else {
                        s.split('*').collect()
                    };
                    if parts.len() == 2 {
                        (
                            parts[0].trim().parse::<u32>().unwrap_or(1024),
                            parts[1].trim().parse::<u32>().unwrap_or(1024),
                        )
                    } else {
                        (1024, 1024)
                    }
                } else {
                    (1024, 1024)
                };

                let final_steps = steps.unwrap_or(self.default_steps);
                let final_cfg = cfg_scale.unwrap_or(self.default_cfg);
                let size_str = format!("{}x{}", width, height);

                let mut extra_map = serde_json::Map::new();
                extra_map.insert(
                    "sample_params".to_string(),
                    native_sampling_args(final_steps, final_cfg, sample_method.as_deref()),
                );

                if let Some(s) = seed {
                    if *s >= 0 {
                        extra_map.insert("seed".to_string(), serde_json::json!(s));
                    }
                }
                if let Some(np) = negative_prompt {
                    if !np.trim().is_empty() {
                        extra_map
                            .insert("negative_prompt".to_string(), serde_json::json!(np.trim()));
                    }
                }
                let final_prompt = image_generation_prompt(prompt, extra_map, &self.model.lora)?;

                let mut body = serde_json::json!({
                    "prompt": final_prompt,
                    "size": size_str,
                    "width": width,
                    "height": height,
                    "response_format": response_format.as_deref().unwrap_or("b64_json"),
                });

                if let Some(s) = seed {
                    if *s >= 0 {
                        body["seed"] = serde_json::json!(s);
                    }
                }
                if let Some(np) = negative_prompt {
                    if !np.trim().is_empty() {
                        body["negative_prompt"] = serde_json::json!(np.trim());
                    }
                }

                tracing::info!(
                    "[SdServerEngine] Generating image ({} steps | CFG: {:.1} | size: {}{}{})...",
                    final_steps,
                    final_cfg,
                    size_str,
                    seed.map(|s| format!(" | seed: {s}")).unwrap_or_default(),
                    negative_prompt
                        .as_ref()
                        .map(|np| format!(" | neg: \"{}\"", np.trim()))
                        .unwrap_or_default()
                );

                let resp = self.client.post(&endpoint).json(&body).send()?;
                if !resp.status().is_success() {
                    let err_text = resp.text().unwrap_or_default();
                    return Err(format!("sd-server returned error: {err_text}").into());
                }

                let result: serde_json::Value = resp.json()?;
                let mut data_vec = Vec::new();
                if let Some(arr) = result["data"].as_array() {
                    for item in arr {
                        data_vec.push(ImageData {
                            b64_json: item["b64_json"].as_str().map(|s| s.to_string()),
                            url: item["url"].as_str().map(|s| s.to_string()),
                        });
                    }
                }

                let created = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_secs();

                Ok(InferenceOutput {
                    response: InferenceTaskResponse::Image(ImageGenerationResponse {
                        created,
                        data: data_vec,
                    }),
                    usage: Usage::new(prompt.len() as u32 / 4, 1),
                })
            }
            _ => Err("SdServerEngine only supports image and video generation tasks".into()),
        })();
        let result = checked_result(&self.diagnostics, result);
        if runtime_failure(&self.diagnostics).is_some() {
            let _ = self
                ._process
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .terminate();
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sends_configured_lora_as_an_explicit_sd_server_argument() {
        let adapters = [crate::config::LoraConfig {
            name: "fixture".into(),
            path: r"\\?\D:\Model Adapters\fixture.gguf".into(),
            scale: 0.8,
        }];
        let prompt = image_generation_prompt("test", serde_json::Map::new(), &adapters).unwrap();
        let extras = prompt
            .strip_prefix("test<sd_cpp_extra_args>")
            .unwrap()
            .strip_suffix("</sd_cpp_extra_args>")
            .unwrap();
        let parsed: serde_json::Value = serde_json::from_str(extras).unwrap();
        assert_eq!(
            parsed["lora"],
            serde_json::json!([{"path": adapters[0].path, "multiplier": 0.8f32}])
        );
        assert!(image_generation_prompt(&prompt, serde_json::Map::new(), &adapters).is_err());
        assert_eq!(
            image_generation_prompt(&prompt, serde_json::Map::new(), &[]).unwrap(),
            prompt
        );
    }

    #[test]
    fn video_text_encoder_flag_follows_the_encoder_file() {
        fn gguf(architecture: Option<&str>, tensor: &str) -> Vec<u8> {
            let text = |out: &mut Vec<u8>, value: &str| {
                out.extend((value.len() as u64).to_le_bytes());
                out.extend(value.as_bytes());
            };
            let mut out = b"GGUF".to_vec();
            out.extend(3u32.to_le_bytes());
            out.extend(1u64.to_le_bytes());
            out.extend((architecture.is_some() as u64).to_le_bytes());
            if let Some(architecture) = architecture {
                text(&mut out, "general.architecture");
                out.extend(8u32.to_le_bytes());
                text(&mut out, architecture);
            }
            text(&mut out, tensor);
            out.extend(1u32.to_le_bytes());
            out.extend(1u64.to_le_bytes());
            out.extend(0u32.to_le_bytes());
            out.extend(0u64.to_le_bytes());
            out
        }
        let root = std::env::current_dir()
            .unwrap()
            .join("target")
            .join(format!("encoder-{}", crate::setup::generate_api_key()));
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("encoder.gguf");
        for (architecture, tensor, flag) in [
            (Some("t5encoder"), "enc.blk.0.attn_k.weight", "--t5xxl"),
            (Some("qwen3vl"), "blk.0.attn_k.weight", "--llm"),
            (None, "model.layers.0.mlp.down_proj.weight", "--llm"),
            (None, "encoder.block.0.layer.0.weight", "--t5xxl"),
        ] {
            std::fs::write(&path, gguf(architecture, tensor)).unwrap();
            assert_eq!(text_encoder_flag(true, &path), flag, "{tensor}");
            assert_eq!(text_encoder_flag(false, &path), "--llm");
        }
        std::fs::write(&path, b"safetensors").unwrap();
        assert_eq!(text_encoder_flag(true, &path), "--t5xxl");
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn tokenizer_path_with_spaces_is_one_argument() {
        let root = std::env::current_dir()
            .unwrap()
            .join("target")
            .join(format!(
                "tokenizer fixture {}",
                crate::setup::generate_api_key()
            ));
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("tokenizer.json");
        std::fs::write(&path, "{}").unwrap();
        let mut command = Command::new("sd-server");
        attach_tokenizer(&mut command, path.to_str()).unwrap();
        let args: Vec<_> = command.get_args().collect();
        assert_eq!(args.len(), 2);
        assert_eq!(args[0], "--tokenizer");
        assert_eq!(args[1], path.as_os_str());
        #[cfg(windows)]
        {
            let canonical = path.canonicalize().unwrap();
            let mut command = Command::new("sd-server");
            attach_tokenizer(&mut command, canonical.to_str()).unwrap();
            assert_eq!(command.get_args().nth(1).unwrap(), path.as_os_str());
        }
        assert!(attach_tokenizer(&mut command, root.join("missing.json").to_str()).is_err());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn registry_release_selects_real_platform_bundles() {
        let release = super::super::registry::parse_sd(include_bytes!(
            "../../../../../public/registry/engines.v2.json"
        ))
        .unwrap();
        let assets = release["assets"].as_array().unwrap();
        let cuda = release_assets(assets, "windows", "x86_64", Some((12, 8))).unwrap();
        assert_eq!(cuda.len(), 2);
        assert_eq!(cuda[0]["name"], "cudart-sd-bin-win-cu12-x64.zip");
        let commit = release["tag_name"]
            .as_str()
            .unwrap()
            .rsplit('-')
            .next()
            .unwrap();
        assert_eq!(
            cuda[1]["name"],
            format!("sd-master-{commit}-bin-win-cuda12-x64.zip")
        );
        assert!(release_assets(assets, "linux", "x86_64", None).is_ok());
        assert!(release_assets(assets, "macos", "aarch64", None).is_ok());
        assert!(release_assets(assets, "windows", "aarch64", None).is_err());
    }

    #[test]
    fn weight_preparation_error_requires_a_matching_recovery() {
        let failure = "[E] qwen_image_2_1 segment 23/34 (qwen_image_2_1.transformer_blocks.21) failed during weight preparation --- ggml_runner.cpp:933";
        assert!(weight_preparation_failure(failure));
        assert!(weight_preparation_failure(
            "[ERROR] model failed during weight preparation"
        ));
        assert!(!weight_preparation_failure(
            "[W] retrying weight preparation"
        ));
        let state = Mutex::new(SdDiagnostics::default());
        assert_eq!(
            checked_result(&state, Ok::<_, Box<dyn Error>>(200)).unwrap(),
            200
        );
        state.lock().unwrap().observe(failure);
        for response in [Ok(200), Err("connection closed".into())] {
            let error = checked_result(&state, response).unwrap_err().to_string();
            assert!(error.contains("failed during weight preparation"));
        }
        let recovered = Mutex::new(SdDiagnostics::default());
        recovered.lock().unwrap().observe("[W] Qwen Image 2.1: insufficient memory for prefix caching; retrying without it for this sampling run --- qwen_image_2_1.hpp:585");
        recovered.lock().unwrap().observe(failure);
        assert_eq!(
            checked_result(&recovered, Ok::<_, Box<dyn Error>>(200)).unwrap(),
            200
        );
        recovered.lock().unwrap().observe(failure);
        assert!(checked_result(&recovered, Ok::<_, Box<dyn Error>>(200)).is_err());
    }

    #[test]
    fn sd_packages_match_platform_and_pair_cuda_dependencies_exactly() {
        let names = [
            "sd-master-37bc88b-bin-win-cuda13-x64.zip.sha256",
            "sd-master-37bc88b-bin-win-cuda12-arm64.zip",
            "cudart-sd-bin-win-cu13-x64.zip",
            "sd-master-37bc88b-bin-win-cuda13-x64.zip",
            "cudart-sd-bin-win-cu12-x64.zip",
            "sd-master-37bc88b-bin-win-cuda12-x64.zip",
            "sd-master-37bc88b-bin-win-cpu-x64.zip",
            "sd-master-37bc88b-bin-Linux-Ubuntu-24.04-x86_64-rocm-10.1.0.zip",
            "sd-master-37bc88b-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip",
            "sd-master-37bc88b-bin-Linux-Ubuntu-24.04-x86_64.zip",
            "sd-master-37bc88b-bin-Darwin-macOS-26.6.2-arm64.zip",
        ];
        let assets: Vec<_> = names
            .iter()
            .map(|name| serde_json::json!({"name":name}))
            .collect();
        for (os, arch, cuda, expected) in [
            ("windows", "x86_64", Some((13, 0)), vec![2, 3]),
            ("windows", "x86_64", Some((12, 8)), vec![4, 5]),
            ("windows", "x86_64", Some((11, 8)), vec![6]),
            ("windows", "x86_64", None, vec![6]),
            ("windows", "aarch64", Some((12, 8)), vec![]),
            ("linux", "x86_64", None, vec![8]),
            ("linux", "x86_64", Some((13, 0)), vec![8]),
            ("linux", "aarch64", None, vec![]),
            ("macos", "aarch64", None, vec![10]),
            ("macos", "x86_64", None, vec![]),
            ("windows", "riscv64", None, vec![]),
            ("android", "x86_64", None, vec![]),
        ] {
            let result = release_assets(&assets, os, arch, cuda);
            if expected.is_empty() {
                assert!(result.is_err(), "{os}/{arch}/{cuda:?}");
            } else {
                let selected: Vec<_> = result
                    .unwrap()
                    .iter()
                    .map(|asset| asset["name"].as_str().unwrap())
                    .collect();
                assert_eq!(
                    selected,
                    expected
                        .iter()
                        .map(|index| names[*index])
                        .collect::<Vec<_>>(),
                    "{os}/{arch}/{cuda:?}"
                );
            }
        }
        let missing_runtime: Vec<_> = assets
            .iter()
            .filter(|asset| asset["name"] != names[4])
            .cloned()
            .collect();
        assert_eq!(
            release_assets(&missing_runtime, "windows", "x86_64", Some((12, 8))).unwrap()[0]["name"],
            names[6]
        );
        assert!(release_assets(&assets[5..6], "windows", "x86_64", Some((12, 8))).is_err());
        let malformed = serde_json::json!({"name":"sd-master-37bc88b-bin-win-cpu-arm64-x64.zip"});
        assert!(release_assets(&[malformed], "windows", "x86_64", None).is_err());
    }

    #[test]
    fn sd_identity_uses_reported_commits_and_never_infers_release_order() {
        for (output, expected) in [
            (
                "stable-diffusion.cpp version unknown, commit be48649\r\n",
                Some("commit be48649"),
            ),
            (
                "stable-diffusion.cpp version 1.0.0, commit BE48649ABC\n",
                Some("commit be48649abc"),
            ),
            ("stable-diffusion.cpp version unknown, commit unknown", None),
            (
                "stable-diffusion.cpp version unknown, commit be48649-dirty",
                None,
            ),
            ("stable-diffusion.cpp version unknown, commit bad", None),
            ("other-engine version unknown, commit be48649", None),
            ("Usage: sd-server --version", None),
        ] {
            assert_eq!(reported_version(output).as_deref(), expected, "{output}");
        }
        for (installed, release, expected) in [
            ("commit be48649", "master-1017-be48649", Some(true)),
            ("commit be48649abc", "master-1017-BE48649", Some(true)),
            ("commit be48649", "master-1017-be48649abc", Some(true)),
            ("commit be48649", "master-1028-37bc88b", Some(false)),
            ("commit 37bc88b", "master-1017-be48649", Some(false)),
            ("Unknown", "master-1028-37bc88b", None),
            ("commit be48649", "master-bad-be48649", None),
            ("commit be48649", "master-1017-unknown", None),
            ("commit be48649", "v1.0.0", None),
        ] {
            assert_eq!(
                revision_matches(installed, release),
                expected,
                "{installed}/{release}"
            );
        }
    }
}

#[cfg(test)]
mod companion_tests {
    use super::*;

    #[test]
    fn sampling_controls_match_native_request_schema() {
        assert_eq!(
            native_sampling_args(1, 2.75, Some(" heun ")),
            serde_json::json!({
                "sample_steps":1, "sample_method":"heun", "guidance":{"txt_cfg":2.75}
            })
        );
        assert_eq!(
            native_sampling_args(30, 6.0, None),
            serde_json::json!({
                "sample_steps":30, "guidance":{"txt_cfg":6.0}
            })
        );
    }

    #[test]
    fn companion_files_and_recognized_directories() {
        let root = std::env::temp_dir().join(format!(
            "rune-sd-companion-{}",
            crate::setup::generate_api_key()
        ));
        std::fs::create_dir_all(&root).unwrap();
        assert!(!companion_path_available(&root.join("missing")));
        assert!(!companion_path_available(&root));
        let file = root.join("encoder.safetensors");
        std::fs::write(&file, b"fixture").unwrap();
        assert!(companion_path_available(&file));
        for marker in [
            "model.safetensors.index.json",
            "model_index.json",
            "unet/diffusion_pytorch_model.safetensors",
        ] {
            let path = root.join(marker);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, b"fixture").unwrap();
            assert!(companion_path_available(&root), "{marker}");
            std::fs::remove_file(path).unwrap();
        }
        std::fs::remove_dir_all(root).unwrap();
    }
}
