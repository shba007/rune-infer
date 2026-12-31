use super::super::registry::{
    AudioSpeechProfile, File, cuda_compute_capabilities, preferred_audio,
};
use super::{
    AudioEngine, audio_model_family, check_ram_budget, download, generate_unique_audio_id,
    nonempty_wav,
};
use crate::config::{Modality, ModelConfig};
use crate::engine_inventory::probe_engine_command;
use crate::inference::process::{
    ProcessGuard, SafeBlockingClient, configure_death_signal, http_probe_success,
};
use crate::inference::traits::InferenceEngine;
use crate::inference::types::{InferenceOutput, InferenceTaskRequest, InferenceTaskResponse};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::io::BufRead;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

pub(crate) const NAME: &str = "audio-cpp-unsloth";
pub(crate) const EXECUTABLE: &str = "audiocpp_server";

pub(crate) fn supported_host() -> bool {
    static SUPPORTED: OnceLock<bool> = OnceLock::new();
    *SUPPORTED.get_or_init(|| {
        let Some(pin) = preferred_audio() else {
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

pub(crate) fn verified_binary(binary: &Path) -> bool {
    let Some(pin) = preferred_audio() else {
        return false;
    };
    probe_engine_command(binary, &["--version"]).is_some_and(|(stdout, stderr)| {
        let mut lines = stdout.lines().chain(stderr.lines()).map(str::trim);
        lines.next() == Some(format!("audio.cpp {}", pin.tag).as_str())
            && lines.next().is_some_and(|line| {
                line.strip_prefix("git: ")
                    .and_then(|value| value.split_whitespace().next())
                    .is_some_and(|commit| commit.len() >= 7 && pin.commit.starts_with(commit))
            })
    })
}

pub(crate) fn cuda_ready(binary: &Path) -> bool {
    probe_engine_command(binary, &["--list-devices", "--json"]).is_some_and(|(stdout, stderr)| {
        stdout
            .lines()
            .chain(stderr.lines())
            .filter_map(|line| serde_json::from_str::<Value>(line).ok())
            .any(|value| {
                value["devices"]
                    .as_array()
                    .is_some_and(|devices| devices.iter().any(|device| device["backend"] == "cuda"))
            })
    })
}

pub(crate) fn install(destination: &Path) -> Result<PathBuf> {
    let pin = preferred_audio().context("Unsloth audio.cpp requires Windows x64")?;
    ensure!(
        supported_host(),
        "Unsloth audio.cpp requires a compatible NVIDIA GPU and CUDA driver"
    );
    let client = download::create_download_client().map_err(|error| anyhow::anyhow!("{error}"))?;
    let extract = |file: &File, directory: &Path| -> Result<()> {
        let name = file
            .url
            .rsplit('/')
            .next()
            .context("Missing archive name")?;
        std::fs::create_dir_all(directory)?;
        download::download_and_extract_sized(
            &client,
            &file.url,
            directory,
            name,
            "[AudioUnsloth]",
            &file.sha256,
            Some(file.size_bytes),
        )
        .map_err(|error| anyhow::anyhow!("{error}"))?;
        Ok(())
    };
    extract(&pin.package, destination)?;
    let executable = download::find_executable_recursive(destination, &format!("{EXECUTABLE}.exe"))
        .context("Unsloth bundle does not contain audiocpp_server.exe")?;
    if !cuda_ready(&executable) {
        let directory = executable.parent().context("Missing engine directory")?;
        extract(&pin.cuda_runtime, directory)?;
        download::flatten_dlls(directory);
    }
    Ok(executable)
}

pub(crate) fn try_start(model: &ModelConfig) -> Option<AudioServer> {
    let profile = preferred_audio()?.speech_models.get(&model.id)?;
    let (gpu, args) = model.runtime.as_ref().map_or((true, ""), |runtime| {
        (
            runtime.gpu_layers > 0,
            runtime.extra_args.as_deref().unwrap_or_default(),
        )
    });
    if model.modality != Modality::TextToSpeech
        || (!gpu && !profile.verified_cpu)
        || !args
            .split_whitespace()
            .eq(profile.cli_args.iter().map(String::as_str))
        || ["AUDIOCPP_PATH", "AUDIO8_PATH"]
            .into_iter()
            .any(|key| std::env::var_os(key).is_some())
        || !Path::new(&model.model_path).is_absolute()
        || audio_model_family(Path::new(&model.model_path)).as_deref() != Some(&profile.family)
    {
        return None;
    }
    let root = download::engine_bin().ok()?.join(NAME);
    let binary = download::find_executable_recursive(&root, &format!("{EXECUTABLE}.exe"))?;
    if !verified_binary(&binary) || (gpu && (!supported_host() || !cuda_ready(&binary))) {
        return None;
    }
    let backend = if gpu { "cuda" } else { "cpu" };
    match AudioServer::start(model, profile, &binary, backend) {
        Ok(server) => Some(server),
        Err(error) => {
            tracing::warn!(model = %model.id, %error, "Unsloth audio.cpp failed to start; trying standard audio.cpp");
            None
        }
    }
}

pub(crate) struct AudioServer {
    id: String,
    port: u16,
    client: SafeBlockingClient,
    _process: Arc<Mutex<ProcessGuard>>,
}

struct TemporaryConfig(PathBuf);

impl Drop for TemporaryConfig {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

impl AudioServer {
    fn start(
        model: &ModelConfig,
        profile: &AudioSpeechProfile,
        binary: &Path,
        backend: &str,
    ) -> Result<Self> {
        check_ram_budget(&model.id, Path::new(&model.model_path), backend)
            .map_err(|error| anyhow::anyhow!("{error}"))?;
        let port = TcpListener::bind(("127.0.0.1", 0))?.local_addr()?.port();
        let mut entry = profile.server_options.clone();
        entry.extend([
            ("id".into(), json!(model.id)),
            ("family".into(), json!(profile.family)),
            ("path".into(), json!(model.model_path)),
            ("task".into(), json!("tts")),
            ("mode".into(), json!("offline")),
        ]);
        let config = json!({
            "host": "127.0.0.1", "port": port, "backend": backend,
            "lazy_load": false, "max_loaded_models": 1,
            "log_request_body": false, "models": [entry]
        });
        let config_path =
            std::env::temp_dir().join(format!("rune-audio-{}.json", generate_unique_audio_id()));
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&config_path)?;
        let config_path = TemporaryConfig(config_path);
        serde_json::to_writer(&mut file, &config)?;
        drop(file);

        let directory = binary
            .parent()
            .context("Missing audio.cpp server directory")?;
        let mut command = Command::new(binary);
        crate::inference::process::no_window(&mut command);
        crate::embedding::no_window(&mut command);
        configure_death_signal(&mut command);
        AudioEngine::configure_command_env(&mut command, directory);
        command
            .current_dir(directory)
            .arg("--config")
            .arg(&config_path.0)
            .arg("--no-ui")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        tracing::info!(model = %model.id, port, backend, "Launching managed Unsloth audio.cpp");
        let mut child = command.spawn()?;
        if let Some(stderr) = child.stderr.take() {
            std::thread::spawn(move || {
                for line in std::io::BufReader::new(stderr)
                    .lines()
                    .map_while(Result::ok)
                {
                    tracing::debug!("[Unsloth audio.cpp] {line}");
                }
            });
        }
        let process = ProcessGuard::try_new(child, format!("{NAME}-{}", model.id))
            .map_err(|error| anyhow::anyhow!("{error}"))?;
        let deadline = Instant::now() + Duration::from_secs(120);
        while Instant::now() < deadline {
            if let Some(status) = process
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .try_wait()?
            {
                anyhow::bail!("Unsloth audio.cpp exited with {status} while loading the model");
            }
            if http_probe_success(port, "/health") {
                let client = reqwest::blocking::Client::builder()
                    .no_proxy()
                    .timeout(Duration::from_secs(300))
                    .build()?;
                return Ok(Self {
                    id: model.id.clone(),
                    port,
                    client: SafeBlockingClient::new(client),
                    _process: process,
                });
            }
            std::thread::sleep(Duration::from_millis(250));
        }
        anyhow::bail!("Timed out waiting for Unsloth audio.cpp to load the model")
    }
}

impl InferenceEngine for AudioServer {
    fn id(&self) -> &str {
        &self.id
    }

    fn inventory_name(&self) -> Option<&'static str> {
        Some(NAME)
    }

    fn execute(
        &self,
        task: &InferenceTaskRequest,
        _on_token: Option<&mut dyn FnMut(&str) -> bool>,
    ) -> Result<InferenceOutput, Box<dyn std::error::Error>> {
        let InferenceTaskRequest::AudioSpeech { input, .. } = task else {
            return Err("Unsloth audio.cpp currently serves speech synthesis only".into());
        };
        super::validate_task(task)?;
        let response = self
            .client
            .post(format!("http://127.0.0.1:{}/v1/audio/speech", self.port))
            .json(&json!({"model": self.id, "input": input, "response_format": "wav"}))
            .send()?;
        if !response.status().is_success() {
            let status = response.status();
            return Err(format!(
                "Unsloth audio.cpp speech request failed with {status}: {}",
                response.text()?
            )
            .into());
        }
        Ok(InferenceOutput {
            response: InferenceTaskResponse::Audio(nonempty_wav(response.bytes()?.to_vec())?),
            usage: Default::default(),
        })
    }
}
