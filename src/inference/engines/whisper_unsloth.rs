use super::super::download;
use super::super::llama_server::install::{UNSLOTH_DIRECTORY, UNSLOTH_NAME, managed_binary};
use super::super::registry::preferred_whisper;
use crate::inference::process::{ProcessGuard, SafeBlockingClient, configure_death_signal};
use crate::inference::types::{InferenceOutput, InferenceTaskResponse};
use crate::types::{AudioTranscriptionResponse, AudioTranslationResponse, Usage};
use anyhow::{Context, Result, ensure};
use reqwest::blocking::{Client, multipart};
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub(crate) const NAME: &str = "whisper-cpp-unsloth";
pub(crate) const DIRECTORY: &str = NAME;
const SERVER_EXE: &str = "whisper-server.exe";

#[derive(Deserialize)]
struct Bundle {
    packaging_tag: String,
    requires_llama_tag: String,
    upstream_tag: Option<String>,
}

fn read_bundle(executable: &Path) -> Result<Bundle> {
    let directory = executable
        .parent()
        .context("Missing Whisper binary directory")?;
    ensure!(
        directory.join("whisper.dll").is_file(),
        "Whisper bundle is missing whisper.dll"
    );
    Ok(serde_json::from_slice(&std::fs::read(
        directory.join("UNSLOTH_WHISPER_PREBUILT_INFO.json"),
    )?)?)
}

pub(crate) fn installed_version(executable: &Path) -> Option<String> {
    let bundle = read_bundle(executable).ok()?;
    let upstream = bundle.upstream_tag?;
    bundle
        .packaging_tag
        .strip_prefix(&upstream)
        .filter(|suffix| suffix.starts_with("-unsloth."))?;
    Some(upstream)
}

pub(crate) fn paired_llama(bin: &Path) -> Option<PathBuf> {
    let expected = preferred_whisper()?;
    [
        bin.join(DIRECTORY).join(UNSLOTH_DIRECTORY),
        bin.join(UNSLOTH_DIRECTORY),
    ]
    .into_iter()
    .find_map(|root| matching_runtime(&root, &expected.llama_tag))
}

fn matching_runtime(root: &Path, tag: &str) -> Option<PathBuf> {
    let receipt: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join(".rune-engine.json")).ok()?).ok()?;
    if receipt["engine"].as_str() != Some(UNSLOTH_NAME) || receipt["version"].as_str() != Some(tag)
    {
        return None;
    }
    let binary = managed_binary(root, "llama-server.exe")?
        .canonicalize()
        .ok()?;
    let directory = binary.parent()?;
    directory
        .join("ggml.dll")
        .is_file()
        .then(|| directory.to_path_buf())
}

pub(crate) fn bundled_server(root: &Path) -> Result<PathBuf> {
    let pin = preferred_whisper().context("Unsloth Whisper is unsupported on this platform")?;
    let executable = download::find_executable_recursive(root, SERVER_EXE)
        .context("Whisper archive does not contain whisper-server.exe")?;
    let info = read_bundle(&executable)?;
    ensure!(
        info.packaging_tag == pin.tag && info.requires_llama_tag == pin.llama_tag,
        "Unsloth Whisper bundle does not match its approved llama.cpp dependency"
    );
    Ok(executable.canonicalize()?)
}

pub(crate) fn install(bin: &Path, destination: &Path) -> Result<PathBuf> {
    let pin = preferred_whisper().context("Unsloth Whisper is unsupported on this platform")?;
    let client = download::create_download_client().map_err(|e| anyhow::anyhow!("{e}"))?;
    // Slim Whisper builds require an exact GGML revision, independent of the chat engine.
    if let Some(release) = pin.runtime_release().map_err(|e| anyhow::anyhow!("{e}"))? {
        let runtime = destination.join(UNSLOTH_DIRECTORY);
        super::super::llama_server::install::install_release(&client, &release, runtime.clone())
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        ensure!(
            matching_runtime(&runtime, &pin.llama_tag).is_some(),
            "Invalid Whisper GGML runtime"
        );
    } else {
        ensure!(
            paired_llama(bin).is_some(),
            "Install llama-cpp-unsloth {} before installing Unsloth Whisper",
            pin.llama_tag
        );
    }
    let archive = pin
        .package
        .url
        .rsplit('/')
        .next()
        .context("Invalid Whisper archive URL")?;
    std::fs::create_dir_all(destination)?;
    download::download_and_extract_sized(
        &client,
        &pin.package.url,
        destination,
        archive,
        "[WhisperUnsloth]",
        &pin.package.sha256,
        Some(pin.package.size_bytes),
    )
    .map_err(|e| anyhow::anyhow!("{e}"))?;
    bundled_server(destination)
}

pub(super) struct Server {
    client: SafeBlockingClient,
    base: String,
    _process: Arc<Mutex<ProcessGuard>>,
}

impl Server {
    pub(super) fn start(binary: &Path, llama: &Path, model: &Path, no_gpu: bool) -> Result<Self> {
        let client = Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(120))
            .build()?;
        let port = std::net::TcpListener::bind(("127.0.0.1", 0))?
            .local_addr()?
            .port();
        let base = format!("http://127.0.0.1:{port}");
        let mut command = Command::new(binary);
        crate::embedding::no_window(&mut command);
        configure_death_signal(&mut command);
        let inherited = std::env::var_os("PATH").unwrap_or_default();
        let paths = std::iter::once(llama.to_path_buf())
            .chain(std::env::split_paths(&inherited).filter(|path| path.is_absolute()));
        command
            .current_dir(llama)
            .env("PATH", std::env::join_paths(paths)?)
            .env_remove("GGML_BACKEND_PATH")
            .args([
                "--host",
                "127.0.0.1",
                "--port",
                &port.to_string(),
                "--language",
                "auto",
            ])
            .arg("--model")
            .arg(model)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        if no_gpu {
            command.arg("--no-gpu");
        }
        let mut child = command.spawn()?;
        if let Some(stderr) = child.stderr.take() {
            std::thread::spawn(move || {
                use std::io::BufRead;
                for line in std::io::BufReader::new(stderr)
                    .lines()
                    .map_while(Result::ok)
                {
                    tracing::info!(target: "whisper_unsloth", "{line}");
                }
            });
        }
        let process = ProcessGuard::try_new(child, NAME)?;
        let ready = format!("{base}/health");
        let deadline = Instant::now() + Duration::from_secs(60);
        while Instant::now() < deadline {
            if let Some(status) = process
                .lock()
                .map_err(|_| anyhow::anyhow!("Whisper process lock poisoned"))?
                .try_wait()?
            {
                anyhow::bail!("Unsloth Whisper exited during startup ({status})");
            }
            if client
                .get(&ready)
                .timeout(Duration::from_millis(600))
                .send()
                .is_ok_and(|response| response.status().is_success())
            {
                return Ok(Self {
                    client: SafeBlockingClient::new(client),
                    base,
                    _process: process,
                });
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        anyhow::bail!("Timed out starting Unsloth Whisper")
    }

    pub(super) fn infer(
        &self,
        bytes: &[u8],
        prompt: Option<&str>,
        language: Option<&str>,
        temperature: Option<f32>,
        translate: bool,
        format: Option<&str>,
    ) -> Result<InferenceOutput> {
        let native_text_format = format.filter(|value| matches!(*value, "text" | "srt" | "vtt"));
        let mut form = multipart::Form::new()
            .part(
                "file",
                multipart::Part::bytes(bytes.to_vec())
                    .file_name("audio.wav")
                    .mime_str("audio/wav")?,
            )
            .text(
                "response_format",
                native_text_format.unwrap_or("verbose_json").to_owned(),
            )
            .text("language", language.unwrap_or("auto").to_owned());
        if let Some(prompt) = prompt {
            form = form.text("prompt", prompt.to_owned());
        }
        if let Some(temperature) = temperature {
            form = form.text("temperature", temperature.to_string());
        }
        if translate {
            form = form.text("translate", "true");
        }
        let response = self
            .client
            .post(format!("{}/inference", self.base))
            .multipart(form)
            .send()?
            .error_for_status()?;
        if native_text_format.is_some() {
            return Ok(InferenceOutput {
                response: InferenceTaskResponse::Text(response.text()?),
                usage: Usage::default(),
            });
        }
        let response: AudioTranscriptionResponse = response.json()?;
        let response = if translate {
            InferenceTaskResponse::Translation(AudioTranslationResponse {
                text: response.text.trim().to_owned(),
            })
        } else {
            InferenceTaskResponse::Transcription(AudioTranscriptionResponse {
                text: response.text.trim().to_owned(),
                ..response
            })
        };
        Ok(InferenceOutput {
            response,
            usage: Usage::default(),
        })
    }
}

#[cfg(all(test, windows, target_arch = "x86_64"))]
mod tests {
    use super::*;

    #[test]
    fn whisper_slim_requires_the_exact_llama_and_whisper_builds() {
        let root = std::env::temp_dir().join(format!("rune-whisper-pair-{}", std::process::id()));
        let llama = root.join(UNSLOTH_DIRECTORY);
        let whisper = root.join(DIRECTORY);
        std::fs::create_dir_all(&llama).unwrap();
        std::fs::create_dir_all(&whisper).unwrap();
        for file in [
            llama.join("llama-server.exe"),
            llama.join("ggml.dll"),
            whisper.join(SERVER_EXE),
            whisper.join("whisper.dll"),
        ] {
            std::fs::write(file, b"fixture").unwrap();
        }
        let pin = preferred_whisper().unwrap();
        let receipt = |tag: &str| {
            std::fs::write(
                llama.join(".rune-engine.json"),
                serde_json::json!({
                    "engine": UNSLOTH_NAME, "version": tag
                })
                .to_string(),
            )
            .unwrap();
        };
        receipt("different-build");
        assert!(paired_llama(&root).is_none());
        receipt(&pin.llama_tag);
        assert_eq!(paired_llama(&root).unwrap(), llama.canonicalize().unwrap());
        let private = whisper.join(UNSLOTH_DIRECTORY);
        std::fs::rename(&llama, &private).unwrap();
        assert_eq!(
            paired_llama(&root).unwrap(),
            private.canonicalize().unwrap()
        );
        let manifest = |llama_tag: &str| {
            std::fs::write(
                whisper.join("UNSLOTH_WHISPER_PREBUILT_INFO.json"),
                serde_json::json!({
                    "packaging_tag": pin.tag, "requires_llama_tag": llama_tag
                })
                .to_string(),
            )
            .unwrap();
        };
        manifest("different-build");
        assert!(bundled_server(&whisper).is_err());
        std::fs::write(
            whisper.join("UNSLOTH_WHISPER_PREBUILT_INFO.json"),
            r#"{"packaging_tag":"v1.9.5-unsloth.1","requires_llama_tag":"different-build","upstream_tag":"v1.9.5"}"#,
        )
        .unwrap();
        assert_eq!(
            installed_version(&whisper.join(SERVER_EXE)).as_deref(),
            Some("v1.9.5")
        );
        assert!(bundled_server(&whisper).is_err());
        manifest(&pin.llama_tag);
        assert!(bundled_server(&whisper).is_ok());
        std::fs::remove_dir_all(root).unwrap();
    }
}
