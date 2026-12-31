//! Underdog Woof text-to-speech through the `woof-rs` program, which reads the published weights.
//! Set the program up yourself in `bin/woof/` or through `WOOF_PATH`.
use super::download;
use crate::config::{EngineKind, ModelConfig};
use crate::inference::process::configure_death_signal;
use crate::inference::traits::InferenceEngine;
use crate::inference::types::{InferenceOutput, InferenceTaskRequest, InferenceTaskResponse};
use crate::types::Usage;
use std::error::Error;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

pub(crate) const NAME: &str = EngineKind::Woof.as_str();
pub(crate) const EXECUTABLE: &str = "woof-rs";
pub(crate) const PATH_VAR: &str = "WOOF_PATH";
pub(crate) const MANUAL_SETUP: &str =
    "Put the woof-rs program in the engine folder under woof, or set WOOF_PATH";
const DEFAULT_VOICE: &str = "juno";

/// Removes the generated file however the request ends.
struct TemporaryWav(PathBuf);

impl TemporaryWav {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Self(std::env::temp_dir().join(format!(
            "rune_woof_{}_{}.wav",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        )))
    }
}

impl Drop for TemporaryWav {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

pub struct WoofEngine {
    id: String,
    binary: PathBuf,
    model_path: PathBuf,
}

impl WoofEngine {
    pub fn new(model: &ModelConfig) -> Result<Self, Box<dyn Error>> {
        let model_path = std::path::absolute(&model.model_path)?;
        if !model_path.is_file() {
            return Err(format!("Woof weights not found at {}", model_path.display()).into());
        }
        Ok(Self {
            id: model.id.clone(),
            binary: binary()?,
            model_path,
        })
    }
}

pub(crate) fn binary() -> Result<PathBuf, Box<dyn Error>> {
    let filename = format!("{EXECUTABLE}{}", std::env::consts::EXE_SUFFIX);
    let path = match std::env::var_os(PATH_VAR) {
        Some(path) => Some(PathBuf::from(path)).filter(|path| path.is_absolute()),
        None => download::find_executable_recursive(&download::engine_bin()?.join(NAME), &filename),
    };
    path.filter(|path| path.is_file())
        .ok_or_else(|| MANUAL_SETUP.into())
}

/// The voice to speak with, or why the request cannot be met.
fn voice(task: &InferenceTaskRequest) -> Result<&'static str, &'static str> {
    let InferenceTaskRequest::AudioSpeech {
        input,
        voice,
        response_format,
        speed,
    } = task
    else {
        return Err("Woof only supports speech generation");
    };
    if input.trim().is_empty() {
        return Err("Speech input must not be empty");
    }
    if !matches!(response_format.as_deref(), None | Some("wav")) {
        return Err("Woof speech currently supports WAV only");
    }
    if speed.is_some_and(|speed| speed != 1.0) {
        return Err("Woof speech currently supports normal speed (1.0) only");
    }
    match voice.as_deref() {
        None | Some("default" | DEFAULT_VOICE) => Ok(DEFAULT_VOICE),
        Some("mira") => Ok("mira"),
        Some(_) => Err("Woof speech supports the juno and mira voices only"),
    }
}

pub(crate) fn validate_task(task: &InferenceTaskRequest) -> Result<(), &'static str> {
    voice(task).map(|_| ())
}

impl InferenceEngine for WoofEngine {
    fn id(&self) -> &str {
        &self.id
    }

    fn execute(
        &self,
        task: &InferenceTaskRequest,
        _on_token: Option<&mut dyn FnMut(&str) -> bool>,
    ) -> Result<InferenceOutput, Box<dyn Error>> {
        let voice = voice(task)?;
        let InferenceTaskRequest::AudioSpeech { input, .. } = task else {
            return Err("Woof only supports speech generation".into());
        };
        let wav = TemporaryWav::new();
        let mut command = Command::new(&self.binary);
        crate::embedding::configure_child(&mut command, &self.binary);
        configure_death_signal(&mut command);
        // The text goes through standard input, so it can never be read as an option.
        let mut child = command
            .arg("--offline")
            .arg("--model")
            .arg(&self.model_path)
            .args(["--voice", voice, "--out"])
            .arg(&wav.0)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|error| format!("Woof could not start: {error}"))?;
        crate::inference::process::attach_to_supervisor(&child);
        let written = child
            .stdin
            .take()
            .map(|mut stdin| stdin.write_all(input.as_bytes()));
        let output = child.wait_with_output()?;
        if !output.status.success() {
            let detail = String::from_utf8_lossy(&output.stderr);
            let detail = detail.lines().last().unwrap_or_default();
            return Err(format!("Woof failed ({}): {detail}", output.status).into());
        }
        if let Some(Err(error)) = written {
            return Err(format!("Woof did not read the text: {error}").into());
        }
        Ok(InferenceOutput {
            response: InferenceTaskResponse::Audio(super::audio::nonempty_wav(std::fs::read(
                &wav.0,
            )?)?),
            usage: Usage::default(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn speech(
        voice: Option<&str>,
        format: Option<&str>,
        speed: Option<f32>,
    ) -> InferenceTaskRequest {
        InferenceTaskRequest::AudioSpeech {
            input: "Hello".into(),
            voice: voice.map(str::to_owned),
            response_format: format.map(str::to_owned),
            speed,
        }
    }

    #[test]
    fn only_the_published_voices_and_plain_wav_are_accepted() {
        assert_eq!(voice(&speech(None, None, None)), Ok("juno"));
        assert_eq!(
            voice(&speech(Some("default"), Some("wav"), Some(1.0))),
            Ok("juno")
        );
        assert_eq!(voice(&speech(Some("mira"), None, None)), Ok("mira"));
        for refused in [
            speech(Some("alloy"), None, None),
            speech(None, Some("mp3"), None),
            speech(None, None, Some(1.5)),
        ] {
            assert!(validate_task(&refused).is_err());
        }
    }
}
