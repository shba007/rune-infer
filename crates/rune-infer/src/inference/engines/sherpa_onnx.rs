use super::download;
use crate::config::ModelConfig;
use crate::inference::process::configure_death_signal;
use crate::inference::traits::InferenceEngine;
use crate::inference::types::{InferenceOutput, InferenceTaskRequest, InferenceTaskResponse};
use crate::types::{Usage, WakeWordResponse};
use std::error::Error;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

const SAMPLE_RATE: u32 = 16_000;
const BINARY_NAME: &str = if cfg!(windows) {
    "sherpa-onnx-keyword-spotter.exe"
} else {
    "sherpa-onnx-keyword-spotter"
};
const WIN_X64_ARCHIVE_URL: &str = "https://github.com/k2-fsa/sherpa-onnx/releases/download/v2.0.3/sherpa-onnx-v2.0.3-win-x64-shared-MT-Release.tar.bz2";
const WIN_X64_ARCHIVE_SHA256: &str =
    "1d2414ac8921f718ba3188782f80475f525a3d82eeb59cef75ceb9360fbf8182";
const LINUX_X64_ARCHIVE_URL: &str = "https://github.com/k2-fsa/sherpa-onnx/releases/download/v2.0.3/sherpa-onnx-v2.0.3-linux-x64-shared.tar.bz2";
const LINUX_X64_ARCHIVE_SHA256: &str =
    "615b1bf0140bf09051c15fde6579e48543696352ebd477217d2e69b49d9aec13";
const MACOS_ARCHIVE_URL: &str = "https://github.com/k2-fsa/sherpa-onnx/releases/download/v2.0.3/sherpa-onnx-v2.0.3-osx-universal2-shared.tar.bz2";
const MACOS_ARCHIVE_SHA256: &str =
    "563e084981190996f3f5620000b1c62447182ff01ff39dea1158df9dc4fd229c";

static REQUEST_COUNTER: AtomicU64 = AtomicU64::new(0);

pub(crate) fn validate(
    samples: &[i16],
    sample_rate: u32,
    threshold: Option<f32>,
) -> Result<(), &'static str> {
    if sample_rate != SAMPLE_RATE || samples.is_empty() {
        return Err("Wake word detection requires non-empty mono PCM samples at 16000 Hz");
    }
    if threshold.is_some_and(|value| !(0.0 < value && value <= 1.0)) {
        return Err("Wake word threshold must be greater than zero and at most one");
    }
    Ok(())
}

pub struct SherpaOnnxEngine {
    id: String,
    binary: PathBuf,
    files: KeywordSpottingFiles,
}

struct KeywordSpottingFiles {
    encoder: PathBuf,
    decoder: PathBuf,
    joiner: PathBuf,
    tokens: PathBuf,
    bpe_model: Option<PathBuf>,
}

impl SherpaOnnxEngine {
    pub fn ensure_binary_installed() -> Result<PathBuf, Box<dyn Error>> {
        if let Ok(path) = std::env::var("SHERPA_ONNX_PATH") {
            let p = PathBuf::from(path);
            if p.is_file() {
                return Ok(p);
            }
        }
        let root = crate::engine_inventory::managed_root()?;
        let engines_dir = crate::engine_inventory::bin_dir(&root).join("sherpa-onnx");
        if let Some(found) = download::find_executable_recursive(&engines_dir, BINARY_NAME) {
            return Ok(found);
        }
        let (url, sha256, size, filename) = if cfg!(windows) {
            (
                WIN_X64_ARCHIVE_URL,
                WIN_X64_ARCHIVE_SHA256,
                32_180_449u64,
                "sherpa-onnx-v2.0.3-win-x64-shared-MT-Release.tar.bz2",
            )
        } else if cfg!(target_os = "macos") {
            (
                MACOS_ARCHIVE_URL,
                MACOS_ARCHIVE_SHA256,
                46_933_788u64,
                "sherpa-onnx-v2.0.3-osx-universal2-shared.tar.bz2",
            )
        } else if cfg!(target_os = "linux") {
            (
                LINUX_X64_ARCHIVE_URL,
                LINUX_X64_ARCHIVE_SHA256,
                29_936_514u64,
                "sherpa-onnx-v2.0.3-linux-x64-shared.tar.bz2",
            )
        } else {
            return Err(
                "sherpa-onnx automatic install is only configured for Windows, Linux, and macOS"
                    .into(),
            );
        };
        std::fs::create_dir_all(&engines_dir)?;
        let archive_path = engines_dir.join(filename);
        let client = reqwest::blocking::Client::builder()
            .timeout(Duration::from_secs(300))
            .build()?;
        download::download_verified_sized(
            &client,
            url,
            &archive_path,
            "sherpa-onnx",
            sha256,
            size,
        )?;
        download::extract_archive(&archive_path, &engines_dir, "sherpa-onnx")?;
        let _ = std::fs::remove_file(&archive_path);
        download::find_executable_recursive(&engines_dir, BINARY_NAME).ok_or_else(|| {
            format!(
                "{} not found after extracting sherpa-onnx archive",
                BINARY_NAME
            )
            .into()
        })
    }

    pub fn new(model: &ModelConfig) -> Result<Self, Box<dyn Error>> {
        let model_path = Path::new(&model.model_path);
        let dir = model_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .ok_or("sherpa-onnx model directory missing")?;
        let binary = Self::ensure_binary_installed()?;
        let files = discover_kws_files(dir, model_path)?;
        Ok(Self {
            id: model.id.clone(),
            binary,
            files,
        })
    }
}

fn discover_kws_files(dir: &Path, primary: &Path) -> Result<KeywordSpottingFiles, Box<dyn Error>> {
    let mut encoder = None;
    let mut decoder = None;
    let mut joiner = None;
    let mut tokens = None;
    let mut bpe_model = None;

    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let lower = name.to_ascii_lowercase();
        if lower.starts_with("encoder") && lower.ends_with(".onnx") && encoder.is_none() {
            encoder = Some(path);
        } else if lower.starts_with("decoder") && lower.ends_with(".onnx") && decoder.is_none() {
            decoder = Some(path);
        } else if lower.starts_with("joiner") && lower.ends_with(".onnx") && joiner.is_none() {
            joiner = Some(path);
        } else if lower == "tokens.txt" {
            tokens = Some(path);
        } else if lower == "bpe.model" || lower.ends_with(".model") {
            bpe_model = Some(path);
        }
    }

    let encoder = encoder
        .or_else(|| primary.is_file().then(|| primary.to_path_buf()))
        .ok_or("Missing encoder ONNX file for sherpa-onnx KWS")?;
    let decoder = decoder.ok_or("Missing decoder ONNX file for sherpa-onnx KWS")?;
    let joiner = joiner.ok_or("Missing joiner ONNX file for sherpa-onnx KWS")?;
    let tokens = tokens.ok_or("Missing tokens.txt for sherpa-onnx KWS")?;
    Ok(KeywordSpottingFiles {
        encoder,
        decoder,
        joiner,
        tokens,
        bpe_model,
    })
}

fn encode_wav_i16(samples: &[i16], sample_rate: u32) -> Vec<u8> {
    let data_bytes = (samples.len() * 2) as u32;
    let file_size = 36 + data_bytes;
    let byte_rate = sample_rate * 2;
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&file_size.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes()); // block align
    wav.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for s in samples {
        wav.extend_from_slice(&s.to_le_bytes());
    }
    wav
}

fn parse_kws_output(output: &str) -> Option<String> {
    for line in output.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
            if let Some(kw) = val["keyword"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                return Some(kw.to_string());
            }
        }
        if let Some(rest) = trimmed.strip_prefix("Detected keyword:") {
            let kw = rest.trim();
            if !kw.is_empty() {
                return Some(kw.to_string());
            }
        }
    }
    None
}

impl InferenceEngine for SherpaOnnxEngine {
    fn id(&self) -> &str {
        &self.id
    }

    fn execute(
        &self,
        task: &InferenceTaskRequest,
        _on_token: Option<&mut dyn FnMut(&str) -> bool>,
    ) -> Result<InferenceOutput, Box<dyn Error>> {
        let InferenceTaskRequest::WakeWord {
            samples,
            sample_rate,
            threshold,
            keywords,
        } = task
        else {
            return Err("sherpa-onnx only supports wake word / keyword spotting".into());
        };
        validate(samples, *sample_rate, *threshold)?;

        let id = REQUEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let temp_dir = std::env::temp_dir();
        let wav_path = temp_dir.join(format!("rune-kws-{}-{id}.wav", std::process::id()));
        let kw_path = temp_dir.join(format!("rune-kws-{}-{id}.txt", std::process::id()));

        std::fs::write(&wav_path, encode_wav_i16(samples, *sample_rate))?;
        let kw_lines: Vec<String> = keywords
            .as_ref()
            .filter(|list| !list.is_empty())
            .cloned()
            .unwrap_or_else(|| vec!["hey jarvis".to_string()]);
        std::fs::write(&kw_path, kw_lines.join("\n"))?;

        let mut cmd = Command::new(&self.binary);
        configure_death_signal(&mut cmd);
        if let Some(parent) = self.binary.parent() {
            cmd.current_dir(parent);
        }
        cmd.arg(format!("--tokens={}", self.files.tokens.display()))
            .arg(format!("--encoder={}", self.files.encoder.display()))
            .arg(format!("--decoder={}", self.files.decoder.display()))
            .arg(format!("--joiner={}", self.files.joiner.display()))
            .arg(format!("--keywords-file={}", kw_path.display()));
        if let Some(bpe) = &self.files.bpe_model {
            cmd.arg("--modeling-unit=bpe")
                .arg(format!("--bpe-model={}", bpe.display()));
        }
        if let Some(t) = threshold {
            cmd.arg(format!("--keywords-threshold={t}"));
        }
        cmd.arg(&wav_path);

        let output = cmd.output();
        let _ = std::fs::remove_file(&wav_path);
        let _ = std::fs::remove_file(&kw_path);
        let output = output?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(format!("sherpa-onnx KWS failed: {stderr}").into());
        }

        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        let matched = parse_kws_output(&stdout).or_else(|| parse_kws_output(&stderr));
        let detected = matched.is_some();

        Ok(InferenceOutput {
            response: InferenceTaskResponse::WakeWord(WakeWordResponse {
                model: self.id.clone(),
                score: if detected { 1.0 } else { 0.0 },
                detected,
                keyword: matched,
            }),
            usage: Usage::new(
                (samples.len() / 3200).max(1) as u32,
                if detected { 1 } else { 0 },
            ),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_open_vocabulary_pcm_clips() {
        assert!(validate(&[0i16; 1600], 16_000, Some(0.5)).is_ok());
        assert!(validate(&[], 16_000, None).is_err());
        assert!(validate(&[0i16; 1600], 8_000, None).is_err());
        assert!(validate(&[0i16; 1600], 16_000, Some(0.0)).is_err());
    }

    #[test]
    fn parses_sherpa_json_and_text_keyword_matches() {
        assert_eq!(
            parse_kws_output("{\"keyword\": \"hey rune\", \"timestamps\": []}"),
            Some("hey rune".to_string())
        );
        assert_eq!(
            parse_kws_output("Detected keyword: hey jarvis\n"),
            Some("hey jarvis".to_string())
        );
        assert_eq!(parse_kws_output("{\"keyword\": \"\"}"), None);
    }

    #[test]
    fn encodes_valid_pcm_wav_header() {
        let wav = encode_wav_i16(&[100, -100], 16_000);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(wav.len(), 48);
    }
}
