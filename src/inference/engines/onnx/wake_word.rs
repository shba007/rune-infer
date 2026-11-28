use super::{InferenceOutput, InferenceTaskRequest, InferenceTaskResponse, OnnxEngine, Usage};
use crate::types::WakeWordResponse;
use std::error::Error;

// The reviewed SpeechKit classifier scores one two-second PCM window.
const CLIP_SAMPLES: usize = 2 * super::vad::SAMPLE_RATE;
pub(super) const OUTPUT_VALUES: usize = 1;

pub(crate) fn validate(
    samples: &[i16],
    sample_rate: u32,
    threshold: Option<f32>,
) -> Result<(), &'static str> {
    if sample_rate as usize != super::vad::SAMPLE_RATE || samples.len() != CLIP_SAMPLES {
        return Err("Wake word detection requires exactly 32000 mono PCM samples at 16000 Hz");
    }
    if threshold.is_some_and(|value| !(0.0 < value && value <= 1.0)) {
        return Err("Wake word threshold must be greater than zero and at most one");
    }
    Ok(())
}

pub(super) fn execute(
    engine: &OnnxEngine,
    task: &InferenceTaskRequest,
) -> Result<InferenceOutput, Box<dyn Error>> {
    let InferenceTaskRequest::WakeWord {
        samples,
        sample_rate,
        threshold,
        keywords: _,
    } = task
    else {
        return Err("The classifier only supports wake word detection".into());
    };
    validate(samples, *sample_rate, *threshold)?;
    let request: Vec<u8> = samples
        .iter()
        .flat_map(|sample| sample.to_le_bytes())
        .collect();
    let mut worker = engine
        .worker
        .lock()
        .map_err(|_| "ONNX inference lock poisoned")?;
    let response = engine.run_worker(&mut worker, &request, true)?;
    let score = response[0];
    if !(0.0..=1.0).contains(&score) {
        return Err("Wake word classifier returned an invalid score".into());
    }
    let threshold = threshold.unwrap_or(crate::config::defaults().wake_word_threshold);
    Ok(InferenceOutput {
        response: InferenceTaskResponse::WakeWord(WakeWordResponse {
            model: engine.id.clone(),
            score,
            detected: score >= threshold,
            keyword: None,
        }),
        usage: Usage::default(),
    })
}

// openWakeWord's front end uses channels-last mel windows and a stride of eight frames.
#[cfg(any(windows, test))]
const MEL_BANDS: usize = 32;
#[cfg(any(windows, test))]
const MEL_WINDOW: usize = 76;
#[cfg(any(windows, test))]
const MEL_STRIDE: usize = 8;
#[cfg(any(windows, test))]
const EMBEDDING_COUNT: usize = 16;
#[cfg(windows)]
const EMBEDDING_WIDTH: usize = 96;
#[cfg(windows)]
const MEL_DB_DIVISOR: f32 = 10.0;
#[cfg(windows)]
const MEL_OFFSET: f32 = 2.0;

#[cfg(any(windows, test))]
fn embedding_windows(mel: &[f32]) -> impl Iterator<Item = &[f32]> {
    mel.windows(MEL_WINDOW * MEL_BANDS)
        .step_by(MEL_STRIDE * MEL_BANDS)
        .take(EMBEDDING_COUNT)
}

#[cfg(windows)]
pub(super) fn worker(
    environment: &ort::environment::Environment,
    model: &std::path::Path,
    classifier: &mut ort::session::Session,
    stdin: &mut impl std::io::Read,
    stdout: &mut impl std::io::Write,
) -> anyhow::Result<()> {
    use anyhow::Context;
    use ort::{session::Session, value::Tensor};

    let directory = model
        .parent()
        .context("Wake word bundle directory missing")?;
    let [mel_file, embedding_file] = super::metadata::reviewed()
        .wake_word_frontend
        .as_ref()
        .context("No reviewed openWakeWord front-end configured")?;
    let load = |file: &crate::model_registry::File| -> anyhow::Result<Session> {
        let path = directory.join(&file.filename);
        crate::model_registry::verify_file(&path, file)
            .with_context(|| format!("Invalid wake word front end file {}", file.filename))?;
        Ok(Session::builder(environment)?.commit_from_file(path)?)
    };
    let mut mel_model = load(mel_file)?;
    let mut embedding_model = load(embedding_file)?;
    let mut bytes = vec![0; CLIP_SAMPLES * size_of::<i16>()];
    while stdin.read(&mut bytes[..1])? != 0 {
        stdin.read_exact(&mut bytes[1..])?;
        // The mel ONNX model was exported for PCM-scale floats.
        let audio: Vec<_> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|word| f32::from(i16::from_le_bytes(*word)))
            .collect();
        let mel_output = mel_model.run(ort::inputs![Tensor::from_array((
            [1, CLIP_SAMPLES],
            audio
        ))?])?;
        anyhow::ensure!(mel_output.len() == 1, "Invalid mel output count");
        let (shape, mel) = mel_output[0].try_extract_tensor::<f32>()?;
        anyhow::ensure!(
            matches!(shape.as_ref(), [1, 1, _, bands] if *bands == MEL_BANDS as i64)
                && mel.iter().all(|value| value.is_finite()),
            "Invalid wake word mel output"
        );
        let mut embeddings = Vec::with_capacity(EMBEDDING_COUNT * EMBEDDING_WIDTH);
        for window in embedding_windows(mel) {
            let normalized: Vec<_> = window
                .iter()
                .map(|value| value / MEL_DB_DIVISOR + MEL_OFFSET)
                .collect();
            let output = embedding_model.run(ort::inputs![Tensor::from_array((
                [1, MEL_WINDOW, MEL_BANDS, 1],
                normalized,
            ))?])?;
            anyhow::ensure!(output.len() == 1, "Invalid speech embedding output count");
            let (_, values) = output[0].try_extract_tensor::<f32>()?;
            anyhow::ensure!(
                values.len() == EMBEDDING_WIDTH && values.iter().all(|value| value.is_finite()),
                "Invalid wake word speech embedding"
            );
            embeddings.extend_from_slice(values);
        }
        anyhow::ensure!(
            embeddings.len() == EMBEDDING_COUNT * EMBEDDING_WIDTH,
            "Too few mel frames for the wake word classifier"
        );
        let output = classifier.run(ort::inputs![Tensor::from_array((
            [1, EMBEDDING_COUNT, EMBEDDING_WIDTH],
            embeddings,
        ))?])?;
        anyhow::ensure!(output.len() == 1, "Invalid classifier output count");
        let (shape, score) = output[0].try_extract_tensor::<f32>()?;
        anyhow::ensure!(
            shape.as_ref() == [1, 1],
            "Invalid wake word classifier output"
        );
        stdout.write_all(&score[0].to_le_bytes())?;
        stdout.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assembles_the_classifier_windows_in_chronological_order() {
        let mel: Vec<_> = (0..197 * MEL_BANDS).map(|value| value as f32).collect();
        let windows: Vec<_> = embedding_windows(&mel).collect();
        assert_eq!(windows.len(), EMBEDDING_COUNT);
        assert_eq!(windows[0].len(), MEL_WINDOW * MEL_BANDS);
        assert_eq!(windows[1], &mel[8 * MEL_BANDS..84 * MEL_BANDS]);
        assert_eq!(windows[15], &mel[120 * MEL_BANDS..196 * MEL_BANDS]);
    }
}
