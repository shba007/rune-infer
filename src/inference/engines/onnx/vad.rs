use super::OnnxEngine;
use crate::types::{VoiceActivityResponse, VoiceActivitySegment};
use crate::{
    inference::types::{InferenceOutput, InferenceTaskRequest, InferenceTaskResponse},
    types::Usage,
};
use std::error::Error;

// Silero's 16 kHz, batch-one ONNX tensor contract.
pub(super) const SAMPLE_RATE: usize = 16_000;
const WINDOW: usize = 512;
const CONTEXT: usize = 64;
const STATE_SHAPE: [usize; 3] = [2, 1, 128];
const STATE_VALUES: usize = STATE_SHAPE[0] * STATE_SHAPE[1] * STATE_SHAPE[2];
const AUDIO_VALUES: usize = CONTEXT + WINDOW;
const INPUT_VALUES: usize = AUDIO_VALUES + STATE_VALUES;
pub(super) const OUTPUT_VALUES: usize = 1 + STATE_VALUES;
const PCM16_SCALE: f32 = -(i16::MIN as f32);

pub(crate) fn validate(
    samples: &[i16],
    sample_rate: u32,
    threshold: Option<f32>,
) -> Result<(), &'static str> {
    let defaults = &crate::config::defaults().voice_activity;
    if sample_rate as usize != SAMPLE_RATE {
        return Err("Voice activity detection requires mono PCM at 16000 Hz");
    }
    if samples.is_empty() || samples.len() > defaults.max_audio_seconds * SAMPLE_RATE {
        return Err("PCM must contain samples and fit within the voice activity duration limit");
    }
    if threshold.is_some_and(|value| !(0.0 < value && value <= 1.0)) {
        return Err("Voice activity threshold must be greater than zero and at most one");
    }
    Ok(())
}

pub(super) fn execute(
    engine: &OnnxEngine,
    task: &InferenceTaskRequest,
) -> Result<InferenceOutput, Box<dyn Error>> {
    let InferenceTaskRequest::VoiceActivity {
        samples,
        sample_rate,
        threshold,
    } = task
    else {
        return Err("Silero VAD only supports voice activity detection".into());
    };
    validate(samples, *sample_rate, *threshold)?;
    let threshold = threshold.unwrap_or(crate::config::defaults().voice_activity.threshold);
    let mut worker = engine
        .worker
        .lock()
        .map_err(|_| "ONNX inference lock poisoned")?;
    let mut input = [0.0; INPUT_VALUES];
    let mut probabilities = Vec::with_capacity(samples.len().div_ceil(WINDOW));
    for chunk in samples.chunks(WINDOW) {
        input[CONTEXT..AUDIO_VALUES].fill(0.0);
        for (value, sample) in input[CONTEXT..AUDIO_VALUES].iter_mut().zip(chunk) {
            *value = f32::from(*sample) / PCM16_SCALE;
        }
        let request: Vec<u8> = input.iter().flat_map(|value| value.to_le_bytes()).collect();
        let reply = engine.run_worker_bytes(&mut worker, &request, true)?;
        let (words, _) = reply.as_chunks::<4>();
        let probability = f32::from_le_bytes(words[0]);
        if !(0.0..=1.0).contains(&probability) {
            return Err("Silero VAD returned an invalid speech probability".into());
        }
        probabilities.push(probability);
        input.copy_within(WINDOW..AUDIO_VALUES, 0);
        for (value, word) in input[AUDIO_VALUES..].iter_mut().zip(&words[1..]) {
            *value = f32::from_le_bytes(*word);
        }
    }
    drop(worker);
    Ok(InferenceOutput {
        response: InferenceTaskResponse::VoiceActivity(VoiceActivityResponse {
            model: engine.id.clone(),
            duration_seconds: seconds(samples.len()),
            segments: speech_segments(&probabilities, samples.len(), threshold),
        }),
        usage: Usage::default(),
    })
}

fn seconds(samples: usize) -> f64 {
    samples as f64 / SAMPLE_RATE as f64
}

fn speech_segments(
    scores: &[f32],
    sample_count: usize,
    threshold: f32,
) -> Vec<VoiceActivitySegment> {
    let defaults = &crate::config::defaults().voice_activity;
    let to_samples = |ms| ms * SAMPLE_RATE / 1000;
    let min_speech = to_samples(defaults.min_speech_ms);
    let min_silence = to_samples(defaults.min_silence_ms);
    let pad = to_samples(defaults.speech_padding_ms);
    let low_threshold = (threshold - defaults.threshold_margin).max(0.0);
    let mut speech_start = None;
    let mut silence_start = None;
    let mut segments = Vec::new();
    let mut push = |start: usize, end: usize| {
        if end - start >= min_speech {
            segments.push(VoiceActivitySegment {
                start_seconds: seconds(start.saturating_sub(pad)),
                end_seconds: seconds((end + pad).min(sample_count)),
            });
        }
    };
    for (frame, &score) in scores.iter().enumerate() {
        let start = frame * WINDOW;
        let end = (start + WINDOW).min(sample_count);
        if score >= threshold {
            speech_start.get_or_insert(start);
            silence_start = None;
        } else if let Some(began) = speech_start
            && score <= low_threshold
        {
            let silent_since = *silence_start.get_or_insert(start);
            if end - silent_since >= min_silence {
                push(began, silent_since);
                speech_start = None;
                silence_start = None;
            }
        }
    }
    if let Some(start) = speech_start {
        push(start, sample_count);
    }
    segments
}

#[cfg(any(windows, target_os = "linux"))]
pub(super) fn worker(
    session: &mut ort::session::Session,
    stdin: &mut impl std::io::Read,
    stdout: &mut impl std::io::Write,
) -> anyhow::Result<()> {
    use ort::value::Tensor;
    let mut bytes = [0; INPUT_VALUES * size_of::<f32>()];
    while stdin.read(&mut bytes[..1])? != 0 {
        stdin.read_exact(&mut bytes[1..])?;
        let values: Vec<_> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        let scalar_shape: [usize; 0] = [];
        let outputs = session.run(ort::inputs![
            "input" => Tensor::from_array(([1, AUDIO_VALUES], values[..AUDIO_VALUES].to_vec()))?,
            "state" => Tensor::from_array((STATE_SHAPE, values[AUDIO_VALUES..].to_vec()))?,
            "sr" => Tensor::from_array((scalar_shape, vec![SAMPLE_RATE as i64]))?,
        ])?;
        anyhow::ensure!(outputs.len() == 2, "Invalid Silero VAD output count");
        let (prob_shape, probability) = outputs[0].try_extract_tensor::<f32>()?;
        let (state_shape, state) = outputs[1].try_extract_tensor::<f32>()?;
        anyhow::ensure!(
            prob_shape.as_ref() == [1, 1]
                && state_shape.as_ref() == STATE_SHAPE.map(|size| size as i64)
                && state.iter().all(|value| value.is_finite()),
            "Invalid Silero VAD output tensors"
        );
        for value in probability.iter().chain(state) {
            stdout.write_all(&value.to_le_bytes())?;
        }
        stdout.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_speech_across_short_gaps_and_bounds_the_final_frame() {
        let scores = [
            &[0.0, 0.9, 0.9, 0.9, 0.0, 0.0, 0.9, 0.9, 0.9, 0.9, 0.9][..],
            &[0.0; 6],
            &[0.9; 9],
        ]
        .concat();
        let sample_count = scores.len() * WINDOW - 150;
        let segments = speech_segments(&scores, sample_count, 0.5);
        assert_eq!(segments.len(), 2);
        assert_eq!(segments[0].start_seconds, 0.002);
        assert_eq!(segments[0].end_seconds, 0.382);
        assert_eq!(segments[1].end_seconds, seconds(sample_count));
        assert!(speech_segments(&[0.0, 0.9, 0.0], 3 * WINDOW, 0.5).is_empty());
    }
}
