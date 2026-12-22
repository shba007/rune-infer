use super::{OnnxEngine, Profile, metadata, preprocess};
use crate::{
    inference::types::{InferenceOutput, InferenceTaskRequest, InferenceTaskResponse},
    types::{
        ImageSegmentationResponse, ModerationResponse, ModerationResult, SemanticClass, Usage,
    },
};
use anyhow::{Context, ensure};
use base64::Engine as _;
use ort::{session::Session, value::Tensor};
use std::{
    error::Error,
    io::{Read, Write},
    path::{Path, PathBuf},
};
use tokenizers::Tokenizer;

pub(super) fn companion(model: &Path, profile: Profile) -> anyhow::Result<PathBuf> {
    let (name, sha) = metadata::reviewed()
        .companions
        .get(&profile)
        .context("Missing reviewed companion")?;
    let path = model.with_file_name(name);
    ensure!(
        super::super::download::file_sha256(&path).map_err(|e| anyhow::anyhow!("{e}"))? == *sha,
        "ONNX companion checksum mismatch"
    );
    Ok(path)
}

pub(super) struct Guard {
    tokenizer: Tokenizer,
    pattern: regex::Regex,
    prefix: Vec<u32>,
    positions: Vec<u32>,
}
fn append(tok: &Tokenizer, ids: &mut Vec<u32>, word: &str) -> anyhow::Result<()> {
    ids.extend(
        tok.encode(word, false)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .get_ids(),
    );
    Ok(())
}
const MAX_IDS: usize = 512;
impl Guard {
    pub(super) fn load(path: &Path) -> anyhow::Result<Self> {
        let tokenizer = Tokenizer::from_file(companion(path, Profile::GliGuard)?)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let config = &metadata::data().gliguard;
        let pattern = regex::RegexBuilder::new(&config.word_pattern)
            .case_insensitive(true)
            .build()?;
        let mut prefix = Vec::new();
        let mut positions = Vec::new();
        for (i, t) in config.tasks.iter().enumerate() {
            if i > 0 {
                append(&tokenizer, &mut prefix, "[SEP_STRUCT]")?;
            }
            for word in ["(", "[P]", &t.name, "("] {
                append(&tokenizer, &mut prefix, word)?;
            }
            for label in &t.labels {
                positions.push(prefix.len() as u32);
                append(&tokenizer, &mut prefix, "[L]")?;
                append(&tokenizer, &mut prefix, label)?;
            }
            for _ in 0..2 {
                append(&tokenizer, &mut prefix, ")")?;
            }
        }
        append(&tokenizer, &mut prefix, "[SEP_TEXT]")?;
        Ok(Self {
            tokenizer,
            pattern,
            prefix,
            positions,
        })
    }
    pub(super) fn execute(
        &self,
        engine: &OnnxEngine,
        task: &InferenceTaskRequest,
    ) -> Result<InferenceOutput, Box<dyn Error>> {
        let InferenceTaskRequest::Moderation { input, .. } = task else {
            return Err("Expected moderation input".into());
        };
        let mut results = Vec::new();
        let mut total = 0;
        for text in input {
            let mut ids = self.prefix.clone();
            for word in self.pattern.find_iter(&text.to_lowercase()) {
                append(&self.tokenizer, &mut ids, word.as_str())?;
                if ids.len() > MAX_IDS {
                    return Err(
                        "GLiGuard input exceeds the 512-token limit including schema".into(),
                    );
                }
            }
            total += ids.len() as u32;
            let bytes = std::iter::once(ids.len() as u32)
                .chain(ids)
                .chain(self.positions.iter().copied())
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>();
            let (values, _) = engine.infer_preprocessed(&bytes)?;
            results.push(scores(&values));
        }
        Ok(InferenceOutput {
            response: InferenceTaskResponse::Moderation(ModerationResponse {
                id: format!("modr-{}", crate::setup::generate_api_key()),
                model: engine.id.clone(),
                results,
            }),
            usage: Usage::new(total, 0),
        })
    }
}

fn scores(mut values: &[f32]) -> ModerationResult {
    let mut result = ModerationResult {
        flagged: false,
        categories: Default::default(),
        category_scores: Default::default(),
    };
    for t in &metadata::data().gliguard.tasks {
        let (logits, rest) = values.split_at(t.labels.len());
        values = rest;
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let sum: f64 = logits.iter().map(|&x| (x as f64 - max).exp()).sum();
        for (label, &value) in t.labels.iter().zip(logits) {
            if t.benign_labels.contains(label) {
                continue;
            }
            let score = if t.activation == "softmax" {
                (value as f64 - max).exp() / sum
            } else {
                1. / (1. + (-f64::from(value)).exp())
            };
            let key = match label.as_str() {
                "sexual_content" => "sexual",
                "hate_and_discrimination" => "hate",
                "self_harm_and_suicide" => "self-harm",
                "violence_and_weapons" => "violence",
                other => other,
            };
            let hit = score >= t.threshold;
            result.flagged |= hit;
            result.categories.insert(key.to_owned(), hit);
            result.category_scores.insert(key.to_owned(), score);
        }
    }
    result
}

pub(super) fn guard_worker(
    session: &mut Session,
    input: &mut impl Read,
    out: &mut impl Write,
) -> anyhow::Result<()> {
    let labels = Profile::GliGuard.output_len();
    loop {
        let mut len = [0; 4];
        if input.read(&mut len[..1])? == 0 {
            return Ok(());
        }
        input.read_exact(&mut len[1..])?;
        let count = u32::from_le_bytes(len) as usize;
        ensure!((1..=MAX_IDS).contains(&count), "Invalid token count");
        let mut bytes = vec![0; (count + labels) * 4];
        input.read_exact(&mut bytes)?;
        let mut ids: Vec<i64> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&x| u32::from_le_bytes(x) as i64)
            .collect();
        let positions = ids.split_off(count);
        let outputs=session.run(ort::inputs!["input_ids"=>Tensor::from_array(([1,count],ids))?,"attention_mask"=>Tensor::from_array(([1,count],vec![1i64;count]))?,"label_positions"=>Tensor::from_array(([labels],positions))?])?;
        let (_, logits) = outputs["logits"].try_extract_tensor::<f32>()?;
        ensure!(logits.len() == labels, "Unexpected GLiGuard shape");
        for x in logits {
            out.write_all(&x.to_le_bytes())?;
        }
        out.flush()?;
    }
}

const SIDE: usize = 1024;
const MASK: usize = 256;
pub(super) fn segment(
    engine: &OnnxEngine,
    task: &InferenceTaskRequest,
) -> Result<InferenceOutput, Box<dyn Error>> {
    let InferenceTaskRequest::ImageSegmentation {
        image_bytes,
        prompt: Some(prompt),
        ..
    } = task
    else {
        return Err("SAM requires a point or box".into());
    };
    preprocess::validate_matting_image(image_bytes)?;
    let image = image::load_from_memory(image_bytes)?.to_rgb8();
    let (width, height) = image.dimensions();
    let mut bytes = preprocess::matting_tensor(&image, Profile::Sam);
    let mut coords = *prompt;
    for xy in coords[..4].as_chunks_mut::<2>().0 {
        xy[0] *= SIDE as f32 / width as f32;
        xy[1] *= SIDE as f32 / height as f32;
    }
    bytes.extend(coords.into_iter().flat_map(f32::to_le_bytes));
    let (logits, provider) = engine.infer_preprocessed(&bytes)?;
    let mask =
        image::ImageBuffer::<image::Luma<f32>, _>::from_raw(MASK as u32, MASK as u32, logits)
            .ok_or("Invalid mask size")?;
    let resized =
        image::imageops::resize(&mask, width, height, image::imageops::FilterType::Triangle);
    let pixels = resized
        .into_raw()
        .into_iter()
        .map(|x| u8::from(x > 0.))
        .collect();
    let map =
        image::GrayImage::from_raw(width, height, pixels).ok_or("Invalid image dimensions")?;
    let mut png = std::io::Cursor::new(Vec::new());
    map.write_to(&mut png, image::ImageFormat::Png)?;
    Ok(InferenceOutput {
        response: InferenceTaskResponse::Segmentation(ImageSegmentationResponse {
            model: engine.id.clone(),
            execution_provider: provider.into(),
            width,
            height,
            class_map: format!(
                "data:image/png;base64,{}",
                base64::engine::general_purpose::STANDARD.encode(png.into_inner())
            ),
            classes: vec![
                SemanticClass {
                    id: 0,
                    label: "background".into(),
                },
                SemanticClass {
                    id: 1,
                    label: "foreground".into(),
                },
            ],
        }),
        usage: Usage::new(0, 0),
    })
}

pub(super) fn sam_worker(
    encoder: &mut Session,
    decoder: &mut Session,
    input: &mut impl Read,
    out: &mut impl Write,
) -> anyhow::Result<()> {
    let mut bytes = vec![0; (3 * SIDE * SIDE + 6) * 4];
    while input.read(&mut bytes[..1])? != 0 {
        input.read_exact(&mut bytes[1..])?;
        let mut pixels: Vec<_> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&x| f32::from_le_bytes(x))
            .collect();
        let prompt = pixels.split_off(3 * SIDE * SIDE);
        let features = encoder.run(ort::inputs![Tensor::from_array((
            [1, 3, SIDE, SIDE],
            pixels
        ))?])?;
        let outputs = decoder.run(ort::inputs![
        "image_embed"=>&features["image_embed"],
        "high_res_feats_0"=>&features["high_res_feats_0"],
        "high_res_feats_1"=>&features["high_res_feats_1"],
        "point_coords"=>Tensor::from_array(([1,2,2],prompt[..4].to_vec()))?,
        "point_labels"=>Tensor::from_array(([1,2],prompt[4..].to_vec()))?,
        "mask_input"=>Tensor::from_array(([1,1,MASK,MASK],vec![0f32;MASK*MASK]))?,
        "has_mask_input"=>Tensor::from_array(([1],vec![0f32]))?
        ])?;
        let (_, scores) = outputs["iou_predictions"].try_extract_tensor::<f32>()?;
        let (shape, masks) = outputs["masks"].try_extract_tensor::<f32>()?;
        ensure!(
            shape.as_ref() == [1, 3, 256, 256]
                && scores.len() == 3
                && scores.iter().all(|x| x.is_finite()),
            "Unexpected SAM mask shape"
        );
        let (best, _) = scores
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .context("Missing SAM scores")?;
        let data = masks[best * MASK * MASK..][..MASK * MASK]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        out.write_all(&data)?;
        out.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn moderation_preserves_native_scores_and_excludes_benign_labels() {
        let mut logits = vec![-20.; Profile::GliGuard.output_len()];
        logits[0] = 20.;
        let safe = scores(&logits);
        assert!(!safe.flagged);
        assert!(!safe.categories.contains_key("benign"));
        assert!(!safe.categories.contains_key("sexual/minors"));
        logits[2] = 1.;
        let flagged = scores(&logits);
        assert!(flagged.flagged && flagged.categories["violence"]);
        assert!(!flagged.categories["unsafe"]);
        assert!((flagged.category_scores["violence"] - 0.73105858).abs() < 1e-6);
    }
}
