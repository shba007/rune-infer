use super::Tensor;
use crate::types::Measurement;
use serde::Deserialize;
use std::{collections::BTreeMap, error::Error, path::Path};

const MAX_FILE_BYTES: u64 = 64 * 1024 * 1024;

/// Linear layers applied to an image embedding to give one score.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    /// Safetensors file next to the ONNX model, with `<name>.<index>.weight` and `.bias`.
    pub weights: String,
    pub sha256: String,
    /// Name of the reported measurement.
    pub measurement: String,
}

impl Settings {
    pub(super) fn validate(&self) -> Result<(), Box<dyn Error>> {
        if Path::new(&self.weights)
            .file_name()
            .and_then(|name| name.to_str())
            != Some(self.weights.as_str())
            || !self.weights.ends_with(".safetensors")
            || self.weights.contains(['/', '\\', ':'])
        {
            return Err(
                "score.weights must be a safetensors filename next to the ONNX model".into(),
            );
        }
        if self.sha256.len() != 64 || !self.sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err("score.sha256 must be a SHA-256".into());
        }
        if self.measurement.is_empty() {
            return Err("score.measurement must not be empty".into());
        }
        Ok(())
    }
}

struct Layer {
    inputs: usize,
    weights: Vec<f32>,
    bias: Vec<f32>,
}

pub(crate) struct ScoreHead {
    layers: Vec<Layer>,
    measurement: String,
}

#[derive(Deserialize)]
struct Entry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

impl ScoreHead {
    pub(super) fn load(settings: &Settings, model_path: &Path) -> Result<Self, Box<dyn Error>> {
        let path = model_path.with_file_name(&settings.weights);
        let size = std::fs::metadata(&path)
            .map_err(|error| format!("Cannot open score weights {}: {error}", path.display()))?
            .len();
        if size > MAX_FILE_BYTES {
            return Err("Score weights are too large".into());
        }
        let bytes = std::fs::read(&path)?;
        use sha2::{Digest, Sha256};
        if !hex::encode(Sha256::digest(&bytes)).eq_ignore_ascii_case(&settings.sha256) {
            return Err("Score weights do not match their reviewed checksum".into());
        }
        Ok(Self {
            layers: parse_layers(&bytes)?,
            measurement: settings.measurement.clone(),
        })
    }

    /// Scale the embedding to unit length, then apply every layer.
    pub(crate) fn score(&self, tensors: &[Tensor]) -> Result<Measurement, Box<dyn Error>> {
        let mut values = super::decode_embedding(tensors, super::Pooling::All)?;
        for layer in &self.layers {
            if values.len() != layer.inputs {
                return Err("Image embedding does not match the score weights".into());
            }
            values = layer
                .weights
                .chunks_exact(layer.inputs)
                .zip(&layer.bias)
                .map(|(row, bias)| row.iter().zip(&values).map(|(w, v)| w * v).sum::<f32>() + bias)
                .collect();
        }
        match values.as_slice() {
            [score] if score.is_finite() => Ok(Measurement {
                name: self.measurement.clone(),
                value: f64::from(*score),
                unit: "score".into(),
            }),
            _ => Err("Score weights must give one finite value".into()),
        }
    }
}

fn parse_layers(bytes: &[u8]) -> Result<Vec<Layer>, Box<dyn Error>> {
    let invalid = || Box::<dyn Error>::from("Invalid score weights");
    let (length, rest) = bytes.split_first_chunk::<8>().ok_or_else(invalid)?;
    let header = usize::try_from(u64::from_le_bytes(*length))?;
    let (header, data) = rest.split_at_checked(header).ok_or_else(invalid)?;
    let mut header: BTreeMap<String, serde_json::Value> = serde_json::from_slice(header)?;
    header.remove("__metadata__");
    let mut tensors: BTreeMap<(usize, bool), (Vec<usize>, Vec<f32>)> = BTreeMap::new();
    for (name, entry) in header {
        let entry: Entry = serde_json::from_value(entry)?;
        let (layer, part) = name.rsplit_once('.').ok_or_else(invalid)?;
        let index: usize = layer.rsplit('.').next().ok_or_else(invalid)?.parse()?;
        let is_bias = match part {
            "weight" => false,
            "bias" => true,
            _ => return Err(invalid()),
        };
        let [start, end] = entry.data_offsets;
        let raw = data.get(start..end).ok_or_else(invalid)?;
        if entry.dtype != "F32" || raw.len() != entry.shape.iter().product::<usize>() * 4 {
            return Err("Score weights must hold complete F32 tensors".into());
        }
        let values = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect();
        tensors.insert((index, is_bias), (entry.shape, values));
    }
    let mut layers = Vec::new();
    while let Some((&(index, _), _)) = tensors.first_key_value() {
        let (shape, weights) = tensors.remove(&(index, false)).ok_or_else(invalid)?;
        let (_, bias) = tensors.remove(&(index, true)).ok_or_else(invalid)?;
        let [outputs, inputs] = shape[..] else {
            return Err(invalid());
        };
        if inputs == 0 || bias.len() != outputs {
            return Err(invalid());
        }
        layers.push(Layer {
            inputs,
            weights,
            bias,
        });
    }
    if layers.is_empty() {
        return Err(invalid());
    }
    Ok(layers)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(tensors: &[(&str, &[usize], &[f32])]) -> Vec<u8> {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, shape, values) in tensors {
            let start = data.len();
            data.extend(values.iter().flat_map(|v| v.to_le_bytes()));
            header.insert(
                (*name).into(),
                serde_json::json!({"dtype":"F32","shape":shape,"data_offsets":[start,data.len()]}),
            );
        }
        let header = serde_json::to_vec(&header).unwrap();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header);
        bytes.extend(data);
        bytes
    }

    #[test]
    fn layers_run_in_numeric_order_on_a_unit_embedding() {
        let layers = parse_layers(&file(&[
            ("layers.10.weight", &[1, 2], &[1.0, 10.0]),
            ("layers.10.bias", &[1], &[0.5]),
            ("layers.2.weight", &[2, 2], &[1.0, 0.0, 0.0, 2.0]),
            ("layers.2.bias", &[2], &[0.0, 1.0]),
        ]))
        .unwrap();
        let head = ScoreHead {
            layers,
            measurement: "quality".into(),
        };
        let input = Tensor {
            shape: vec![1, 2],
            data: vec![3.0, 4.0],
        };
        // (0.6, 0.8) -> (0.6, 2.6) -> 0.6 + 26 + 0.5
        let result = head.score(&[input]).unwrap();
        assert!((result.value - 27.1).abs() < 1e-5);
        assert_eq!(result.name, "quality");
        let short = Tensor {
            shape: vec![1, 1],
            data: vec![1.0],
        };
        assert!(head.score(&[short]).is_err());
    }

    #[test]
    fn incomplete_weights_are_refused() {
        assert!(parse_layers(b"short").is_err());
        assert!(parse_layers(&file(&[("layers.0.weight", &[1, 1], &[1.0])])).is_err());
        let mut cut = file(&[
            ("layers.0.weight", &[1, 1], &[1.0]),
            ("layers.0.bias", &[1], &[1.0]),
        ]);
        cut.truncate(cut.len() - 1);
        assert!(parse_layers(&cut).is_err());
    }
}
