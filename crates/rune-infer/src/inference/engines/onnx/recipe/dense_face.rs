use super::Tensor;
use crate::types::{DetectionBboxPixels, DetectionBox, DetectionItem, DetectionPoseKeypoint};
use ndarray::Array2;
use ndarray_npy::NpzReader;
use serde::Deserialize;
use std::{error::Error, fs::File, path::Path};

const FLAME_VERTEX_COUNT: usize = 5023;
const LOG_VARIANCE_BOUNDS: [f32; 2] = [-8.0, 3.0];

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    uv_asset: String,
    coordinate_scale: f32,
    depth_scale: f32,
}

impl Settings {
    pub(super) fn validate(&self) -> Result<(), Box<dyn Error>> {
        let name = Path::new(&self.uv_asset);
        if name.file_name().and_then(|value| value.to_str()) != Some(self.uv_asset.as_str())
            || !self.uv_asset.ends_with(".npz")
            || self.uv_asset.contains(['/', '\\', ':'])
        {
            return Err(
                "dense_face.uv_asset must be an NPZ filename next to the ONNX model".into(),
            );
        }
        if [self.coordinate_scale, self.depth_scale]
            .iter()
            .any(|scale| !scale.is_finite() || *scale <= 0.0)
        {
            return Err(
                "Dense face coordinate and depth scales must be positive and finite".into(),
            );
        }
        Ok(())
    }
}

pub(crate) struct DenseFace {
    uv: Array2<f32>,
    settings: Settings,
}

impl DenseFace {
    pub(super) fn load(settings: &Settings, model_path: &Path) -> Result<Self, Box<dyn Error>> {
        let path = model_path.with_file_name(&settings.uv_asset);
        let mut archive = NpzReader::new(File::open(&path).map_err(|error| {
            format!(
                "Cannot open dense face UV asset {}: {error}",
                path.display()
            )
        })?)?;
        let uv: Array2<f32> = archive.by_name("vertex_uvs")?;
        if uv.dim() != (FLAME_VERTEX_COUNT, 2)
            || uv.iter().any(|value| !(0.0..=1.0).contains(value))
        {
            return Err("Dense face UV asset must hold 5023 pairs of unit coordinates".into());
        }
        Ok(Self {
            uv,
            settings: settings.clone(),
        })
    }

    pub(crate) fn decode(
        &self,
        tensors: &[Tensor],
        input_size: [u32; 2],
        width: u32,
        height: u32,
        include_landmarks: bool,
    ) -> Result<DetectionItem, Box<dyn Error>> {
        let [coordinates, coordinate_variance, depth, depth_variance] = tensors else {
            return Err("Dense face predictor must return four UV maps".into());
        };
        let [map_width, map_height] = input_size.map(|value| value as usize);
        let plane_size = map_width * map_height;
        for (tensor, channels) in [
            (coordinates, 2),
            (coordinate_variance, 1),
            (depth, 1),
            (depth_variance, 1),
        ] {
            if tensor.shape != [1, channels, map_height, map_width]
                || tensor.data.len() != channels * plane_size
            {
                return Err(
                    "Dense face predictor returned a UV map with unexpected dimensions".into(),
                );
            }
        }
        let (xs, ys) = coordinates.data.split_at(plane_size);
        let [min_log_variance, max_log_variance] = LOG_VARIANCE_BOUNDS;
        let mut pose = include_landmarks.then(|| Vec::with_capacity(self.uv.nrows()));
        let mut confidence_sum = 0.0;
        for (index, uv) in self.uv.rows().into_iter().enumerate() {
            let log_variance = bilinear(
                &coordinate_variance.data,
                map_width,
                map_height,
                uv[0],
                uv[1],
                |value| value.clamp(min_log_variance, max_log_variance),
            );
            // The uncertainty head predicts log variance. This maps inverse
            // variance monotonically to the API's [0, 1] confidence range.
            let confidence = 1.0 / (1.0 + f64::from(log_variance).exp());
            confidence_sum += confidence;
            if let Some(points) = &mut pose {
                let to_coordinate = |value| value / self.settings.coordinate_scale * 0.5 + 0.5;
                let x = bilinear(xs, map_width, map_height, uv[0], uv[1], to_coordinate);
                let y = bilinear(ys, map_width, map_height, uv[0], uv[1], to_coordinate);
                let relative_depth =
                    bilinear(&depth.data, map_width, map_height, uv[0], uv[1], |value| {
                        value / self.settings.depth_scale
                    });
                if ![x, y, relative_depth].iter().all(|value| value.is_finite()) {
                    return Err("Dense face predictor returned a non-finite observation".into());
                }
                points.push(DetectionPoseKeypoint {
                    name: format!("flame_{index}"),
                    x: f64::from(x),
                    y: f64::from(y),
                    confidence,
                    relative_depth: Some(f64::from(relative_depth)),
                });
            }
        }
        Ok(DetectionItem {
            object: "detection".into(),
            index: 0,
            label: "face".into(),
            confidence: confidence_sum / self.uv.nrows() as f64,
            box_: DetectionBox {
                x: 0.5,
                y: 0.5,
                width: 1.0,
                height: 1.0,
            },
            bbox_pixels: DetectionBboxPixels {
                x_min: 0,
                y_min: 0,
                x_max: width,
                y_max: height,
            },
            oriented_box: None,
            mask: None,
            pose,
            attributes: None,
        })
    }
}

fn bilinear(
    plane: &[f32],
    width: usize,
    height: usize,
    u: f32,
    v: f32,
    transform: impl Fn(f32) -> f32,
) -> f32 {
    // UVs are in [0, 1]. Match grid_sample with align_corners=false and zero padding.
    let x = u * width as f32 - 0.5;
    let y = v * height as f32 - 0.5;
    let left = x.floor() as isize;
    let top = y.floor() as isize;
    let dx = x - left as f32;
    let dy = y - top as f32;
    let pixel = |x: isize, y: isize| {
        if (0..width as isize).contains(&x) && (0..height as isize).contains(&y) {
            transform(plane[y as usize * width + x as usize])
        } else {
            0.0
        }
    };
    pixel(left, top) * (1.0 - dx) * (1.0 - dy)
        + pixel(left + 1, top) * dx * (1.0 - dy)
        + pixel(left, top + 1) * (1.0 - dx) * dy
        + pixel(left + 1, top + 1) * dx * dy
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samples_flame_uvs_and_exposes_relative_depth() {
        let mut uv = Array2::from_elem((FLAME_VERTEX_COUNT, 2), 0.5);
        uv.row_mut(0).fill(0.0);
        let decoder = DenseFace {
            uv,
            settings: Settings {
                uv_asset: String::new(),
                coordinate_scale: 2.0,
                depth_scale: 8.0,
            },
        };
        let map = |channels, data| Tensor {
            shape: vec![1, channels, 2, 2],
            data,
        };
        let mut tensors = [
            map(2, [vec![0.0; 4], vec![1.0; 4]].concat()),
            map(1, vec![0.0; 4]),
            map(1, vec![2.0; 4]),
            map(1, vec![0.0; 4]),
        ];
        let detection = decoder.decode(&tensors, [2, 2], 32, 32, true).unwrap();
        let points = detection.pose.unwrap();
        assert_eq!(points.len(), FLAME_VERTEX_COUNT);
        assert_eq!(points[0].name, "flame_0");
        assert_eq!((points[0].x, points[0].y), (0.125, 0.1875));
        assert_eq!(points[0].relative_depth, Some(0.0625));
        assert_eq!((points[1].x, points[1].y), (0.5, 0.75));
        assert_eq!(points[1].relative_depth, Some(0.25));
        tensors[3].shape.swap(0, 2);
        assert!(decoder.decode(&tensors, [2, 2], 32, 32, true).is_err());
    }
}
