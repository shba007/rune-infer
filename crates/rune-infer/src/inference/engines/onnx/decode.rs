use super::{MATTING_SIDE, POSE_ANCHORS, POSE_CHANNELS, Profile, SIDE, metadata};
use crate::types::{
    DetectionBboxPixels, DetectionBox, DetectionItem, DetectionOrientedBox, DetectionPoseKeypoint,
};
use std::error::Error;

pub(super) fn matte_pixels(
    values: &[f32],
    w: u32,
    h: u32,
    profile: Profile,
) -> Result<image::GrayImage, Box<dyn Error>> {
    if values.len() != (MATTING_SIDE * MATTING_SIDE) as usize
        || !values.iter().all(|v| v.is_finite())
    {
        return Err("Matting model returned an invalid alpha tensor".into());
    }
    let mut matte = image::GrayImage::new(MATTING_SIDE, MATTING_SIDE);
    let mut max_alpha = 0u8;
    let mut min_alpha = u8::MAX;
    for (pixel, value) in matte.pixels_mut().zip(values) {
        let alpha = if profile == Profile::AlphaMatting {
            (255.0 * value.clamp(0.0, 1.0)).round() as u8
        } else {
            (255.0 / (1.0 + (-value).exp())).round() as u8
        };
        pixel.0[0] = alpha;
        max_alpha = max_alpha.max(alpha);
        min_alpha = min_alpha.min(alpha);
    }
    if profile == Profile::Matting && max_alpha == min_alpha {
        return Err("Matting model produced a uniform alpha matte without a usable subject".into());
    }
    Ok(image::imageops::resize(
        &matte,
        w,
        h,
        image::imageops::FilterType::CatmullRom,
    ))
}

pub(super) fn encode_matte(matte: image::GrayImage) -> Result<String, Box<dyn Error>> {
    use base64::Engine as _;
    let mut png = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageLuma8(matte).write_to(&mut png, image::ImageFormat::Png)?;
    Ok(format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(png.into_inner())
    ))
}

const DETECTION_ROWS: usize = 300;
const DETECTION_FLOOR: f32 = 0.001;
const DETECTION_IOU: f32 = 0.7;

/// Turn a raw `84 x anchors` YOLO output (centre boxes, then 80 class scores) into the
/// `300 x 6` rows (corners, score, class) that exports with built-in selection return.
/// Unused rows stay zero.
#[cfg(any(windows, target_os = "linux", test))]
pub(super) fn select_detections(values: &[f32], anchors: usize) -> Vec<f32> {
    let at = |channel: usize, anchor: usize| values[channel * anchors + anchor];
    let mut candidates: Vec<[f32; 6]> = (0..anchors)
        .filter_map(|anchor| {
            let (class, score) = (0..80)
                .map(|class| (class, at(4 + class, anchor)))
                .max_by(|a, b| a.1.total_cmp(&b.1))?;
            let (cx, cy, w, h) = (at(0, anchor), at(1, anchor), at(2, anchor), at(3, anchor));
            (score >= DETECTION_FLOOR && w > 0.0 && h > 0.0).then_some([
                cx - w / 2.0,
                cy - h / 2.0,
                cx + w / 2.0,
                cy + h / 2.0,
                score,
                class as f32,
            ])
        })
        .collect();
    candidates.sort_by(|a, b| b[4].total_cmp(&a[4]));
    let area = |b: &[f32; 6]| (b[2] - b[0]) * (b[3] - b[1]);
    let mut kept: Vec<[f32; 6]> = Vec::new();
    for a in candidates {
        let repeated = kept.iter().any(|b| {
            let overlap = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0)
                * (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
            a[5] == b[5] && overlap > DETECTION_IOU * (area(&a) + area(b) - overlap)
        });
        if !repeated {
            kept.push(a);
            if kept.len() == DETECTION_ROWS {
                break;
            }
        }
    }
    let mut rows = kept.concat();
    rows.resize(DETECTION_ROWS * 6, 0.0);
    rows
}

pub(super) fn decode_detections(
    values: &[f32],
    w: u32,
    h: u32,
    scale: f32,
    left: u32,
    top: u32,
    threshold: f32,
) -> Result<Vec<DetectionItem>, Box<dyn Error>> {
    if !values.len().is_multiple_of(6) || !values.iter().all(|v| v.is_finite()) {
        return Err("ONNX returned invalid detection values".into());
    }
    let mut data = Vec::new();
    for row in values.as_chunks::<6>().0 {
        let score = row[4];
        if !(0.0..=1.0).contains(&score) {
            return Err("ONNX returned an invalid confidence score".into());
        }
        if score < threshold {
            continue;
        }
        let cls = row[5] as usize;
        if row[5] < 0.0 || row[5].fract() != 0.0 || cls >= metadata::data().coco_labels.len() {
            return Err("ONNX returned an invalid class index".into());
        }
        let x1 = ((row[0] - left as f32) / scale).clamp(0.0, w as f32);
        let y1 = ((row[1] - top as f32) / scale).clamp(0.0, h as f32);
        let x2 = ((row[2] - left as f32) / scale).clamp(0.0, w as f32);
        let y2 = ((row[3] - top as f32) / scale).clamp(0.0, h as f32);
        if x2 <= x1 || y2 <= y1 {
            continue;
        }
        data.push(DetectionItem {
            object: "detection".into(),
            index: data.len(),
            label: metadata::data().coco_labels[cls].into(),
            confidence: score as f64,
            box_: DetectionBox {
                x: ((x1 + x2) / 2.0 / w as f32) as f64,
                y: ((y1 + y2) / 2.0 / h as f32) as f64,
                width: ((x2 - x1) / w as f32) as f64,
                height: ((y2 - y1) / h as f32) as f64,
            },
            bbox_pixels: DetectionBboxPixels {
                x_min: x1.round() as u32,
                y_min: y1.round() as u32,
                x_max: x2.round() as u32,
                y_max: y2.round() as u32,
            },
            oriented_box: None,
            mask: None,
            pose: None,
            attributes: None,
        });
    }
    Ok(data)
}

pub(super) fn decode_pose(
    values: &[f32],
    geometry: (u32, u32, f32, u32, u32),
    threshold: f32,
    iou_threshold: f32,
    include_keypoints: bool,
) -> Result<Vec<DetectionItem>, Box<dyn Error>> {
    if values.len() != POSE_CHANNELS * POSE_ANCHORS || !values.iter().all(|v| v.is_finite()) {
        return Err("ONNX returned invalid pose values".into());
    }
    let (w, h, scale, left, top) = geometry;
    let at = |channel: usize, anchor: usize| values[channel * POSE_ANCHORS + anchor];
    let mut candidates = Vec::new();
    for anchor in 0..POSE_ANCHORS {
        let score = at(4, anchor);
        if !(0.0..=1.0).contains(&score) {
            return Err("ONNX returned an invalid pose confidence".into());
        }
        if score < threshold {
            continue;
        }
        let (cx, cy, bw, bh) = (at(0, anchor), at(1, anchor), at(2, anchor), at(3, anchor));
        if bw <= 0.0 || bh <= 0.0 {
            continue;
        }
        candidates.push((
            anchor,
            score,
            [cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0],
        ));
    }
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut selected: Vec<(usize, f32, [f32; 4])> = Vec::new();
    for candidate in candidates {
        let a = candidate.2;
        let area_a = (a[2] - a[0]) * (a[3] - a[1]);
        if selected.iter().any(|other| {
            let b = other.2;
            let intersection = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0)
                * (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
            let union = area_a + (b[2] - b[0]) * (b[3] - b[1]) - intersection;
            union > 0.0 && intersection / union > iou_threshold
        }) {
            continue;
        }
        selected.push(candidate);
        if selected.len() == 300 {
            break;
        }
    }
    let mut data = Vec::new();
    for (anchor, score, b) in selected {
        let x1 = ((b[0] - left as f32) / scale).clamp(0.0, w as f32);
        let y1 = ((b[1] - top as f32) / scale).clamp(0.0, h as f32);
        let x2 = ((b[2] - left as f32) / scale).clamp(0.0, w as f32);
        let y2 = ((b[3] - top as f32) / scale).clamp(0.0, h as f32);
        if x2 <= x1 || y2 <= y1 {
            continue;
        }
        let pose = if include_keypoints {
            let mut points = Vec::with_capacity(metadata::data().coco_keypoints.len());
            for (index, name) in metadata::data().coco_keypoints.iter().enumerate() {
                let confidence = at(5 + index * 3 + 2, anchor);
                if !(0.0..=1.0).contains(&confidence) {
                    return Err("ONNX returned an invalid keypoint confidence".into());
                }
                let x = ((at(5 + index * 3, anchor) - left as f32) / scale).clamp(0.0, w as f32)
                    / w as f32;
                let y = ((at(5 + index * 3 + 1, anchor) - top as f32) / scale).clamp(0.0, h as f32)
                    / h as f32;
                points.push(DetectionPoseKeypoint {
                    name: (*name).into(),
                    x: x as f64,
                    y: y as f64,
                    confidence: confidence as f64,
                    relative_depth: None,
                });
            }
            Some(points)
        } else {
            None
        };
        data.push(DetectionItem {
            object: "detection".into(),
            index: data.len(),
            label: "person".into(),
            confidence: score as f64,
            box_: DetectionBox {
                x: ((x1 + x2) / 2.0 / w as f32) as f64,
                y: ((y1 + y2) / 2.0 / h as f32) as f64,
                width: ((x2 - x1) / w as f32) as f64,
                height: ((y2 - y1) / h as f32) as f64,
            },
            bbox_pixels: DetectionBboxPixels {
                x_min: x1.round() as u32,
                y_min: y1.round() as u32,
                x_max: x2.round() as u32,
                y_max: y2.round() as u32,
            },
            oriented_box: None,
            mask: None,
            pose,
            attributes: None,
        });
    }
    Ok(data)
}

pub(super) fn decode_segmentation(
    values: &[f32],
    geometry: (u32, u32, f32, u32, u32),
    threshold: f32,
    iou_threshold: f32,
    include_masks: bool,
) -> Result<Vec<DetectionItem>, Box<dyn Error>> {
    use base64::Engine as _;
    let predictions = 116 * POSE_ANCHORS;
    if values.len() != predictions + 32 * 120 * 160 || !values.iter().all(|v| v.is_finite()) {
        return Err("ONNX returned invalid segmentation values".into());
    }
    let (w, h, scale, left, top) = geometry;
    let at = |c: usize, a: usize| values[c * POSE_ANCHORS + a];
    let mut candidates = Vec::new();
    for anchor in 0..POSE_ANCHORS {
        let (class, score) = (0..80)
            .map(|c| (c, at(4 + c, anchor)))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .ok_or("missing classes")?;
        if !(0.0..=1.0).contains(&score) {
            return Err("invalid segmentation confidence".into());
        }
        if score < threshold {
            continue;
        }
        let (cx, cy, bw, bh) = (at(0, anchor), at(1, anchor), at(2, anchor), at(3, anchor));
        if bw > 0.0 && bh > 0.0 {
            candidates.push((
                anchor,
                class,
                score,
                [cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0],
            ));
        }
    }
    candidates.sort_by(|a, b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)));
    let mut selected: Vec<(usize, usize, f32, [f32; 4])> = Vec::new();
    for c in candidates {
        let a = c.3;
        let area = (a[2] - a[0]) * (a[3] - a[1]);
        if selected.iter().any(|o| {
            let b = o.3;
            let i = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0)
                * (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
            let u = area + (b[2] - b[0]) * (b[3] - b[1]) - i;
            c.1 == o.1 && u > 0.0 && i / u > iou_threshold
        }) {
            continue;
        }
        selected.push(c);
        if selected.len() == 300 {
            break;
        }
    }
    if include_masks && (w as u64) * (h as u64) * (selected.len() as u64) > 64_000_000 {
        return Err("segmentation masks exceed the 64-million-pixel response limit".into());
    }
    let mut data = Vec::new();
    for (anchor, class, score, b) in selected {
        let x1 = ((b[0] - left as f32) / scale).clamp(0.0, w as f32);
        let y1 = ((b[1] - top as f32) / scale).clamp(0.0, h as f32);
        let x2 = ((b[2] - left as f32) / scale).clamp(0.0, w as f32);
        let y2 = ((b[3] - top as f32) / scale).clamp(0.0, h as f32);
        if x2 <= x1 || y2 <= y1 {
            continue;
        }
        let mask = if include_masks {
            let mut proto = image::GrayImage::new(160, 120);
            for py in 0..120usize {
                for px in 0..160usize {
                    let fx = (px as f32 + 0.5) * 4.0;
                    let fy = (py as f32 + 0.5) * 4.0;
                    if fx >= b[0] && fx < b[2] && fy >= b[1] && fy < b[3] {
                        let i = py * 160 + px;
                        let sum: f32 = (0..32)
                            .map(|c| at(84 + c, anchor) * values[predictions + c * 120 * 160 + i])
                            .sum();
                        if sum > 0.0 {
                            proto.put_pixel(px as u32, py as u32, image::Luma([255]));
                        }
                    }
                }
            }
            let scaled_w = ((w as f32 * scale).round() as u32).clamp(1, 640);
            let scaled_h = ((h as f32 * scale).round() as u32).clamp(1, 480);
            let full =
                image::imageops::resize(&proto, 640, 480, image::imageops::FilterType::Triangle);
            let crop = image::imageops::crop_imm(&full, left, top, scaled_w, scaled_h).to_image();
            let mut mask =
                image::imageops::resize(&crop, w, h, image::imageops::FilterType::Triangle);
            for p in mask.pixels_mut() {
                p.0[0] = if p.0[0] >= 128 { 255 } else { 0 };
            }
            let mut encoded = std::io::Cursor::new(Vec::new());
            image::DynamicImage::ImageLuma8(mask)
                .write_to(&mut encoded, image::ImageFormat::Png)?;
            Some(format!(
                "data:image/png;base64,{}",
                base64::engine::general_purpose::STANDARD.encode(encoded.into_inner())
            ))
        } else {
            None
        };
        data.push(DetectionItem {
            object: "detection".into(),
            index: data.len(),
            label: metadata::data().coco_labels[class].into(),
            confidence: score as f64,
            box_: DetectionBox {
                x: ((x1 + x2) / 2.0 / w as f32) as f64,
                y: ((y1 + y2) / 2.0 / h as f32) as f64,
                width: ((x2 - x1) / w as f32) as f64,
                height: ((y2 - y1) / h as f32) as f64,
            },
            bbox_pixels: DetectionBboxPixels {
                x_min: x1.round() as u32,
                y_min: y1.round() as u32,
                x_max: x2.round() as u32,
                y_max: y2.round() as u32,
            },
            oriented_box: None,
            mask,
            pose: None,
            attributes: None,
        });
    }
    Ok(data)
}

type OrientedCandidate = (usize, usize, f32, f32, [[f64; 2]; 4]);

pub(super) fn oriented_corners(cx: f64, cy: f64, w: f64, h: f64, angle: f64) -> [[f64; 2]; 4] {
    let (sin, cos) = angle.sin_cos();
    [
        (-w / 2.0, -h / 2.0),
        (w / 2.0, -h / 2.0),
        (w / 2.0, h / 2.0),
        (-w / 2.0, h / 2.0),
    ]
    .map(|(x, y)| [cx + x * cos - y * sin, cy + x * sin + y * cos])
}

pub(super) fn oriented_iou(a: &[[f64; 2]; 4], b: &[[f64; 2]; 4]) -> f64 {
    fn cross(a: [f64; 2], b: [f64; 2], p: [f64; 2]) -> f64 {
        (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
    }
    fn area(p: &[[f64; 2]]) -> f64 {
        if p.len() < 3 {
            return 0.0;
        }
        (0..p.len())
            .map(|i| {
                let a = p[i];
                let b = p[(i + 1) % p.len()];
                a[0] * b[1] - a[1] * b[0]
            })
            .sum::<f64>()
            .abs()
            / 2.0
    }
    let mut polygon = a.to_vec();
    for i in 0..4 {
        if polygon.is_empty() {
            break;
        }
        let start = b[i];
        let end = b[(i + 1) % 4];
        let mut next = Vec::new();
        let mut prev = *polygon.last().unwrap();
        let mut prev_side = cross(start, end, prev);
        for &cur in &polygon {
            let side = cross(start, end, cur);
            if (side >= 0.0) != (prev_side >= 0.0) {
                let t = prev_side / (prev_side - side);
                next.push([
                    prev[0] + t * (cur[0] - prev[0]),
                    prev[1] + t * (cur[1] - prev[1]),
                ]);
            }
            if side >= 0.0 {
                next.push(cur);
            }
            prev = cur;
            prev_side = side;
        }
        polygon = next;
    }
    let intersection = area(&polygon);
    let union = area(a) + area(b) - intersection;
    if union > 0.0 {
        (intersection / union).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

pub(super) fn decode_oriented(
    values: &[f32],
    geometry: (u32, u32, f32, u32, u32),
    threshold: f32,
    iou_threshold: f32,
) -> Result<Vec<DetectionItem>, Box<dyn Error>> {
    const ANCHORS: usize = POSE_ANCHORS;
    if values.len() != 20 * ANCHORS || !values.iter().all(|v| v.is_finite()) {
        return Err("ONNX returned invalid oriented-box values".into());
    }
    let (w, h, scale, left, top) = geometry;
    let at = |c: usize, a: usize| values[c * ANCHORS + a];
    let mut candidates = Vec::new();
    for anchor in 0..ANCHORS {
        let (class, score) = (0..15)
            .map(|c| (c, at(4 + c, anchor)))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .ok_or("missing classes")?;
        if !(0.0..=1.0).contains(&score) {
            return Err("invalid oriented-box confidence".into());
        }
        if score < threshold {
            continue;
        }
        let (cx, cy, bw, bh, angle) = (
            at(0, anchor),
            at(1, anchor),
            at(2, anchor),
            at(3, anchor),
            at(19, anchor),
        );
        if bw <= 0.0 || bh <= 0.0 {
            continue;
        }
        let corners = oriented_corners(cx as f64, cy as f64, bw as f64, bh as f64, angle as f64);
        candidates.push((anchor, class, score, angle, corners));
    }
    candidates.sort_by(|a, b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)));
    let mut selected: Vec<OrientedCandidate> = Vec::new();
    for candidate in candidates {
        if selected
            .iter()
            .any(|o| candidate.1 == o.1 && oriented_iou(&candidate.4, &o.4) > iou_threshold as f64)
        {
            continue;
        }
        selected.push(candidate);
        if selected.len() == 300 {
            break;
        }
    }
    let mut data = Vec::new();
    for (_, class, score, angle, corners) in selected {
        let pixels = corners.map(|p| {
            [
                (p[0] - left as f64) / scale as f64,
                (p[1] - top as f64) / scale as f64,
            ]
        });
        let x1 = pixels
            .iter()
            .map(|p| p[0])
            .fold(f64::INFINITY, f64::min)
            .clamp(0.0, w as f64);
        let y1 = pixels
            .iter()
            .map(|p| p[1])
            .fold(f64::INFINITY, f64::min)
            .clamp(0.0, h as f64);
        let x2 = pixels
            .iter()
            .map(|p| p[0])
            .fold(f64::NEG_INFINITY, f64::max)
            .clamp(0.0, w as f64);
        let y2 = pixels
            .iter()
            .map(|p| p[1])
            .fold(f64::NEG_INFINITY, f64::max)
            .clamp(0.0, h as f64);
        if x2 <= x1 || y2 <= y1 {
            continue;
        }
        data.push(DetectionItem {
            object: "detection".into(),
            index: data.len(),
            label: metadata::data().dota_labels[class].into(),
            confidence: score as f64,
            box_: DetectionBox {
                x: (x1 + x2) / 2.0 / w as f64,
                y: (y1 + y2) / 2.0 / h as f64,
                width: (x2 - x1) / w as f64,
                height: (y2 - y1) / h as f64,
            },
            bbox_pixels: DetectionBboxPixels {
                x_min: x1.round() as u32,
                y_min: y1.round() as u32,
                x_max: x2.round() as u32,
                y_max: y2.round() as u32,
            },
            oriented_box: Some(DetectionOrientedBox {
                corners_pixels: pixels,
                angle_radians: angle as f64,
            }),
            mask: None,
            pose: None,
            attributes: None,
        });
    }
    Ok(data)
}

pub(super) fn decode_semantic(
    values: &[f32],
    geometry: (u32, u32, f32, u32, u32),
) -> Result<(String, Vec<crate::types::SemanticClass>), Box<dyn Error>> {
    use base64::Engine as _;
    if values.len() != (SIDE * SIDE) as usize {
        return Err("ONNX returned invalid semantic map dimensions".into());
    }
    let (w, h, scale, left, top) = geometry;
    let mut map = image::GrayImage::new(SIDE, SIDE);
    for (pixel, value) in map.pixels_mut().zip(values) {
        if !value.is_finite() || *value < 0.0 || *value >= 150.0 || value.fract() != 0.0 {
            return Err("ONNX returned an invalid semantic class ID".into());
        }
        pixel.0[0] = *value as u8;
    }
    let resized_w = ((w as f32 * scale).round() as u32).clamp(1, SIDE);
    let resized_h = ((h as f32 * scale).round() as u32).clamp(1, SIDE);
    let cropped = image::imageops::crop_imm(&map, left, top, resized_w, resized_h).to_image();
    let output = image::imageops::resize(&cropped, w, h, image::imageops::FilterType::Nearest);
    let mut seen = [false; 150];
    for pixel in output.pixels() {
        seen[pixel.0[0] as usize] = true;
    }
    let classes = seen
        .iter()
        .enumerate()
        .filter(|(_, present)| **present)
        .map(|(id, _)| crate::types::SemanticClass {
            id: id as u8,
            label: metadata::data().ade20k_labels[id].into(),
        })
        .collect();
    let mut encoded = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageLuma8(output).write_to(&mut encoded, image::ImageFormat::Png)?;
    Ok((
        format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(encoded.into_inner())
        ),
        classes,
    ))
}

#[cfg(test)]
mod selection_tests {
    #[test]
    fn raw_detections_keep_the_best_box_per_object_and_class() {
        let anchors = 4;
        let mut values = vec![0.0; 84 * anchors];
        // Two overlapping people, one dog in the same place, one person far away.
        for (anchor, (cx, class, score)) in [
            (50.0, 0, 0.8),
            (51.0, 0, 0.9),
            (50.0, 16, 0.7),
            (300.0, 0, 0.6),
        ]
        .into_iter()
        .enumerate()
        {
            for (channel, value) in [cx, 50.0, 40.0, 40.0].into_iter().enumerate() {
                values[channel * anchors + anchor] = value;
            }
            values[(4 + class) * anchors + anchor] = score;
        }
        let rows = super::select_detections(&values, anchors);
        assert_eq!(rows.len(), 300 * 6);
        assert_eq!(rows[..6], [31.0, 30.0, 71.0, 70.0, 0.9, 0.0]);
        assert_eq!((rows[10], rows[11]), (0.7, 16.0));
        assert_eq!((rows[16], rows[17]), (0.6, 0.0));
        assert!(rows[18..].iter().all(|value| *value == 0.0));
        let decoded = super::decode_detections(&rows, 640, 640, 1.0, 0, 0, 0.0).unwrap();
        assert_eq!(decoded.len(), 3);
    }
}
