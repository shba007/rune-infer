#[cfg(any(windows, target_os = "linux"))]
use super::nlu;
use super::{
    MATTING_MAX_EDGE, MATTING_MAX_PIXELS, MATTING_SIDE, OnnxEngine, Profile,
    decode::{
        decode_detections, decode_oriented, decode_pose, decode_segmentation, decode_semantic,
        encode_matte, matte_pixels,
    },
    preprocess::{decode_matting_image, matting_tensor, preprocess},
    recipe, vad, validate_oriented_task, validate_segmentation_task, validate_task, video_matting,
};
use crate::{
    inference::{
        traits::InferenceEngine,
        types::{InferenceOutput, InferenceTaskRequest, InferenceTaskResponse},
    },
    types::{DetectObjectsResponse, DetectObjectsUsage, Usage},
};
use std::error::Error;

impl OnnxEngine {
    fn execute_recipe(
        &self,
        task: &InferenceTaskRequest,
    ) -> Result<InferenceOutput, Box<dyn Error>> {
        use recipe::Kind;
        let recipe = self.recipe.as_ref().ok_or("ONNX recipe missing")?;
        let (image_bytes, allowed): (_, &[Kind]) = match task {
            InferenceTaskRequest::ImageEmbedding {
                image_bytes,
                regions,
                ..
            } => {
                if regions.as_ref().is_some_and(|r| !r.is_empty()) {
                    return Err("This ONNX embedding model does not support regions; crop the image instead".into());
                }
                (image_bytes, &[Kind::Embedding])
            }
            InferenceTaskRequest::ImageClassification { image_bytes, .. } => (
                image_bytes,
                &[
                    Kind::Classification,
                    Kind::HeadPose,
                    Kind::Gaze,
                    Kind::Score,
                ],
            ),
            InferenceTaskRequest::ImageSegmentation { image_bytes, .. } => {
                (image_bytes, &[Kind::SemanticSegmentation])
            }
            InferenceTaskRequest::DetectObjects { image_bytes, .. } => (
                image_bytes,
                &[
                    Kind::FaceDetection,
                    Kind::AgeGender,
                    Kind::DenseFaceLandmarks,
                ],
            ),
            _ => {
                return Err(
                    "ONNX recipe models support image embedding, classification, segmentation and face detection"
                        .into(),
                );
            }
        };
        if !allowed.contains(&recipe.kind) {
            return Err(format!(
                "This ONNX model is declared as {:?}, not for this request",
                recipe.kind
            )
            .into());
        }
        let prepared = match (recipe.kind, task) {
            (
                Kind::Embedding,
                InferenceTaskRequest::ImageEmbedding {
                    face_landmarks: Some(points),
                    ..
                },
            ) => recipe::preprocess_aligned_face(image_bytes, recipe, points)?,
            (
                Kind::AgeGender,
                InferenceTaskRequest::DetectObjects {
                    face_box: Some(face),
                    body_box: Some(body),
                    ..
                },
            ) => recipe::preprocess_face_and_body(image_bytes, recipe, face, body)?,
            (Kind::AgeGender, _) => return Err("MiVOLO requires face_box and body_box".into()),
            _ => recipe::preprocess(image_bytes, recipe)?,
        };
        let (width, height) = (prepared.width, prepared.height);
        let (tensors, provider) = self.infer_recipe(&prepared.bytes)?;
        let response = match task {
            InferenceTaskRequest::ImageEmbedding { .. } => {
                InferenceTaskResponse::ImageEmbedding(crate::types::ImageEmbeddingsResponse {
                    object: "list".into(),
                    data: vec![crate::types::ImageRegionEmbeddingObject {
                        object: "embedding".into(),
                        index: 0,
                        label: None,
                        embedding: recipe::decode_embedding(&tensors, recipe.pooling)?,
                    }],
                    model: self.id.clone(),
                    usage: crate::types::ImageEmbeddingsUsage { total_regions: 1 },
                })
            }
            InferenceTaskRequest::ImageClassification { top_k, .. } => {
                let mut rotation_matrix = None;
                let (heads, measurements) = match recipe.kind {
                    Kind::HeadPose => {
                        let rotation = recipe::head_rotation(&tensors)?;
                        rotation_matrix = Some(rotation);
                        (Vec::new(), recipe::decode_head_pose(&rotation))
                    }
                    Kind::Gaze => (Vec::new(), recipe::decode_gaze(&tensors, recipe)?),
                    Kind::Score => {
                        let head = self.score_head.as_ref().ok_or("Score weights missing")?;
                        (Vec::new(), vec![head.score(&tensors)?])
                    }
                    _ => recipe::decode_classification(&tensors, recipe, top_k.unwrap_or(5))?,
                };
                InferenceTaskResponse::Classification(crate::types::ImageClassificationResponse {
                    model: self.id.clone(),
                    execution_provider: provider.into(),
                    width,
                    height,
                    heads,
                    measurements,
                    rotation_matrix,
                })
            }
            InferenceTaskRequest::DetectObjects {
                confidence_threshold,
                iou_threshold,
                features,
                body_box,
                ..
            } => {
                let threshold = confidence_threshold.unwrap_or(0.5);
                let iou = iou_threshold.unwrap_or(0.4);
                if !(0.0..=1.0).contains(&threshold) || !(0.0..=1.0).contains(&iou) {
                    return Err(
                        "confidence_threshold and iou_threshold must be between 0 and 1".into(),
                    );
                }
                let include_landmarks =
                    features.is_empty() || features.iter().any(|value| value == "keypoints");
                let data = if let Some(dense_face) = &self.dense_face {
                    let prediction = dense_face.decode(
                        &tensors,
                        recipe.input_size,
                        width,
                        height,
                        include_landmarks,
                    )?;
                    if confidence_threshold
                        .is_some_and(|threshold| prediction.confidence < f64::from(threshold))
                    {
                        Vec::new()
                    } else {
                        vec![prediction]
                    }
                } else if recipe.kind == Kind::AgeGender {
                    let body = body_box.as_ref().ok_or("MiVOLO requires body_box")?;
                    let prediction =
                        recipe::decode_age_and_gender(&tensors, recipe, body, width, height)?;
                    if confidence_threshold.is_some()
                        && prediction.confidence < f64::from(threshold)
                    {
                        Vec::new()
                    } else {
                        vec![prediction]
                    }
                } else {
                    recipe::decode_faces(
                        &tensors,
                        recipe,
                        (width, height, prepared.scale),
                        threshold,
                        iou,
                        include_landmarks,
                    )?
                };
                let created = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)?
                    .as_secs();
                let count = data.len();
                InferenceTaskResponse::Detection(DetectObjectsResponse {
                    id: format!("det_{created}"),
                    object: "list".into(),
                    created,
                    model: self.id.clone(),
                    execution_provider: Some(provider.into()),
                    data,
                    usage: DetectObjectsUsage {
                        image_width: width,
                        image_height: height,
                        total_objects: count,
                    },
                })
            }
            _ => {
                let (class_map, classes) =
                    recipe::decode_segmentation(&tensors, recipe, width, height)?;
                InferenceTaskResponse::Segmentation(crate::types::ImageSegmentationResponse {
                    model: self.id.clone(),
                    execution_provider: provider.into(),
                    width,
                    height,
                    class_map,
                    classes,
                })
            }
        };
        Ok(InferenceOutput {
            response,
            usage: Usage::new(0, 0),
        })
    }
}

impl InferenceEngine for OnnxEngine {
    fn id(&self) -> &str {
        &self.id
    }
    fn execute(
        &self,
        task: &InferenceTaskRequest,
        _on_token: Option<&mut dyn FnMut(&str) -> bool>,
    ) -> Result<InferenceOutput, Box<dyn Error>> {
        #[cfg(any(windows, target_os = "linux"))]
        if let Some(guard) = &self.guard {
            return guard.execute(self, task);
        }
        #[cfg(any(windows, target_os = "linux"))]
        if self.profile == Profile::Sam {
            return super::specialists::segment(self, task);
        }
        if self.profile == Profile::Vad {
            return vad::execute(self, task);
        }
        #[cfg(any(windows, target_os = "linux"))]
        if let Some(tokenizer) = &self.nlu_tokenizer {
            return nlu::execute(self, tokenizer, task);
        }
        if self.profile == Profile::Recipe {
            return self.execute_recipe(task);
        }
        if let InferenceTaskRequest::ImageClassification { .. } = task {
            return Err("ONNX model does not support image classification".into());
        }
        if let InferenceTaskRequest::PortraitMatting { image_bytes, .. } = task {
            if !self.profile.is_matting() {
                return Err("ONNX model does not support portrait matting".into());
            }
            let (image, orientation_applied) = decode_matting_image(image_bytes)?;
            let (w, h) = image.dimensions();
            let input = matting_tensor(&image, self.profile);
            let (values, provider) = self.infer_preprocessed(&input)?;
            let alpha_matte = encode_matte(matte_pixels(&values, w, h, self.profile)?)?;
            return Ok(InferenceOutput {
                response: InferenceTaskResponse::PortraitMatting(
                    crate::types::PortraitMattingResponse {
                        model: self.id.clone(),
                        execution_provider: provider.into(),
                        width: w,
                        height: h,
                        exif_orientation_applied: orientation_applied,
                        inference_width: MATTING_SIDE,
                        inference_height: MATTING_SIDE,
                        max_source_edge: MATTING_MAX_EDGE,
                        max_source_pixels: MATTING_MAX_PIXELS,
                        alpha_matte,
                    },
                ),
                usage: Usage::new(0, 0),
            });
        }
        if let InferenceTaskRequest::VideoMatting {
            video_bytes,
            format,
            ..
        } = task
        {
            if self.profile != Profile::AlphaMatting {
                return Err("ONNX model does not support video matting".into());
            }
            let response = video_matting::execute(self, video_bytes, *format)?;
            return Ok(InferenceOutput {
                response: InferenceTaskResponse::VideoMatting(response),
                usage: Usage::new(0, 0),
            });
        }
        if self.profile.is_matting() {
            return Err("Portrait matting model requires a matting request".into());
        }
        if let InferenceTaskRequest::ImageSegmentation { image_bytes, .. } = task {
            if self.profile != Profile::Semantic {
                return Err("ONNX model does not support semantic segmentation".into());
            }
            let (input, w, h, scale, left, top) = preprocess(image_bytes, self.profile)?;
            let (values, provider) = self.infer_preprocessed(&input)?;
            let (class_map, classes) = decode_semantic(&values, (w, h, scale, left, top))?;
            return Ok(InferenceOutput {
                response: InferenceTaskResponse::Segmentation(
                    crate::types::ImageSegmentationResponse {
                        model: self.id.clone(),
                        execution_provider: provider.into(),
                        width: w,
                        height: h,
                        class_map,
                        classes,
                    },
                ),
                usage: Usage::new(0, 0),
            });
        }
        if self.profile == Profile::Semantic {
            return Err("Semantic segmentation model requires a segmentation request".into());
        }
        let InferenceTaskRequest::DetectObjects {
            image_bytes,
            confidence_threshold,
            iou_threshold,
            features,
            ..
        } = task
        else {
            return Err("ONNX engine supports object detection only".into());
        };
        if self.profile == Profile::Oriented {
            validate_oriented_task(task)?;
        } else if self.profile == Profile::Segmentation {
            validate_segmentation_task(task)?;
        } else {
            validate_task(task, self.profile == Profile::Pose)?;
        }
        let threshold = confidence_threshold.unwrap_or(0.25);
        if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
            return Err("confidence_threshold must be between 0 and 1".into());
        }
        let (input, w, h, scale, left, top) = preprocess(image_bytes, self.profile)?;
        let (values, provider) = self.infer_preprocessed(&input)?;
        let data = match self.profile {
            Profile::Detection => decode_detections(&values, w, h, scale, left, top, threshold)?,
            Profile::Pose => decode_pose(
                &values,
                (w, h, scale, left, top),
                threshold,
                iou_threshold.unwrap_or(0.45),
                features.is_empty() || features.iter().any(|v| v == "keypoints"),
            )?,
            Profile::Segmentation => decode_segmentation(
                &values,
                (w, h, scale, left, top),
                threshold,
                iou_threshold.unwrap_or(0.45),
                features.is_empty() || features.iter().any(|v| v == "masks"),
            )?,
            Profile::Oriented => decode_oriented(
                &values,
                (w, h, scale, left, top),
                threshold,
                iou_threshold.unwrap_or(0.45),
            )?,
            Profile::Semantic => {
                return Err("Semantic segmentation model requires a segmentation request".into());
            }
            Profile::Matting
            | Profile::AlphaMatting
            | Profile::Recipe
            | Profile::Sam
            | Profile::GliGuard
            | Profile::Nlu
            | Profile::Vad => {
                unreachable!()
            }
        };
        let created = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_secs();
        let count = data.len();
        Ok(InferenceOutput {
            response: InferenceTaskResponse::Detection(DetectObjectsResponse {
                id: format!("det_{created}"),
                object: "list".into(),
                created,
                model: self.id.clone(),
                execution_provider: Some(provider.into()),
                data,
                usage: DetectObjectsUsage {
                    image_width: w,
                    image_height: h,
                    total_objects: count,
                },
            }),
            usage: Usage::new(0, 0),
        })
    }
}
