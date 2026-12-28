mod decode;
mod execute;
mod metadata;
#[cfg(any(windows, target_os = "linux"))]
mod nlu;
mod preprocess;
mod recipe;
pub(crate) mod runtime;
#[cfg(any(windows, target_os = "linux"))]
mod specialists;
#[cfg(test)]
mod tests;
pub(crate) mod vad;
pub(crate) mod video_matting;
mod worker;

use crate::{config::ModelConfig, inference::types::InferenceTaskRequest};
pub(crate) use preprocess::validate_matting_image;
use runtime::verify_runtime;
use std::{
    error::Error,
    path::{Path, PathBuf},
    sync::Mutex,
};
use worker::ResidentWorker;
pub use worker::{recipe_worker, worker};

pub(crate) const MATTING_SIDE: u32 = 1024;
pub(crate) const MATTING_MAX_EDGE: u32 = 8192;
pub(crate) const MATTING_MAX_PIXELS: u64 = 40_000_000;

const SIDE: u32 = 640;
const POSE_HEIGHT: u32 = 480;
const POSE_ANCHORS: usize = 6300;
const POSE_CHANNELS: usize = 56;
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
enum Profile {
    Detection,
    Pose,
    Segmentation,
    Oriented,
    Semantic,
    Matting,
    AlphaMatting,
    Nlu,
    GliGuard,
    Sam,
    Vad,
    /// Catalog-declared model (`extra.onnx_recipe`), not a reviewed export.
    Recipe,
}
impl Profile {
    fn from_model(path: &Path) -> Result<Self, Box<dyn Error>> {
        metadata::reviewed()
            .profiles_by_hash
            .get(&super::download::file_sha256(path)?)
            .copied()
            .ok_or_else(|| "ONNX model does not match a reviewed model profile".into())
    }
    fn height(self) -> u32 {
        if self == Self::Recipe {
            0
        } else if self.is_matting() {
            MATTING_SIDE
        } else if matches!(self, Self::Pose | Self::Segmentation | Self::Oriented) {
            POSE_HEIGHT
        } else {
            SIDE
        }
    }
    fn output_len(self) -> usize {
        match self {
            Self::Pose => POSE_CHANNELS * POSE_ANCHORS,
            Self::Detection => 300 * 6,
            Self::Segmentation => 116 * POSE_ANCHORS + 32 * 120 * 160,
            Self::Oriented => 20 * POSE_ANCHORS,
            Self::Semantic => (SIDE * SIDE) as usize,
            Self::Matting | Self::AlphaMatting => (MATTING_SIDE * MATTING_SIDE) as usize,
            Self::Sam => 256 * 256,
            Self::GliGuard => metadata::data()
                .gliguard
                .tasks
                .iter()
                .map(|t| t.labels.len())
                .sum(),
            Self::Nlu => metadata::data().nlu_labels.len(),
            Self::Vad => vad::OUTPUT_VALUES,
            Self::Recipe => 0,
        }
    }
    fn is_matting(self) -> bool {
        matches!(self, Self::Matting | Self::AlphaMatting)
    }
}

fn declares_matting(model: &ModelConfig) -> bool {
    model
        .capabilities
        .as_ref()
        .is_some_and(|v| v.iter().any(|c| c.eq_ignore_ascii_case("Portrait Matting")))
}

pub(crate) fn declares_pose(model: &ModelConfig) -> bool {
    model
        .capabilities
        .as_ref()
        .is_some_and(|v| v.iter().any(|c| c.eq_ignore_ascii_case("Pose Estimation")))
}
pub(crate) fn declares_segmentation(model: &ModelConfig) -> bool {
    model.capabilities.as_ref().is_some_and(|v| {
        v.iter()
            .any(|c| c.eq_ignore_ascii_case("Instance Segmentation"))
    })
}
pub(crate) fn declares_oriented(model: &ModelConfig) -> bool {
    model.capabilities.as_ref().is_some_and(|v| {
        v.iter()
            .any(|c| c.eq_ignore_ascii_case("Oriented Bounding Boxes"))
    })
}
fn declares_semantic(model: &ModelConfig) -> bool {
    model.capabilities.as_ref().is_some_and(|v| {
        v.iter()
            .any(|c| c.eq_ignore_ascii_case("Semantic Segmentation"))
    })
}
pub struct OnnxEngine {
    id: String,
    model: PathBuf,
    profile: Profile,
    recipe: Option<recipe::Recipe>,
    dense_face: Option<recipe::DenseFace>,
    score_head: Option<recipe::ScoreHead>,
    #[cfg(any(windows, target_os = "linux"))]
    guard: Option<specialists::Guard>,
    #[cfg(any(windows, target_os = "linux"))]
    nlu_tokenizer: Option<tokenizers::Tokenizer>,
    runtime: PathBuf,
    helper: PathBuf,
    cpu_only: bool,
    cuda_directory: Option<PathBuf>,
    cuda_bundle_invalid: bool,
    worker: Mutex<Option<ResidentWorker>>,
}

impl OnnxEngine {
    pub fn new(model: &ModelConfig) -> Result<Self, Box<dyn Error>> {
        if !super::linux_cpu::SUPPORTED && !cfg!(all(windows, target_arch = "x86_64")) {
            return Err("Unsupported ONNX runtime platform".into());
        }
        let model_path = std::fs::canonicalize(&model.model_path)?;
        let recipe = model
            .onnx_recipe
            .as_ref()
            .map(recipe::Recipe::parse)
            .transpose()?;
        let dense_face = match &recipe {
            Some(recipe) => recipe.load_dense_face(&model_path)?,
            None => None,
        };
        let score_head = match &recipe {
            Some(recipe) => recipe.load_score(&model_path)?,
            None => None,
        };
        let profile = if recipe.is_some() {
            Profile::Recipe
        } else {
            Profile::from_model(&model_path)?
        };
        if profile != Profile::Recipe {
            let declares_vad = model.tasks.iter().any(|task| task == "audio-to-vad");
            if (profile == Profile::Vad) != declares_vad {
                return Err("ONNX model profile conflicts with its voice activity task".into());
            }
            if profile.is_matting() != declares_matting(model) {
                return Err(
                    "ONNX model profile conflicts with its declared portrait matting capability"
                        .into(),
                );
            }
            if (profile == Profile::Pose) != declares_pose(model) {
                return Err(
                    "ONNX model profile conflicts with its declared pose capability".into(),
                );
            }
            if (profile == Profile::Segmentation) != declares_segmentation(model) {
                return Err(
                    "ONNX model profile conflicts with its declared segmentation capability".into(),
                );
            }
            if (profile == Profile::Oriented) != declares_oriented(model) {
                return Err(
                    "ONNX model profile conflicts with its declared oriented-box capability".into(),
                );
            }
            if (profile == Profile::Semantic) != declares_semantic(model) {
                return Err(
                    "ONNX model profile conflicts with its declared semantic segmentation capability"
                        .into(),
                );
            }
        }
        let runtime = match std::env::var_os("ONNX_RUNTIME_LIBRARY_PATH") {
            Some(path) => PathBuf::from(path),
            None => super::download::engine_bin()?
                .join(runtime::directory_name())
                .join(runtime::library_name()?),
        };
        if crate::embedding::root().is_some() && !runtime.is_absolute() {
            return Err("ONNX_RUNTIME_LIBRARY_PATH must be absolute when Infer is embedded".into());
        }
        let runtime = std::fs::canonicalize(runtime).map_err(|_| "ONNX Runtime is missing; set ONNX_RUNTIME_LIBRARY_PATH to the verified runtime DLL")?;
        verify_runtime(&runtime, false)?;
        #[cfg(any(windows, target_os = "linux"))]
        let nlu_tokenizer = (profile == Profile::Nlu)
            .then(|| nlu::load_tokenizer(model))
            .transpose()?;
        let (cuda_directory, cuda_bundle_invalid) = match runtime::managed_gpu_directory(&runtime) {
            Ok(directory) => (directory, false),
            Err(error) => {
                tracing::warn!("ONNX CUDA bundle is unverified; using CPU: {error}");
                (None, true)
            }
        };
        let helper = if crate::embedding::root().is_some() {
            crate::embedding::worker_executable("ONNX_HELPER_PATH")?
        } else {
            std::env::current_exe()?
        };
        if crate::embedding::root().is_none()
            && !helper
                .file_stem()
                .is_some_and(|name| name == "rune-infer-worker" || name == "rune-infer")
        {
            return Err("ONNX inference requires the rune-infer-worker executable".into());
        }
        Ok(Self {
            id: model.id.clone(),

            profile,
            recipe,
            dense_face,
            score_head,
            #[cfg(any(windows, target_os = "linux"))]
            guard: (profile == Profile::GliGuard)
                .then(|| specialists::Guard::load(&model_path))
                .transpose()
                .map_err(|e| e.to_string())?,
            model: model_path,
            #[cfg(any(windows, target_os = "linux"))]
            nlu_tokenizer,
            runtime,
            helper,
            cpu_only: super::linux_cpu::SUPPORTED
                || model.runtime.as_ref().is_some_and(|v| v.gpu_layers == 0),
            cuda_directory,
            cuda_bundle_invalid,
            worker: Mutex::new(None),
        })
    }
}

/// The task of an installable single-picture model: one with a valid `onnx_recipe`, or a
/// reviewed export that the engine recognises by checksum. `None` for every other entry.
pub(crate) fn image_model_task(
    id: &str,
    extra: &serde_json::Map<String, serde_json::Value>,
) -> Option<&'static str> {
    if let Some(recipe) = extra.get("onnx_recipe") {
        return recipe::Recipe::parse(recipe)
            .ok()
            .filter(|recipe| recipe.kind != recipe::Kind::DenseFaceLandmarks)
            .map(|recipe| recipe.task());
    }
    match metadata::data().profile(id)? {
        Profile::Detection | Profile::Pose | Profile::Segmentation | Profile::Oriented => {
            Some("image-to-detection")
        }
        Profile::Semantic => Some("image-to-segmentation"),
        _ => None,
    }
}

/// Name and checksum of the companion file that a score recipe needs.
pub(crate) fn score_companion(
    extra: &serde_json::Map<String, serde_json::Value>,
) -> Option<(String, String)> {
    recipe::Recipe::parse(extra.get("onnx_recipe")?)
        .ok()?
        .score
        .map(|score| (score.weights, score.sha256))
}

pub(crate) fn supports_arcface_alignment(model: &ModelConfig) -> bool {
    model
        .onnx_recipe
        .as_ref()
        .is_some_and(|recipe| recipe["kind"] == "embedding" && recipe["arcface_alignment"] == true)
}

pub(crate) fn requires_face_and_body(model: &ModelConfig) -> bool {
    model
        .onnx_recipe
        .as_ref()
        .and_then(|recipe| recipe["kind"].as_str())
        == Some("age-gender")
}

pub(crate) fn validate_detection_boxes(
    task: &InferenceTaskRequest,
) -> Option<Result<bool, &'static str>> {
    let InferenceTaskRequest::DetectObjects {
        image_bytes,
        face_box,
        body_box,
        ..
    } = task
    else {
        return None;
    };
    Some(match (face_box, body_box) {
        (None, None) => Ok(false),
        (Some(face), Some(body)) => {
            let dimensions = image::ImageReader::new(std::io::Cursor::new(image_bytes))
                .with_guessed_format()
                .ok()
                .and_then(|reader| reader.into_dimensions().ok());
            if dimensions
                .is_some_and(|(width, height)| face.fits(width, height) && body.fits(width, height))
            {
                Ok(true)
            } else {
                Err("face_box and body_box must be nonempty pixel boxes inside the image")
            }
        }
        _ => Err("Send face_box and body_box together"),
    })
}

pub(crate) fn validate_task(task: &InferenceTaskRequest, pose: bool) -> Result<(), &'static str> {
    let InferenceTaskRequest::DetectObjects {
        prompt,
        categories,
        confidence_threshold,
        iou_threshold,
        features,
        ..
    } = task
    else {
        return Ok(());
    };
    if prompt.as_ref().is_some_and(|v| !v.trim().is_empty())
        || categories.as_ref().is_some_and(|v| !v.is_empty())
        || (!pose && iou_threshold.is_some())
        || features
            .iter()
            .any(|v| v != "boxes" && !(pose && v == "keypoints"))
    {
        return Err(if pose {
            "This YOLO26x pose export supports boxes, keypoints, confidence and IoU thresholds only"
        } else {
            "This YOLO26x detection export supports boxes and confidence threshold only; NMS is embedded"
        });
    }
    if confidence_threshold.is_some_and(|v| !v.is_finite() || !(0.0..=1.0).contains(&v)) {
        return Err("confidence_threshold must be between 0 and 1");
    }
    if iou_threshold.is_some_and(|v| !v.is_finite() || !(0.0..=1.0).contains(&v)) {
        return Err("iou_threshold must be between 0 and 1");
    }
    Ok(())
}

pub(crate) fn validate_segmentation_task(task: &InferenceTaskRequest) -> Result<(), &'static str> {
    let InferenceTaskRequest::DetectObjects {
        prompt,
        categories,
        confidence_threshold,
        iou_threshold,
        features,
        ..
    } = task
    else {
        return Ok(());
    };
    if prompt.as_ref().is_some_and(|v| !v.trim().is_empty())
        || categories.as_ref().is_some_and(|v| !v.is_empty())
        || features.iter().any(|v| v != "boxes" && v != "masks")
    {
        return Err(
            "This YOLO26x segmentation export supports boxes, masks, confidence and IoU thresholds only",
        );
    }
    if confidence_threshold.is_some_and(|v| !v.is_finite() || !(0.0..=1.0).contains(&v)) {
        return Err("confidence_threshold must be between 0 and 1");
    }
    if iou_threshold.is_some_and(|v| !v.is_finite() || !(0.0..=1.0).contains(&v)) {
        return Err("iou_threshold must be between 0 and 1");
    }
    Ok(())
}

pub(crate) fn validate_oriented_task(task: &InferenceTaskRequest) -> Result<(), &'static str> {
    let InferenceTaskRequest::DetectObjects {
        prompt,
        categories,
        confidence_threshold,
        iou_threshold,
        features,
        ..
    } = task
    else {
        return Ok(());
    };
    if prompt.as_ref().is_some_and(|v| !v.trim().is_empty())
        || categories.as_ref().is_some_and(|v| !v.is_empty())
        || features
            .iter()
            .any(|v| v != "boxes" && v != "oriented_boxes")
    {
        return Err(
            "This YOLO26x oriented-box export supports boxes, oriented_boxes, confidence and IoU thresholds only",
        );
    }
    if confidence_threshold.is_some_and(|v| !v.is_finite() || !(0.0..=1.0).contains(&v)) {
        return Err("confidence_threshold must be between 0 and 1");
    }
    if iou_threshold.is_some_and(|v| !v.is_finite() || !(0.0..=1.0).contains(&v)) {
        return Err("iou_threshold must be between 0 and 1");
    }
    Ok(())
}
