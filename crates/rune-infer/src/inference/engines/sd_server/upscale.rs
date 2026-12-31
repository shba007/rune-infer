use super::{
    Command, Error, ImageData, InferenceEngine, InferenceOutput, InferenceTaskRequest,
    InferenceTaskResponse, ModelConfig, Mutex, PathBuf, Usage,
};
use crate::types::{ImageUpscaleResponse, ImageUpscaleUsage};
use base64::{Engine, engine::general_purpose::STANDARD};
use std::{
    fs,
    time::{SystemTime, UNIX_EPOCH},
};

pub(crate) struct Upscaler {
    id: String,
    binary: PathBuf,
    script: String,
    lock: Mutex<()>,
}

struct Workspace(PathBuf);
impl Drop for Workspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn quoted_path(path: &str) -> Result<String, Box<dyn Error>> {
    let file = fs::canonicalize(path)?;
    let value = file.to_str().ok_or("Non-UTF8 weight path")?;
    Ok(serde_json::to_string(
        &value.trim_start_matches(r"\\?\").replace('\\', "/"),
    )?)
}

impl Upscaler {
    pub(crate) fn binary() -> Result<PathBuf, Box<dyn Error>> {
        let name = if cfg!(windows) {
            "sd-cli.exe"
        } else {
            "sd-cli"
        };
        if let Some(path) = std::env::var_os("SD_CLI_PATH").map(PathBuf::from) {
            if path.is_absolute() && path.is_file() && crate::engine_inventory::supports_dgl(&path)
            {
                return Ok(path);
            }
            return Err(
                "SD_CLI_PATH must point to an absolute, runnable sd-cli with DGL support".into(),
            );
        }
        let root = crate::inference::engines::download::engine_bin()?;
        let sibling = std::env::var_os("SD_SERVER_PATH")
            .map(|server| PathBuf::from(server).with_file_name(name));
        let managed = ["sd-cli", "sd-server", super::unsloth::NAME]
            .into_iter()
            .filter_map(|dir| {
                crate::inference::engines::download::find_executable_recursive(
                    &root.join(dir),
                    name,
                )
            });
        sibling
            .into_iter()
            .chain(managed)
            .find(|path| {
                path.is_absolute() && path.is_file() && crate::engine_inventory::supports_dgl(path)
            })
            .ok_or_else(|| {
                "Install standard sd-cpp with DGL support or set SD_CLI_PATH to a compatible sd-cli"
                    .into()
            })
    }
    pub(crate) fn new(model: &ModelConfig) -> Result<Self, Box<dyn Error>> {
        let binary = Self::binary()?;
        let script = include_str!("kandinsky.dgl")
            .replace("__DIT__", &quoted_path(&model.model_path)?)
            .replace(
                "__VAE__",
                &quoted_path(model.vae_path.as_deref().ok_or("Missing Kandinsky VAE")?)?,
            );
        Ok(Self {
            id: model.id.clone(),
            binary,
            script,
            lock: Mutex::new(()),
        })
    }
}
pub(crate) fn dimensions(w: u32, h: u32, scale: u32) -> Result<(u32, u32), &'static str> {
    if !matches!(scale, 2 | 4) || w == 0 || h == 0 || w > 8192 / scale || h > 8192 / scale {
        return Err("Expected 2x or 4x upscale to at most 8192 pixels per side");
    }
    Ok((w * scale, h * scale))
}
impl InferenceEngine for Upscaler {
    fn id(&self) -> &str {
        &self.id
    }
    fn execute(
        &self,
        task: &InferenceTaskRequest,
        _on_token: Option<&mut dyn FnMut(&str) -> bool>,
    ) -> Result<InferenceOutput, Box<dyn Error>> {
        let InferenceTaskRequest::ImageUpscale {
            image_bytes, scale, ..
        } = task
        else {
            return Err("Expected image upscale".into());
        };
        let _guard = self.lock.lock().map_err(|_| "Upscaler lock poisoned")?;
        let image = image::load_from_memory(image_bytes)?;
        let (input_width, input_height) = (image.width(), image.height());
        let (output_width, output_height) = dimensions(input_width, input_height, *scale)?;
        let now = SystemTime::now().duration_since(UNIX_EPOCH)?;
        let dir = std::env::temp_dir().join(format!(
            "rune-upscale-{}-{}",
            std::process::id(),
            now.as_nanos()
        ));
        let builder = &mut fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        builder.create(&dir)?;
        let workspace = Workspace(dir);
        let dir = &workspace.0;
        image.save(dir.join("input.png"))?;
        fs::write(
            dir.join("upscale.dgl"),
            self.script
                .replace("__FOUR__", if *scale == 4 { "true" } else { "false" }),
        )?;
        let mut cmd = Command::new(&self.binary);
        crate::inference::process::no_window(&mut cmd);
        crate::embedding::configure_child(&mut cmd, &self.binary);
        crate::embedding::no_window(&mut cmd);
        let result = cmd
            .current_dir(dir)
            .args(["-M", "dgl", "--script", "upscale.dgl"])
            .output()?;
        let output = dir.join("output.png");
        if !result.status.success() || !output.is_file() {
            let log = [result.stdout, result.stderr].concat();
            let tail = String::from_utf8_lossy(&log[log.len().saturating_sub(1200)..]);
            return Err(format!("Kandinsky sd-cli failed ({}): {tail}", result.status).into());
        }
        if image::image_dimensions(&output)? != (output_width, output_height) {
            return Err("Unexpected Kandinsky output dimensions".into());
        }
        Ok(InferenceOutput {
            response: InferenceTaskResponse::Upscale(ImageUpscaleResponse {
                created: now.as_secs(),
                data: vec![ImageData {
                    b64_json: Some(STANDARD.encode(fs::read(output)?)),
                    url: None,
                }],
                usage: ImageUpscaleUsage {
                    input_width,
                    input_height,
                    output_width,
                    output_height,
                    scale: *scale,
                },
            }),
            usage: Usage::new(0, 0),
        })
    }
}
#[test]
fn upscale_limits() {
    assert_eq!(dimensions(235, 143, 2).unwrap(), (470, 286));
    assert_eq!(dimensions(256, 256, 4).unwrap(), (1024, 1024));
    assert!(dimensions(1, 1, 3).is_err());
    assert!(dimensions(2049, 1, 4).is_err());
}
