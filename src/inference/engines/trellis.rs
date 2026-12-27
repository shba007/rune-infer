use super::{download, registry};
use crate::config::{EngineKind, ModelConfig, ServerConfig, defaults};
use crate::inference::{
    budget,
    process::{self, ProcessGuard},
    traits::InferenceEngine,
    types::{InferenceOutput, InferenceTaskRequest, InferenceTaskResponse},
};
use anyhow::{Context, Result, ensure};
use std::{
    fs,
    io::{Cursor, Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::Mutex,
    time::{Duration, Instant},
};

pub(crate) const NAME: &str = EngineKind::TrellisCpp.as_str();
pub(crate) const EXECUTABLE: &str = "trellis-cli";
pub(crate) const TASK: &str = "image-to-mesh";
pub(crate) const MAIN_FILE: &str = "ss_flow.gguf";
pub(crate) const COMPONENTS: &[&str] = &[
    MAIN_FILE,
    "birefnet.gguf",
    "dinov3.gguf",
    "shape_dec.gguf",
    "shape_flow_512.gguf",
    "shape_flow_1024.gguf",
    "ss_dec.gguf",
    "tex_dec.gguf",
    "tex_flow_512.gguf",
    "tex_flow_1024.gguf",
];
const INSTALL_RECEIPT: &str = ".rune-package-sha256";

fn find_binary(directory: &Path) -> Option<PathBuf> {
    download::find_executable_recursive(directory, &format!("{EXECUTABLE}.exe"))
}

fn cli(binary: &Path) -> Command {
    let mut command = Command::new(binary);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000);
    }
    command.stdin(Stdio::null()).stdout(Stdio::null());
    command
}

pub(crate) fn installed_version(binary: &Path) -> Option<String> {
    let pin = registry::trellis_windows()?;
    let receipt = fs::read_to_string(binary.parent()?.join(INSTALL_RECEIPT)).ok()?;
    (receipt.trim() == pin.package.sha256).then(|| pin.version.clone())
}

pub(crate) fn verify_binary(binary: &Path) -> Result<()> {
    ensure!(
        installed_version(binary).is_some(),
        "Install the pinned trellis.cpp package"
    );
    let mut child = cli(binary).arg("--help").stderr(Stdio::null()).spawn()?;
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        if let Some(status) = child.try_wait()? {
            ensure!(status.success(), "trellis.cpp could not start");
            return Ok(());
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            anyhow::bail!("trellis.cpp did not respond");
        }
        std::thread::sleep(Duration::from_millis(30));
    }
}

pub(crate) fn ensure_binary_installed() -> Result<PathBuf, Box<dyn std::error::Error>> {
    let pin = registry::trellis_windows().context("trellis.cpp requires Windows x64")?;
    let directory = download::engine_bin()?.join(NAME);
    if let Some(binary) = find_binary(&directory) {
        verify_binary(&binary)?;
        return Ok(binary);
    }
    let filename = pin
        .package
        .url
        .rsplit('/')
        .next()
        .context("Missing trellis.cpp archive name")?;
    fs::create_dir_all(&directory)?;
    download::download_and_extract_sized(
        &download::create_download_client()?,
        &pin.package.url,
        &directory,
        filename,
        "[trellis.cpp]",
        &pin.package.sha256,
        Some(pin.package.size_bytes),
    )?;
    let binary =
        find_binary(&directory).context("trellis.cpp archive is missing trellis-cli.exe")?;
    fs::write(
        binary
            .parent()
            .context("Missing engine directory")?
            .join(INSTALL_RECEIPT),
        &pin.package.sha256,
    )?;
    verify_binary(&binary)?;
    Ok(binary)
}

fn image_reader(bytes: &[u8]) -> Result<image::ImageReader<Cursor<&[u8]>>> {
    ensure!(
        bytes.len() <= defaults().trellis.max_input_image_bytes,
        "Image exceeds the input limit"
    );
    let maximum = defaults().trellis.max_image_dimension;
    let mut image = image::ImageReader::new(Cursor::new(bytes)).with_guessed_format()?;
    ensure!(
        matches!(
            image.format(),
            Some(image::ImageFormat::Png | image::ImageFormat::Jpeg | image::ImageFormat::WebP)
        ),
        "Expected a PNG, JPEG, or WebP image"
    );
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(maximum);
    limits.max_image_height = Some(maximum);
    image.limits(limits);
    Ok(image)
}

pub(crate) fn validate_image(bytes: &[u8]) -> Result<()> {
    let (width, height) = image_reader(bytes)?.into_dimensions()?;
    let max = defaults().trellis.max_image_dimension;
    ensure!(
        width > 0 && height > 0 && width <= max && height <= max,
        "Image dimensions exceed the input limit"
    );
    Ok(())
}

fn prepare_image(bytes: &[u8]) -> Result<Vec<u8>> {
    let image = image_reader(bytes)?.decode()?;
    let mut png = Cursor::new(Vec::new());
    image.write_to(&mut png, image::ImageFormat::Png)?;
    Ok(png.into_inner())
}

struct RequestFiles(PathBuf);

impl Drop for RequestFiles {
    fn drop(&mut self) {
        for name in ["input.png", "output.glb", "engine.log"] {
            let _ = fs::remove_file(self.0.join(name));
        }
        let _ = fs::remove_dir(&self.0);
    }
}

pub(crate) struct TrellisEngine {
    id: String,
    binary: PathBuf,
    models: PathBuf,
    vram_ratio: f64,
}

impl TrellisEngine {
    pub(crate) fn new(model: &ModelConfig, server: &ServerConfig) -> Result<Self> {
        let program_dir = download::engine_bin()
            .map_err(anyhow::Error::msg)?
            .join(NAME);
        let binary = fs::canonicalize(
            find_binary(&program_dir).context("Install trellis-cpp from the Engines tab")?,
        )?;
        verify_binary(&binary)?;
        let model_path = fs::canonicalize(&model.model_path)?;
        ensure!(
            model_path.file_name().is_some_and(|name| name == MAIN_FILE),
            "Invalid TRELLIS main file"
        );
        let models = model_path
            .parent()
            .context("Missing TRELLIS model directory")?
            .to_path_buf();
        for filename in COMPONENTS {
            let mut magic = [0; 4];
            fs::File::open(models.join(filename))
                .with_context(|| format!("Missing TRELLIS component {filename}"))?
                .read_exact(&mut magic)?;
            ensure!(&magic == b"GGUF", "Invalid TRELLIS component {filename}");
        }
        Ok(Self {
            id: model.id.clone(),
            binary,
            models,
            vram_ratio: server.vram_budget_ratio,
        })
    }

    fn generate(&self, image: &[u8]) -> Result<Vec<u8>> {
        static ONE_JOB: Mutex<()> = Mutex::new(());
        let _slot = ONE_JOB
            .try_lock()
            .map_err(|_| anyhow::anyhow!("TRELLIS is already generating a mesh"))?;
        let limits = &defaults().trellis;
        let (total, used) = budget::detect_total_gpu_vram()
            .zip(budget::detect_used_gpu_vram())
            .context("Cannot measure available GPU memory")?;
        let available =
            ((total as f64 * self.vram_ratio.clamp(0.0, 1.0)) as u64).saturating_sub(used);
        ensure!(
            available >= limits.min_free_vram_bytes,
            "Insufficient GPU memory within Rune Infer's VRAM budget for TRELLIS"
        );
        let png = prepare_image(image)?;
        let directory = std::env::temp_dir().join(crate::setup::generate_api_key());
        fs::create_dir(&directory)?;
        let files = RequestFiles(directory);
        fs::write(files.0.join("input.png"), png)?;
        let log_path = files.0.join("engine.log");
        let log = fs::File::create_new(&log_path)?;
        let mut process = cli(&self.binary);
        process
            .current_dir(&files.0)
            .args(["input.png", "output.glb", "--models"])
            .arg(super::engine_model_path(
                self.models.to_str().context("Invalid TRELLIS model path")?,
            ))
            .args(["--backend", "Vulkan", "--require-gpu", "--res"])
            .arg(limits.resolution.to_string())
            .stderr(log);
        process::configure_death_signal(&mut process);
        let child = ProcessGuard::try_new(process.spawn()?, format!("{NAME}-{}", self.id))?;
        let deadline = Instant::now() + Duration::from_secs(limits.timeout_seconds);
        loop {
            if let Some(status) = child.lock().unwrap_or_else(|p| p.into_inner()).try_wait()? {
                if !status.success() {
                    if let Ok(mut log) = fs::File::open(&log_path) {
                        let start = log.metadata()?.len().saturating_sub(4096);
                        log.seek(SeekFrom::Start(start))?;
                        let mut tail = Vec::new();
                        log.take(4096).read_to_end(&mut tail)?;
                        tracing::warn!(model = %self.id, stderr = %String::from_utf8_lossy(&tail), "trellis.cpp exited with {status}");
                    }
                    anyhow::bail!("trellis.cpp generation failed ({status}); see Infer logs");
                }
                break;
            }
            ensure!(
                Instant::now() < deadline,
                "trellis.cpp generation timed out"
            );
            std::thread::sleep(Duration::from_millis(100));
        }
        read_glb(&files.0.join("output.glb"), limits.max_glb_bytes)
    }
}

fn read_glb(path: &Path, maximum: u64) -> Result<Vec<u8>> {
    let mut glb = Vec::new();
    fs::File::open(path)?
        .take(maximum + 1)
        .read_to_end(&mut glb)?;
    ensure!(
        glb.len() >= 20
            && glb.len() as u64 <= maximum
            && &glb[..8] == b"glTF\x02\0\0\0"
            && u32::from_le_bytes(glb[8..12].try_into()?) as usize == glb.len()
            && &glb[16..20] == b"JSON",
        "trellis.cpp returned an invalid or oversized GLB"
    );
    Ok(glb)
}

impl InferenceEngine for TrellisEngine {
    fn id(&self) -> &str {
        &self.id
    }

    fn execute(
        &self,
        task: &InferenceTaskRequest,
        _: Option<&mut dyn FnMut(&str) -> bool>,
    ) -> Result<InferenceOutput, Box<dyn std::error::Error>> {
        let InferenceTaskRequest::ImageMeshGeneration { image_bytes } = task else {
            return Err("trellis.cpp requires one image".into());
        };
        Ok(InferenceOutput {
            response: InferenceTaskResponse::MeshGlb {
                glb: self.generate(image_bytes)?,
            },
            usage: Default::default(),
        })
    }
}
