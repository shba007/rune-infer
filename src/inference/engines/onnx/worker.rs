#[cfg(any(windows, target_os = "linux"))]
use super::{MATTING_SIDE, POSE_ANCHORS, POSE_CHANNELS, SIDE, nlu, vad, verify_runtime};
use super::{OnnxEngine, Profile, recipe, runtime};
use std::{
    error::Error,
    io::{Read, Write},
    path::Path,
    process::{Command, Stdio},
    sync::{Arc, Mutex, mpsc},
    time::Duration,
};

#[cfg(any(windows, target_os = "linux"))]
const MATTING_GPU_ARENA_BYTES: usize = 10 * 1024 * 1024 * 1024;

pub(super) struct ResidentWorker {
    _guard: Arc<Mutex<crate::inference::process::ProcessGuard>>,
    request: mpsc::Sender<Vec<u8>>,
    response: mpsc::Receiver<Result<Vec<u8>, String>>,
    diagnostics: Arc<Mutex<Vec<u8>>>,
    cpu: bool,
}

impl OnnxEngine {
    fn start_worker(&self, cpu: bool) -> Result<ResidentWorker, Box<dyn Error>> {
        let mut cmd = Command::new(&self.helper);
        crate::embedding::configure_child(&mut cmd, &self.helper);
        cmd.arg("onnx-worker")
            .arg("--runtime")
            .arg(&self.runtime)
            .arg("--model")
            .arg(&self.model);
        if let Some(recipe) = &self.recipe {
            cmd.arg("--recipe-size")
                .arg(format!("{}x{}", recipe.input_size[0], recipe.input_size[1]));
            if recipe.kind == recipe::Kind::AgeGender {
                cmd.arg("--recipe-channels")
                    .arg(recipe.channels().to_string());
            }
        }
        if cpu {
            cmd.arg("--cpu");
        } else if let Some(directory) = &self.cuda_directory {
            runtime::managed_gpu_directory(&self.runtime)?
                .filter(|verified| verified == directory)
                .ok_or("ONNX CUDA bundle is no longer available")?;
            let mut paths = vec![directory.clone()];
            if let Some(existing) = std::env::var_os("PATH") {
                paths.extend(
                    std::env::split_paths(&existing)
                        .filter(|path| crate::embedding::root().is_none() || path.is_absolute()),
                );
            }
            cmd.env("PATH", std::env::join_paths(paths)?);
        }
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x08000000);
        }
        let mut child = crate::inference::process::spawn_resident(cmd)?;
        let mut stdin = child.stdin.take().ok_or("missing worker input")?;
        let stdout = child.stdout.take().ok_or("missing worker output")?;
        let stderr = child.stderr.take().ok_or("missing worker diagnostics")?;
        let guard =
            crate::inference::process::ProcessGuard::try_new(child, format!("onnx-{}", self.id))?;
        let output_bytes = self.profile.output_len() * 4;
        let framed = self.profile == Profile::Recipe;
        let (request, requests) = mpsc::channel::<Vec<u8>>();
        let (responses, response) = mpsc::channel();
        std::thread::spawn(move || {
            let mut stdout = stdout;
            while let Ok(payload) = requests.recv() {
                let result = stdin
                    .write_all(&payload)
                    .and_then(|()| {
                        if framed {
                            read_framed(&mut stdout)
                        } else {
                            let mut bytes = vec![0; output_bytes];
                            stdout.read_exact(&mut bytes).map(|()| bytes)
                        }
                    })
                    .map_err(|e| e.to_string());
                let failed = result.is_err();
                if responses.send(result).is_err() || failed {
                    break;
                }
            }
        });
        let diagnostics = Arc::new(Mutex::new(Vec::new()));
        let diagnostic_writer = Arc::clone(&diagnostics);
        std::thread::spawn(move || {
            let mut reader = stderr;
            let mut buf = [0; 4096];
            while let Ok(n) = reader.read(&mut buf) {
                if n == 0 {
                    break;
                }
                let Ok(mut saved) = diagnostic_writer.lock() else {
                    break;
                };
                if saved.len() < 65536 {
                    let available = 65536 - saved.len();
                    saved.extend_from_slice(&buf[..n.min(available)]);
                }
            }
        });
        Ok(ResidentWorker {
            _guard: guard,
            request,
            response,
            diagnostics,
            cpu,
        })
    }

    pub(super) fn run_worker(
        &self,
        worker: &mut Option<ResidentWorker>,
        input: &[u8],
        cpu: bool,
    ) -> Result<Vec<f32>, Box<dyn Error>> {
        let bytes = self.run_worker_bytes(worker, input, cpu)?;
        let values: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]]))
            .collect();
        if !values.iter().all(|x| x.is_finite()) {
            *worker = None;
            return Err("ONNX returned non-finite values".into());
        }
        tracing::info!(
            "ONNX inference completed using {}",
            if cpu {
                "CPU"
            } else {
                "CUDA with CPU operator fallback"
            }
        );
        Ok(values)
    }

    pub(super) fn run_worker_bytes(
        &self,
        worker: &mut Option<ResidentWorker>,
        input: &[u8],
        cpu: bool,
    ) -> Result<Vec<u8>, Box<dyn Error>> {
        if worker.as_ref().is_some_and(|w| w.cpu != cpu) {
            *worker = None;
        }
        if worker.is_none() {
            *worker = Some(self.start_worker(cpu)?);
        }
        let active = worker.as_ref().ok_or("ONNX worker missing")?;
        let result = active
            .request
            .send(input.to_vec())
            .map_err(|e| e.to_string())
            .and_then(|()| {
                active
                    .response
                    .recv_timeout(Duration::from_secs(if self.profile == Profile::Matting {
                        600
                    } else {
                        120
                    }))
                    .map_err(|e| e.to_string())
            })
            .and_then(|v| v);
        let bytes = match result {
            Ok(bytes) => bytes,
            Err(error) => {
                let diagnostics = active
                    .diagnostics
                    .lock()
                    .map(|v| String::from_utf8_lossy(&v).into_owned())
                    .unwrap_or_default();
                *worker = None;
                return Err(format!("ONNX worker failed: {error} {diagnostics}").into());
            }
        };
        Ok(bytes)
    }

    /// Run a catalog-declared model: CUDA first, then CPU, like the reviewed models.
    pub(super) fn infer_recipe(
        &self,
        input: &[u8],
    ) -> Result<(Vec<recipe::Tensor>, &'static str), Box<dyn Error>> {
        let mut worker = self
            .worker
            .lock()
            .map_err(|_| "ONNX inference lock poisoned")?;
        let use_cpu = self.cpu_only
            || self.cuda_bundle_invalid
            || self.cuda_directory.is_none()
            || worker.as_ref().is_some_and(|w| w.cpu);
        if use_cpu {
            let bytes = self.run_worker_bytes(&mut worker, input, true)?;
            return Ok((recipe::parse_tensors(&bytes)?, "cpu"));
        }
        match self.run_worker_bytes(&mut worker, input, false) {
            Ok(bytes) => Ok((
                recipe::parse_tensors(&bytes)?,
                "cuda_registered_cpu_fallback",
            )),
            Err(error) => {
                tracing::warn!("ONNX CUDA failed; retrying on CPU: {error}");
                let bytes = self.run_worker_bytes(&mut worker, input, true)?;
                Ok((recipe::parse_tensors(&bytes)?, "cpu"))
            }
        }
    }

    pub(super) fn infer_preprocessed(
        &self,
        input: &[u8],
    ) -> Result<(Vec<f32>, &'static str), Box<dyn Error>> {
        if self.profile == Profile::Matting
            && !crate::inference::engines::linux_cpu::SUPPORTED
            && (self.cpu_only || self.cuda_bundle_invalid || self.cuda_directory.is_none())
        {
            return Err("Portrait matting requires the verified ONNX CUDA runtime; CPU execution is not enabled for this model".into());
        }
        let mut worker = self
            .worker
            .lock()
            .map_err(|_| "ONNX inference lock poisoned")?;
        if self.profile == Profile::Matting {
            let available = crate::inference::budget::detect_available_system_ram()
                .ok_or("Cannot determine available system memory for portrait matting")?;
            // /proc/meminfo can report host memory even when Docker limits the worker.
            #[cfg(target_os = "linux")]
            let available = {
                let read = |file| {
                    std::fs::read_to_string(file)
                        .ok()?
                        .trim()
                        .parse::<u64>()
                        .ok()
                };
                match (
                    read("/sys/fs/cgroup/memory.max"),
                    read("/sys/fs/cgroup/memory.current"),
                ) {
                    (Some(limit), Some(used)) => available.min(limit.saturating_sub(used)),
                    _ => available,
                }
            };
            if available < 12 * 1024 * 1024 * 1024 {
                return Err(
                    "Portrait matting requires at least 12 GiB of available system memory".into(),
                );
            }
            if !self.cpu_only && worker.is_none() {
                let total = crate::inference::budget::detect_total_gpu_vram()
                    .ok_or("Cannot determine GPU memory for portrait matting")?;
                let used = crate::inference::budget::detect_used_gpu_vram()
                    .ok_or("Cannot determine free GPU memory for portrait matting")?;
                if total.saturating_sub(used) < 12 * 1024 * 1024 * 1024 {
                    return Err(
                        "Portrait matting requires at least 12 GiB of free GPU memory".into(),
                    );
                }
            }
        }
        if self.cpu_only
            || self.cuda_bundle_invalid
            || self.cuda_directory.is_none()
            || worker.as_ref().is_some_and(|w| w.cpu)
        {
            if !self.cpu_only && self.cuda_directory.is_none() {
                tracing::warn!("Verified ONNX CUDA dependencies are unavailable; using CPU");
            }
            Ok((self.run_worker(&mut worker, input, true)?, "cpu"))
        } else {
            match self.run_worker(&mut worker, input, false) {
                Ok(values) => Ok((values, "cuda_registered_cpu_fallback")),
                Err(error) => {
                    if self.profile == Profile::Matting {
                        return Err(format!("Portrait matting failed on CUDA; automatic CPU retry is disabled: {error}").into());
                    }
                    tracing::warn!("ONNX CUDA failed; retrying on CPU: {error}");
                    Ok((self.run_worker(&mut worker, input, true)?, "cpu"))
                }
            }
        }
    }
}

/// Worker entry for catalog-declared models (`--recipe-size`).
pub fn recipe_worker(
    runtime: &Path,
    model: &Path,
    cpu: bool,
    width: u32,
    height: u32,
    channels: usize,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        matches!(channels, 3 | 6),
        "ONNX recipes support three or six input channels"
    );
    recipe::worker(runtime, model, cpu, width, height, channels)
}

/// Read one framed worker reply (see `recipe::parse_tensors`) as raw bytes.
fn read_framed(stdout: &mut impl Read) -> std::io::Result<Vec<u8>> {
    fn word(stdout: &mut impl Read, out: &mut Vec<u8>) -> std::io::Result<u32> {
        let mut buf = [0u8; 4];
        stdout.read_exact(&mut buf)?;
        out.extend_from_slice(&buf);
        Ok(u32::from_le_bytes(buf))
    }
    let invalid = |m: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, m.to_string());
    let mut out = Vec::new();
    let outputs = word(stdout, &mut out)?;
    if outputs > 16 {
        return Err(invalid("too many ONNX outputs"));
    }
    for _ in 0..outputs {
        let rank = word(stdout, &mut out)?;
        if rank > 8 {
            return Err(invalid("invalid ONNX output rank"));
        }
        for _ in 0..rank {
            word(stdout, &mut out)?;
        }
        let count = word(stdout, &mut out)? as usize;
        if count > 64 * 1024 * 1024 {
            return Err(invalid("ONNX output too large"));
        }
        let start = out.len();
        out.resize(start + count * 4, 0);
        stdout.read_exact(&mut out[start..])?;
    }
    Ok(out)
}

#[cfg(any(windows, target_os = "linux"))]
pub fn worker(runtime: &Path, model: &Path, cpu: bool) -> anyhow::Result<()> {
    use ort::{session::Session, value::Tensor};
    verify_runtime(runtime, !cpu).map_err(|e| anyhow::anyhow!("{e}"))?;
    let profile = Profile::from_model(model).map_err(|e| anyhow::anyhow!("{e}"))?;
    let environment = ort::init_from(runtime)?.build()?;
    let mut builder = Session::builder(&environment)?;
    if !cpu {
        let mut cuda = ort::ep::CUDA::default();
        if profile == Profile::Matting {
            cuda = cuda
                .with_memory_limit(MATTING_GPU_ARENA_BYTES)
                .with_arena_extend_strategy(ort::ep::ArenaExtendStrategy::SameAsRequested)
                .with_conv_algorithm_search(ort::ep::cuda::ConvAlgorithmSearch::Heuristic)
                .with_conv_max_workspace(false);
        }
        builder = builder
            .with_execution_providers([cuda.build().error_on_failure()])
            .map_err(|e| anyhow::anyhow!("{e}"))?;
    }
    let mut session = builder.commit_from_file(model)?;
    let mut stdin = std::io::stdin().lock();
    let mut stdout = std::io::stdout().lock();
    if profile == Profile::GliGuard {
        return super::specialists::guard_worker(&mut session, &mut stdin, &mut stdout);
    }
    if profile == Profile::Sam {
        let path = super::specialists::companion(model, profile)?;
        let mut decoder = Session::builder(&environment)?.commit_from_file(path)?;
        return super::specialists::sam_worker(&mut session, &mut decoder, &mut stdin, &mut stdout);
    }
    if profile == Profile::Nlu {
        return nlu::worker(&mut session, &mut stdin, &mut stdout);
    }
    if profile == Profile::Vad {
        return vad::worker(&mut session, &mut stdin, &mut stdout);
    }
    loop {
        let width = if profile.is_matting() {
            MATTING_SIDE
        } else {
            SIDE
        };
        let mut bytes = vec![0; (width * profile.height() * 3 * 4) as usize];
        if stdin.read(&mut bytes[..1])? == 0 {
            break;
        }
        stdin.read_exact(&mut bytes[1..])?;
        let input: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]]))
            .collect();
        let outputs = session.run(ort::inputs![Tensor::from_array((
            [1usize, 3, profile.height() as usize, width as usize],
            input
        ))?])?;
        if profile == Profile::Semantic {
            let (shape, values) = outputs[0].try_extract_tensor::<u8>()?;
            anyhow::ensure!(
                shape.as_ref() == [1, 640, 640],
                "unsupported YOLO semantic output shape: {shape:?}"
            );
            let mut encoded = Vec::with_capacity(values.len() * 4);
            for value in values {
                encoded.extend_from_slice(&(*value as f32).to_le_bytes());
            }
            stdout.write_all(&encoded)?;
            stdout.flush()?;
            continue;
        }
        let index = if profile == Profile::Matting {
            outputs.len() - 1
        } else {
            0
        };
        let (shape, values) = outputs[index].try_extract_tensor::<f32>()?;
        if profile == Profile::Detection
            && let [1, 84, anchors] = shape[..]
        {
            let rows = super::decode::select_detections(values, usize::try_from(anchors)?);
            let encoded: Vec<u8> = rows.iter().flat_map(|value| value.to_le_bytes()).collect();
            stdout.write_all(&encoded)?;
            stdout.flush()?;
            continue;
        }
        let expected: &[i64] = match profile {
            Profile::Detection => &[1, 300, 6],
            Profile::Pose => &[1, POSE_CHANNELS as i64, POSE_ANCHORS as i64],
            Profile::Segmentation => &[1, 116, 6300],
            Profile::Oriented => &[1, 20, 6300],
            Profile::Sam
            | Profile::GliGuard
            | Profile::Semantic
            | Profile::Recipe
            | Profile::Nlu
            | Profile::Vad => {
                unreachable!()
            }
            Profile::Matting | Profile::AlphaMatting => {
                &[1, 1, MATTING_SIDE as i64, MATTING_SIDE as i64]
            }
        };
        anyhow::ensure!(
            shape.as_ref() == expected,
            "unsupported YOLO output shape: {shape:?}"
        );
        let mut encoded = Vec::with_capacity(values.len() * 4);
        for value in values {
            encoded.extend_from_slice(&value.to_le_bytes());
        }
        stdout.write_all(&encoded)?;
        if profile == Profile::Segmentation {
            let (shape, values) = outputs[1].try_extract_tensor::<f32>()?;
            anyhow::ensure!(
                shape.as_ref() == [1, 32, 120, 160],
                "unsupported YOLO mask shape: {shape:?}"
            );
            for value in values {
                stdout.write_all(&value.to_le_bytes())?;
            }
        }
        stdout.flush()?;
    }
    Ok(())
}
#[cfg(not(any(windows, target_os = "linux")))]
pub fn worker(_runtime: &Path, _model: &Path, _cpu: bool) -> anyhow::Result<()> {
    anyhow::bail!("Unsupported ONNX runtime platform")
}
