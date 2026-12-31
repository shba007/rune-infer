use serde::{Deserialize, Serialize};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};
mod import;
pub(crate) use import::stage as stage_import;
pub use import::{Found, scan};

#[derive(Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Candidate {
    pub id: String,
    pub name: String,
    pub license: String,
    pub bytes: u64,
    pub available_bytes: Option<u64>,
    pub revision: String,
    pub manifest: String,
    pub source_url: String,
    #[serde(default)]
    pub local_files: Vec<String>,
    pub recommended: bool,
    pub recommendation_basis: Option<String>,
    #[serde(default)]
    pub engine: String,
    #[serde(default)]
    pub capabilities: Vec<String>,
    #[serde(default)]
    pub tasks: Vec<String>,
    pub params: Option<u64>,
    /// It is installed with other files than the registry lists now.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub update: bool,
    /// Why this worker can neither add nor delete model files.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub locked: Option<String>,
}

#[derive(Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Status {
    pub id: String,
    pub phase: String,
    pub model: Option<String>,
    pub filename: Option<String>,
    pub downloaded: u64,
    pub total: Option<u64>,
    /// Bytes of all files so far, and of the whole model. Files that were there count too.
    pub received: Option<u64>,
    pub size: Option<u64>,
    pub error: Option<String>,
}

fn manifest(version: &crate::model_registry::Version) -> String {
    version
        .files
        .iter()
        .map(|file| {
            format!(
                "{}:{}:{}:{}:{}",
                file.id, file.filename, file.url, file.sha256, file.size_bytes
            )
        })
        .collect::<Vec<_>>()
        .join("|")
}

pub fn managed_candidates(
    computer_use: bool,
    memory: Option<u64>,
    gpu: bool,
    disk: Option<u64>,
) -> anyhow::Result<Vec<Candidate>> {
    let models = crate::model_registry::bundled()?;
    let ids = models
        .iter()
        .filter(|model| {
            !computer_use
                || (model.engine == "llama-server"
                    && model.catalog.as_ref().is_some_and(supports_computer_use))
        })
        .flat_map(|model| {
            std::iter::once(model.id.clone()).chain(
                model
                    .variants
                    .iter()
                    .map(|variant| variant.id.clone())
                    .filter(|id| !computer_use || id == &model.id),
            )
        })
        .collect::<Vec<_>>();
    Ok(candidates_from_registry(&models, &ids, memory, gpu, disk))
}

fn supports_computer_use(catalog: &crate::model_registry::CatalogDefaults) -> bool {
    let vision = if catalog.tasks.is_empty() {
        catalog
            .capabilities
            .iter()
            .flatten()
            .any(|cap| cap.eq_ignore_ascii_case("vision"))
    } else {
        catalog
            .tasks
            .iter()
            .any(|task| task == "text-image-to-text")
    };
    let tools = if let Some(support) = &catalog.tool_call_support {
        support.status == crate::audio_operations::SupportStatus::Supported
            && catalog.tasks.iter().any(|task| task == "text-to-text")
            && support
                .verified_with
                .iter()
                .any(|proof| proof.engine == crate::config::EngineKind::LlamaServer)
    } else {
        catalog.capabilities.iter().flatten().any(|cap| {
            ["tool call", "tool_calls", "tools"]
                .iter()
                .any(|alias| cap.eq_ignore_ascii_case(alias))
        })
    };
    vision && tools
}

pub fn candidates(
    ids: &[String],
    memory: Option<u64>,
    gpu: bool,
    disk: Option<u64>,
) -> anyhow::Result<Vec<Candidate>> {
    let models = crate::model_registry::bundled()?;
    Ok(candidates_from_registry(&models, ids, memory, gpu, disk))
}

fn candidates_from_registry(
    models: &[crate::model_registry::LocalModel],
    ids: &[String],
    memory: Option<u64>,
    gpu: bool,
    disk: Option<u64>,
) -> Vec<Candidate> {
    let usable =
        memory.map(|bytes| bytes.saturating_sub(if gpu { 2 } else { 4 } * 1024 * 1024 * 1024));
    let basis = memory.map(|bytes| {
        format!(
            "Estimated from {} GiB of {} memory{}",
            bytes / (1024 * 1024 * 1024),
            if gpu { "GPU" } else { "available system" },
            if gpu {
                ""
            } else {
                "; GPU memory could not be detected"
            }
        )
    });
    let mut seen = std::collections::HashSet::new();
    let mut output: Vec<_> = ids
        .iter()
        .filter(|id| seen.insert(crate::model_registry::canonical_local_model_id(id)))
        .filter_map(|id| crate::model_registry::resolve_installable_model(models, id))
        .filter_map(|model| {
            let version = model.versions.get(&model.latest)?;
            let bytes = version
                .files
                .iter()
                .try_fold(0u64, |sum, file| sum.checked_add(file.size_bytes))?;
            let need = bytes.saturating_add(1024 * 1024 * 1024);
            let fits = usable.is_some_and(|memory| memory >= need)
                && disk.is_none_or(|space| space >= bytes.saturating_add(2 * 1024 * 1024 * 1024));
            let params = model
                .catalog
                .as_ref()
                .and_then(|catalog| catalog.local.params)
                .unwrap_or(0);
            Some((
                params,
                fits,
                Candidate {
                    id: model.id.clone(),
                    name: model.name.clone(),
                    license: model.license.clone(),
                    bytes,
                    available_bytes: disk,
                    revision: model.latest.clone(),
                    manifest: manifest(version),
                    source_url: model.source_url.clone(),
                    local_files: version
                        .files
                        .iter()
                        .filter(|f| f.url.is_empty())
                        .map(|f| f.filename.clone())
                        .collect(),
                    recommended: false,
                    recommendation_basis: basis.clone(),
                    engine: model.engine.clone(),
                    capabilities: model.capabilities.clone(),
                    tasks: model
                        .catalog
                        .as_ref()
                        .map_or_else(Vec::new, |entry| entry.tasks.clone()),
                    params: (params > 0).then_some(params),
                    update: false,
                    locked: None,
                },
            ))
        })
        .collect();
    if let Some((index, _)) = output
        .iter()
        .enumerate()
        .filter(|(_, (_, fits, _))| *fits)
        .max_by_key(|(_, (params, _, _))| *params)
    {
        output[index].2.recommended = true;
    }
    output
        .into_iter()
        .map(|(_, _, candidate)| candidate)
        .collect()
}

pub fn detected_memory() -> (Option<u64>, bool) {
    #[cfg(not(target_os = "linux"))]
    if let Some(memory) = crate::inference::budget::detect_total_gpu_vram() {
        return (Some(memory), true);
    }
    #[cfg(target_os = "linux")]
    if let Ok(output) = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=memory.total", "--format=csv,noheader,nounits"])
        .output()
    {
        if output.status.success() {
            if let Ok(mib) = String::from_utf8_lossy(&output.stdout)
                .lines()
                .next()
                .unwrap_or("")
                .trim()
                .parse::<u64>()
            {
                return (mib.checked_mul(1024 * 1024), true);
            }
        }
    }
    (system_memory(), false)
}

#[cfg(windows)]
fn system_memory() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some(status.ullAvailPhys)
}
#[cfg(target_os = "linux")]
fn system_memory() -> Option<u64> {
    std::fs::read_to_string("/proc/meminfo")
        .ok()?
        .lines()
        .find_map(|line| {
            line.strip_prefix("MemAvailable:")?
                .split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()
                .map(|kb| kb * 1024)
        })
}
#[cfg(not(any(windows, target_os = "linux")))]
fn system_memory() -> Option<u64> {
    None
}

#[cfg(windows)]
pub fn available_disk(root: &std::path::Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;
    let mut path = root;
    while !path.exists() {
        path = path.parent()?;
    }
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
    let mut available = 0;
    (unsafe {
        windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW(
            wide.as_ptr(),
            &mut available,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    } != 0)
        .then_some(available)
}
#[cfg(not(windows))]
pub fn available_disk(_root: &std::path::Path) -> Option<u64> {
    None
}

/// Files are fetched in order, so everything before the current one is there already.
fn overall(files: &[(String, u64)], current: &str, downloaded: u64) -> Option<(u64, u64)> {
    let at = files.iter().position(|(name, _)| name == current)?;
    let before: u64 = files[..at].iter().map(|(_, size)| size).sum();
    let size = files.iter().map(|(_, size)| size).sum();
    Some(((before + downloaded).min(size), size))
}

#[derive(Default)]
pub struct Downloads {
    state: Arc<Mutex<Status>>,
    cancel: Mutex<Option<Arc<AtomicBool>>>,
}

pub(crate) struct DownloadSelection {
    pub(crate) id: String,
    pub(crate) revision: String,
    pub(crate) manifest: String,
    pub(crate) directory: Option<std::path::PathBuf>,
    pub(crate) update: bool,
}
impl Downloads {
    pub fn status(&self) -> Status {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
    // Hold the same slot lock as start_selected so a late click cannot stop a new job.
    pub(crate) fn cancel_matching(&self, id: &str) -> bool {
        let slot = self.cancel.lock().unwrap_or_else(|e| e.into_inner());
        let current = self.status();
        if let Some(token) = slot.as_ref()
            && !id.is_empty()
            && current.id == id
            && matches!(
                current.phase.as_str(),
                "preparing" | "downloading" | "engine" | "checking"
            )
        {
            token.store(true, Ordering::Relaxed);
            return true;
        }
        false
    }

    pub fn cancel(&self) {
        if let Some(token) = self
            .cancel
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            token.store(true, Ordering::Relaxed);
        }
    }
    pub fn acknowledge(&self) {
        if matches!(
            self.status().phase.as_str(),
            "complete" | "failed" | "cancelled"
        ) {
            self.cancel.lock().unwrap_or_else(|e| e.into_inner()).take();
        }
    }
    pub fn start(
        &self,
        root: std::path::PathBuf,
        id: String,
        revision: String,
        reviewed_manifest: String,
    ) -> Result<(), String> {
        let server = root.join("config/server.json");
        let catalog = root.join("config/catalog.json");
        self.start_for_server(
            root,
            server,
            catalog,
            DownloadSelection {
                id,
                revision,
                manifest: reviewed_manifest,
                directory: None,
                update: false,
            },
        )
    }

    pub(crate) fn start_for_server(
        &self,
        root: std::path::PathBuf,
        server: std::path::PathBuf,
        catalog: std::path::PathBuf,
        selection: DownloadSelection,
    ) -> Result<(), String> {
        if !root.is_absolute() || !server.is_absolute() || !catalog.is_absolute() {
            return Err("Infer home and configuration paths must be absolute".into());
        }
        let DownloadSelection {
            id,
            revision,
            manifest: reviewed_manifest,
            directory,
            update,
        } = selection;
        if directory
            .as_ref()
            .is_some_and(|path| !path.is_absolute() || !path.is_dir())
        {
            return Err("Choose an existing folder on the Infer server".into());
        }
        let models = crate::model_registry::bundled().map_err(|e| e.to_string())?;
        let model = crate::model_registry::resolve_installable_model(&models, &id)
            .ok_or("Model is no longer available")?;
        if model.latest != revision
            || model
                .versions
                .get(&revision)
                .is_none_or(|version| manifest(version) != reviewed_manifest)
        {
            return Err(
                "The model changed since you reviewed it. Reload the list and review it again."
                    .into(),
            );
        }
        self.start_selected(root, server, catalog, model, directory, update)
    }

    /// Lists the reviewed models already in the model folder. Returns how many there are to check.
    pub(crate) fn adopt(
        &self,
        root: std::path::PathBuf,
        server: std::path::PathBuf,
        catalog: std::path::PathBuf,
    ) -> Result<usize, String> {
        let found = crate::model_registry::unlisted_in_folder(&root, &server, &catalog)
            .map_err(|e| format!("Cannot look through the model folder: {e:#}"))?;
        if found.is_empty() {
            return Ok(0);
        }
        let cancel = self.claim()?;
        let count = found.len();
        let size = found.iter().map(crate::model_registry::bundle_size).sum();
        *self.state.lock().unwrap_or_else(|e| e.into_inner()) = Status {
            id: crate::setup::generate_api_key(),
            phase: "checking".into(),
            model: Some("Adding models from your folder".into()),
            received: Some(0),
            size: Some(size),
            ..Status::default()
        };
        let state = self.state.clone();
        std::thread::spawn(move || {
            let mut failed = Vec::new();
            let mut checked = 0;
            for model in found {
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                state.lock().unwrap_or_else(|e| e.into_inner()).filename = Some(model.id.clone());
                let added = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    crate::inference::engines::download::with_cancellation(cancel.clone(), || {
                        crate::model_registry::adopt(&model, &root, &server, &catalog)
                    })
                }))
                .unwrap_or_else(|_| Err(anyhow::anyhow!("the check stopped unexpectedly")));
                if let Err(error) = added
                    && !cancel.load(Ordering::Relaxed)
                {
                    tracing::warn!(
                        model = model.id,
                        "Model in the folder was not added: {error:#}"
                    );
                    failed.push(format!("{}: {error:#}", model.id));
                }
                checked += crate::model_registry::bundle_size(&model);
                state.lock().unwrap_or_else(|e| e.into_inner()).received = Some(checked);
            }
            let mut status = state.lock().unwrap_or_else(|e| e.into_inner());
            status.filename = None;
            status.phase = if cancel.load(Ordering::Relaxed) {
                "cancelled"
            } else if failed.is_empty() {
                "complete"
            } else {
                "failed"
            }
            .into();
            status.error = (!failed.is_empty())
                .then(|| format!("{} not added. {}", failed.len(), failed.join("; ")));
        });
        Ok(count)
    }

    /// Takes the one slot for work on models, which finished work gives up.
    fn claim(&self) -> Result<Arc<AtomicBool>, String> {
        let mut slot = self.cancel.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_some()
            && !matches!(
                self.status().phase.as_str(),
                "complete" | "failed" | "cancelled"
            )
        {
            return Err("A model download is already in progress".into());
        }
        let cancel = Arc::new(AtomicBool::new(false));
        *slot = Some(cancel.clone());
        Ok(cancel)
    }

    fn start_selected(
        &self,
        root: std::path::PathBuf,
        server: std::path::PathBuf,
        catalog: std::path::PathBuf,
        model: crate::model_registry::LocalModel,
        directory: Option<std::path::PathBuf>,
        update: bool,
    ) -> Result<(), String> {
        let id = model.id.clone();
        let cancel = self.claim()?;
        *self.state.lock().unwrap_or_else(|e| e.into_inner()) = Status {
            id: crate::setup::generate_api_key(),
            phase: "preparing".into(),
            model: Some(id),
            filename: directory
                .as_ref()
                .map(|_| "Checking and copying your model files".into()),
            ..Status::default()
        };
        let state = self.state.clone();
        let files: Vec<_> = model
            .versions
            .get(&model.latest)
            .map(|version| {
                let sizes = version.files.iter();
                sizes
                    .map(|file| (file.filename.clone(), file.size_bytes))
                    .collect()
            })
            .unwrap_or_default();
        std::thread::spawn(move || {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                if let Some(directory) = directory {
                    let server_before =
                        crate::model_registry::read_regular(&server).map_err(|e| e.to_string())?;
                    let models =
                        crate::model_registry::model_install_root(&root, server_before.as_deref())
                            .map_err(|e| e.to_string())?;
                    import::stage(&models, &model, &directory, &cancel)?;
                }
                let report = |state: Arc<Mutex<Status>>| {
                    let files = files.clone();
                    move |progress: crate::inference::engines::download::DownloadProgress| {
                        let mut status = state.lock().unwrap_or_else(|e| e.into_inner());
                        let overall = overall(&files, &progress.filename, progress.downloaded);
                        status.received = overall.map(|(received, _)| received);
                        status.size = overall.map(|(_, size)| size);
                        status.filename = Some(progress.filename);
                        status.downloaded = progress.downloaded;
                        status.total = progress.total;
                    }
                };
                state.lock().unwrap_or_else(|e| e.into_inner()).phase = "downloading".into();
                if update {
                    crate::model_registry::update_observed(
                        &model,
                        &root,
                        &server,
                        &catalog,
                        cancel.clone(),
                        report(state.clone()),
                    )
                    .map_err(|e| format!("Model update failed: {e:#}"))?;
                } else {
                    crate::model_registry::install_observed(
                        &model,
                        &root,
                        &server,
                        &catalog,
                        cancel.clone(),
                        report(state.clone()),
                    )
                    .map_err(|e| format!("Model installation failed: {e:#}"))?;
                }
                if cancel.load(Ordering::Relaxed) {
                    return Err("Installation cancelled".into());
                }
                if let Some(kind) = crate::engine_inventory::install_engine_kind(&model.engine) {
                    {
                        let mut status = state.lock().unwrap_or_else(|e| e.into_inner());
                        status.phase = "engine".into();
                        status.filename = None;
                        status.downloaded = 0;
                        status.total = None;
                        status.received = None;
                        status.size = None;
                    }
                    crate::inference::engines::download::with_install_bin(
                        crate::engine_inventory::bin_dir(&root),
                        || {
                            crate::inference::engines::download::with_cancellation(
                                cancel.clone(),
                                || {
                                    crate::inference::engines::download::with_progress(
                                        report(state.clone()),
                                        || crate::setup::install_engine(kind),
                                    )
                                },
                            )
                        },
                    )
                    .map_err(|e| format!("Engine preparation failed: {e}"))?;
                }
                Ok::<(), String>(())
            }))
            .unwrap_or_else(|_| Err("Model installer stopped unexpectedly".into()));
            let mut status = state.lock().unwrap_or_else(|e| e.into_inner());
            status.phase = if result.is_ok() {
                "complete"
            } else if cancel.load(Ordering::Relaxed) {
                "cancelled"
            } else {
                "failed"
            }
            .into();
            status.error = result.err();
        });
        Ok(())
    }
}

impl Drop for Downloads {
    fn drop(&mut self) {
        self.cancel();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overall_progress_counts_the_files_before_the_current_one() {
        let files = [("a".to_owned(), 100), ("b".to_owned(), 50)];
        assert_eq!(overall(&files, "a", 40), Some((40, 150)));
        assert_eq!(overall(&files, "b", 10), Some((110, 150)));
        assert_eq!(overall(&files, "engine.zip", 10), None);
    }

    #[test]
    fn cancellation_only_matches_the_current_active_id() {
        let downloads = Downloads::default();
        let token = Arc::new(AtomicBool::new(false));
        *downloads.cancel.lock().unwrap() = Some(token.clone());
        *downloads.state.lock().unwrap() = Status {
            id: "second".into(),
            phase: "downloading".into(),
            ..Default::default()
        };
        assert!(!downloads.cancel_matching("first"));
        assert!(!token.load(Ordering::Relaxed));
        assert!(downloads.cancel_matching("second"));
        assert!(token.load(Ordering::Relaxed));
        downloads.state.lock().unwrap().phase = "complete".into();
        assert!(!downloads.cancel_matching("second"));
    }

    #[test]
    fn dropping_download_manager_cancels_active_work() {
        let downloads = Downloads::default();
        let token = Arc::new(AtomicBool::new(false));
        *downloads.cancel.lock().unwrap() = Some(token.clone());
        drop(downloads);
        assert!(token.load(Ordering::Relaxed));
    }

    #[test]
    fn failed_import_releases_the_job_for_a_retry() {
        let root = std::env::temp_dir().join(format!(
            "infer-import-job-{}",
            crate::setup::generate_api_key()
        ));
        std::fs::create_dir_all(root.join("empty-source")).unwrap();
        let candidate = managed_candidates(false, None, false, None)
            .unwrap()
            .into_iter()
            .next()
            .unwrap();
        let downloads = Downloads::default();
        for _ in 0..2 {
            downloads
                .start_for_server(
                    root.clone(),
                    root.join("config/server.json"),
                    root.join("config/catalog.json"),
                    DownloadSelection {
                        id: candidate.id.clone(),
                        revision: candidate.revision.clone(),
                        manifest: candidate.manifest.clone(),
                        directory: Some(root.join("empty-source")),
                        update: false,
                    },
                )
                .unwrap();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            loop {
                if downloads.status().phase == "failed" {
                    break;
                }
                assert!(std::time::Instant::now() < deadline);
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
        }
        drop(downloads);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn managed_candidates_come_from_the_registry_and_computer_use_requires_capabilities() {
        let memory = Some(32 * 1024 * 1024 * 1024);
        let all = managed_candidates(false, memory, true, None).unwrap();
        let computer = managed_candidates(true, memory, true, None).unwrap();
        let registry = crate::model_registry::bundled().unwrap();
        assert!(!all.is_empty() && !computer.is_empty());
        assert!(all.iter().all(|candidate| {
            crate::model_registry::resolve_installable_model(&registry, &candidate.id).is_some()
        }));
        assert!(all.iter().any(|candidate| {
            registry
                .iter()
                .any(|model| model.id == candidate.id && model.engine != "llama-server")
        }));
        assert!(computer.iter().all(|candidate| {
            registry.iter().any(|model| {
                model.id == candidate.id
                    && model.catalog.as_ref().is_some_and(supports_computer_use)
            })
        }));
        assert!(
            computer
                .iter()
                .all(|candidate| all.iter().any(|model| model.id == candidate.id))
        );
        assert!(all.iter().filter(|model| model.recommended).count() <= 1);
        assert!(computer.iter().filter(|model| model.recommended).count() <= 1);
    }

    #[test]
    fn computer_use_respects_explicit_tool_support_over_legacy_capabilities() {
        let mut model = crate::model_registry::bundled()
            .unwrap()
            .into_iter()
            .find(|model| model.id == "holo3.1-4b-q4-k-m")
            .unwrap();
        let catalog = model.catalog.as_mut().unwrap();
        assert!(supports_computer_use(catalog));
        catalog.tool_call_support = Some(crate::audio_operations::OperationSupport {
            status: crate::audio_operations::SupportStatus::Unsupported,
            ..Default::default()
        });
        assert!(!supports_computer_use(catalog));
    }
    #[test]
    fn lists_only_requested_models_and_recommends_one_that_fits() {
        let ids = ["holo3.1-4b-q4-k-m", "holo3.1-9b-q4-k-m", "holo4-27b-q4-k-m"].map(str::to_owned);
        let gib = 1024 * 1024 * 1024;
        let models = candidates(&ids, Some(8 * gib), true, Some(20 * gib)).unwrap();
        assert_eq!(models.len(), 3);
        assert_eq!(
            models.iter().find(|model| model.recommended).unwrap().id,
            "holo3.1-4b-q4-k-m"
        );
        assert_eq!(
            candidates(&ids, None, false, None)
                .unwrap()
                .iter()
                .filter(|model| model.recommended)
                .count(),
            0
        );
        assert!(
            models
                .iter()
                .all(|model| model.manifest.contains("https://huggingface.co/"))
        );
    }
    #[test]
    fn unreviewed_or_unknown_model_cannot_start() {
        let downloads = Downloads::default();
        assert!(
            downloads
                .start(
                    std::env::temp_dir(),
                    "not-a-model".into(),
                    "rev".into(),
                    "manifest".into()
                )
                .is_err()
        );
        assert!(downloads.status().phase.is_empty());
    }
}
