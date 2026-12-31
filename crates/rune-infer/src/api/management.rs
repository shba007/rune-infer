use super::AppState;
use crate::engine_inventory::{EngineAction, available_action};
#[cfg(test)]
use crate::inference::engines::llama_server::install::UNSLOTH_NAME;
use axum::{
    Json,
    extract::{Path, Query, State},
    http::StatusCode,
};
use serde::{Deserialize, Serialize};
use std::{
    path::PathBuf,
    sync::{Arc, Mutex},
};

pub(crate) struct CatalogStore {
    server: PathBuf,
    catalog: PathBuf,
    lock: Mutex<()>,
}
impl CatalogStore {
    pub(crate) fn new(server: PathBuf, catalog: PathBuf) -> Self {
        Self {
            server,
            catalog,
            lock: Mutex::new(()),
        }
    }
}

#[derive(Serialize, Deserialize)]
pub(super) struct CatalogDocument {
    revision: String,
    catalog: String,
}
type Reply<T> = Result<T, (StatusCode, &'static str)>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ModelDownloadRequest {
    id: String,
    revision: String,
    manifest: String,
    #[serde(default)]
    directory: Option<PathBuf>,
    /// Replace the installed files with the ones the registry lists now.
    #[serde(default)]
    update: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ModelScanRequest {
    directory: PathBuf,
}

pub(super) async fn scan_models(
    State(state): State<Arc<AppState>>,
    Json(request): Json<ModelScanRequest>,
) -> Reply<Json<Vec<crate::model_management::Found>>> {
    store(&state)?;
    let models =
        tokio::task::spawn_blocking(move || crate::model_management::scan(&request.directory))
            .await
            .map_err(|_| (StatusCode::INTERNAL_SERVER_ERROR, "Model scan unavailable"))?
            .map_err(|_| {
                (
                    StatusCode::BAD_REQUEST,
                    "Choose an existing folder on the Infer server",
                )
            })?;
    Ok(Json(models))
}

pub(super) async fn model_download_status(
    State(state): State<Arc<AppState>>,
) -> Reply<Json<crate::model_management::Status>> {
    store(&state)?;
    Ok(Json(state.model_downloads.status()))
}

pub(super) async fn start_model_download(
    State(state): State<Arc<AppState>>,
    Json(request): Json<ModelDownloadRequest>,
) -> Reply<(StatusCode, Json<crate::model_management::Status>)> {
    let paths = store(&state)?;
    let root = crate::engine_inventory::managed_root().map_err(|_| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "Cannot resolve Infer model storage",
        )
    })?;
    let _guard = state.management_operation.lock().map_err(|_| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "Infer management is unavailable",
        )
    })?;
    if state
        .engine_installation
        .lock()
        .map_err(|_| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                "Engine operation status unavailable",
            )
        })?
        .as_ref()
        .is_some_and(|job| job.status == "running")
    {
        return Err((
            StatusCode::CONFLICT,
            "An engine operation is already running",
        ));
    }
    if let Some(reason) = locked_models(&root, &paths.server) {
        return Err((StatusCode::CONFLICT, reason));
    }
    // The file cannot be replaced on Windows while an engine has it open.
    let updated = request
        .update
        .then(|| installed_id(&state.config(), &request.id))
        .flatten();
    if let Some(id) = &updated {
        state
            .inference
            .unload_model(id)
            .map_err(|error| residency_error(&error))?;
    }
    let result = state.model_downloads.start_for_server(
        root,
        paths.server.clone(),
        paths.catalog.clone(),
        crate::model_management::DownloadSelection {
            id: request.id,
            revision: request.revision,
            manifest: request.manifest,
            directory: request.directory,
            update: request.update,
        },
    );
    result.map_err(|_| {
        (
            StatusCode::CONFLICT,
            "Model changed, is unavailable, or another download is in progress",
        )
    })?;
    let status = state.model_downloads.status();
    if let Some(id) = updated {
        // A request during the download can have started the old version again.
        let (state, job) = (state.clone(), status.id.clone());
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(std::time::Duration::from_millis(500)).await;
                let now = state.model_downloads.status();
                if now.id != job {
                    return;
                }
                match now.phase.as_str() {
                    "complete" => break,
                    "failed" | "cancelled" => return,
                    _ => {}
                }
            }
            let inference = state.inference.clone();
            let _ = tokio::task::spawn_blocking(move || inference.unload_model(&id)).await;
        });
    }
    Ok((StatusCode::ACCEPTED, Json(status)))
}

/// The catalog ID of an installed model, which can be an older name of the registry ID.
fn installed_id(config: &crate::config::ModelRegistry, id: &str) -> Option<String> {
    let mut models = config.models.iter().filter(|model| model.is_local());
    models
        .find(|model| crate::model_registry::canonical_local_model_id(&model.id) == id)
        .map(|model| model.id.clone())
}

const LOCKED_MODELS: &str = "This worker cannot write to its model folder. In Docker, remove `:ro` from the /app/models mount and restart the worker.";

/// Why model files can be neither added nor deleted here.
fn locked_models(root: &std::path::Path, server: &std::path::Path) -> Option<&'static str> {
    let server = crate::model_registry::read_regular(server).ok()?;
    let folder = crate::model_registry::model_install_root(root, server.as_deref()).ok()?;
    let folder = folder.ancestors().find(|folder| folder.is_dir())?;
    (!crate::model_storage::writable(folder)).then_some(LOCKED_MODELS)
}

pub(super) async fn cancel_model_download(
    State(state): State<Arc<AppState>>,
) -> Reply<Json<crate::model_management::Status>> {
    store(&state)?;
    state.model_downloads.cancel();
    Ok(Json(state.model_downloads.status()))
}

#[derive(Deserialize)]
pub(super) struct CandidateQuery {
    #[serde(default)]
    purpose: Option<String>,
}

pub(super) async fn model_candidates(
    State(state): State<Arc<AppState>>,
    Query(query): Query<CandidateQuery>,
) -> Reply<Json<Vec<crate::model_management::Candidate>>> {
    let server = store(&state)?.server.clone();
    let config = state.config().clone();
    let computer_use = match query.purpose.as_deref() {
        None | Some("all") => false,
        Some("computer-use") => true,
        _ => return Err((StatusCode::BAD_REQUEST, "Unknown candidate purpose")),
    };
    let root = crate::engine_inventory::managed_root().map_err(|_| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "Cannot resolve Infer model storage",
        )
    })?;
    let candidates = tokio::task::spawn_blocking(move || {
        let (memory, gpu) = crate::model_management::detected_memory();
        let disk = crate::model_management::available_disk(&root);
        let locked = locked_models(&root, &server);
        let mut candidates =
            crate::model_management::managed_candidates(computer_use, memory, gpu, disk)?;
        let models = crate::model_registry::bundled()?;
        for candidate in &mut candidates {
            candidate.locked = locked.map(str::to_owned);
            candidate.update = installed_id(&config, &candidate.id)
                .and_then(|id| config.models.iter().find(|model| model.id == id))
                .is_some_and(|installed| {
                    crate::model_registry::resolve_installable_model(&models, &candidate.id)
                        .is_some_and(|model| {
                            crate::model_registry::update_available(&model, installed)
                        })
                });
        }
        anyhow::Ok(candidates)
    })
    .await
    .map_err(|_| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "Model candidates unavailable",
        )
    })?
    .map_err(|_| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "Model candidates unavailable",
        )
    })?;
    Ok(Json(candidates))
}

pub(super) async fn storage(
    State(state): State<Arc<AppState>>,
) -> Reply<Json<(Vec<crate::model_storage::Entry>, usize)>> {
    store(&state)?;
    let root = crate::engine_inventory::managed_root().map_err(|_| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "Cannot resolve model storage",
        )
    })?;
    let config = state.config().clone();
    tokio::task::spawn_blocking(move || {
        let catalog = saved_catalog(&state);
        crate::model_storage::scan(&root.join("models"), &config, catalog.as_ref())
    })
    .await
    .map(Json)
    .map_err(|_| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "Model storage scan failed",
        )
    })
}

pub(super) async fn folders(
    State(state): State<Arc<AppState>>,
) -> Reply<Json<crate::folders::Folders>> {
    store(&state)?;
    let home = crate::engine_inventory::managed_root().map_err(|_| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "Cannot resolve the worker's home",
        )
    })?;
    Ok(Json(crate::folders::current(&state.config().server, &home)))
}

pub(super) async fn set_folders(
    State(state): State<Arc<AppState>>,
    Json(change): Json<crate::folders::Change>,
) -> Result<Json<crate::folders::Folders>, (StatusCode, String)> {
    let plain = |(status, message): (StatusCode, &str)| (status, message.to_string());
    let saving = state.clone();
    tokio::task::spawn_blocking(move || {
        let plain = |(status, message): (StatusCode, &str)| (status, message.to_string());
        // No install may be running, or it would finish in the folder being left.
        let _guard = removal_guard(&saving).map_err(plain)?;
        let store = store(&saving).map_err(plain)?;
        crate::folders::save(&store.server, &change)
            .map_err(|error| (StatusCode::BAD_REQUEST, format!("{error:#}")))?;
        // Now, not at the next look at the file: a paused worker is not looking.
        let config = crate::config::ModelRegistry::from_worker_files(&store.server, &store.catalog)
            .map_err(|error| (StatusCode::INTERNAL_SERVER_ERROR, format!("{error:#}")))?;
        saving.reload_catalog(config);
        Ok::<_, (StatusCode, String)>(())
    })
    .await
    .map_err(|_| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "Saving the folders failed".to_string(),
        )
    })??;
    folders(State(state)).await.map_err(plain)
}

#[derive(Serialize)]
pub(super) struct FolderScan {
    /// How many models in the folder are being checked before they are listed.
    found: usize,
}

pub(super) async fn scan_folder(
    State(state): State<Arc<AppState>>,
) -> Result<Json<FolderScan>, (StatusCode, String)> {
    let plain = |(status, message): (StatusCode, &str)| (status, message.to_string());
    tokio::task::spawn_blocking(move || {
        let plain = |(status, message): (StatusCode, &str)| (status, message.to_string());
        let _guard = removal_guard(&state).map_err(plain)?;
        let store = store(&state).map_err(plain)?;
        let home = crate::engine_inventory::managed_root().map_err(|_| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                "Cannot resolve the worker's home".to_string(),
            )
        })?;
        state
            .model_downloads
            .adopt(home, store.server.clone(), store.catalog.clone())
            .map(|found| Json(FolderScan { found }))
            .map_err(|error| (StatusCode::CONFLICT, error))
    })
    .await
    .map_err(|_| {
        plain((
            StatusCode::INTERNAL_SERVER_ERROR,
            "Looking through the folder failed",
        ))
    })?
}

/// The catalog as it is on disk, which can be ahead of the one in use.
fn saved_catalog(state: &AppState) -> Option<serde_json::Value> {
    let store = store(state).ok()?;
    let bytes = crate::model_registry::read_regular(&store.catalog).ok()??;
    serde_json::from_slice(&bytes).ok()
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct StorageRemoval {
    path: String,
    /// The size that was shown, so that something that changed since is not deleted.
    bytes: u64,
}

pub(super) async fn remove_storage(
    State(state): State<Arc<AppState>>,
    Json(request): Json<StorageRemoval>,
) -> Reply<StatusCode> {
    use crate::model_storage::Refusal;
    store(&state)?;
    let root = crate::engine_inventory::managed_root().map_err(|_| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "Cannot resolve model storage",
        )
    })?;
    tokio::task::spawn_blocking(move || {
        // Also keeps an install from starting, whose files no model names yet.
        let _guard = removal_guard(&state)?;
        let catalog = saved_catalog(&state).ok_or((
            StatusCode::CONFLICT,
            "Cannot read the catalog, so nothing was deleted",
        ))?;
        let config = state.config().clone();
        crate::model_storage::remove(
            &root.join("models"),
            &config,
            Some(&catalog),
            &request.path,
            request.bytes,
        )
        .map(|()| StatusCode::NO_CONTENT)
        .map_err(|refusal| match refusal {
            Refusal::Changed => (
                StatusCode::CONFLICT,
                "These files changed since they were listed. Scan again.",
            ),
            Refusal::Kept => (
                StatusCode::CONFLICT,
                "A model may need these files, or this worker cannot delete them",
            ),
            Refusal::Failed(error) => {
                tracing::warn!(path = request.path, %error, "Model files could not be deleted");
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "Some of these files could not be deleted. Scan again to see what is left.",
                )
            }
        })
    })
    .await
    .map_err(|_| (StatusCode::INTERNAL_SERVER_ERROR, "Deleting files failed"))?
}

#[derive(Deserialize)]
pub(super) struct ResourceQuery {
    #[serde(default)]
    after: i64,
}

pub(super) async fn resources(
    State(state): State<Arc<AppState>>,
    Query(query): Query<ResourceQuery>,
) -> Reply<Json<crate::resources::Report>> {
    store(&state)?;
    let models = state
        .config()
        .server
        .model_install_root
        .clone()
        .or_else(|| {
            crate::engine_inventory::managed_root()
                .ok()
                .map(|root| root.join("models"))
        });
    Ok(Json(crate::resources::read(query.after, models)))
}

#[derive(Serialize)]
pub(super) struct EngineInventory {
    engines: Vec<EngineEntry>,
    installation: Option<EngineInstallation>,
}

#[derive(Serialize)]
struct EngineEntry {
    name: &'static str,
    display_name: &'static str,
    installed: bool,
    managed: bool,
    version: String,
    installed_display_version: String,
    available_display_version: String,
    release_check_available: bool,
    installation_available: bool,
    update_available: bool,
    /// Why there is no install or update, when there is none.
    #[serde(skip_serializing_if = "Option::is_none")]
    unavailable_reason: Option<String>,
}

pub(super) async fn engines(State(state): State<Arc<AppState>>) -> Reply<Json<EngineInventory>> {
    store(&state)?;
    let root = crate::engine_inventory::managed_root().map_err(|_| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "Cannot resolve Infer engine storage",
        )
    })?;
    let checked_versions = state
        .checked_engine_versions
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .clone();
    let engines = tokio::task::spawn_blocking(move || {
        crate::engine_inventory::discover_engines(&root)
            .into_iter()
            .map(|row| {
                let action = available_action(&row);
                EngineEntry {
                    installation_available: action == EngineAction::Install,
                    update_available: action == EngineAction::Update,
                    unavailable_reason: match action {
                        EngineAction::Unavailable(reason) => Some(reason),
                        _ => None,
                    },
                    name: row.name,
                    display_name: crate::engine_inventory::display_name(row.name),
                    installed: row.installed,
                    managed: row.managed,
                    installed_display_version: row.displayed_installed_version(),
                    available_display_version: checked_versions
                        .get(row.name)
                        .filter(|_| row.managed || !row.installed)
                        .cloned()
                        .unwrap_or_else(|| row.displayed_available_version()),
                    version: row.version,
                    release_check_available: can_check_engine_release(row.name)
                        && (!row.installed || row.managed),
                }
            })
            .collect()
    })
    .await
    .map_err(|_| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "Engine inventory unavailable",
        )
    })?;
    let installation = state
        .engine_installation
        .lock()
        .map_err(|_| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                "Engine installation status unavailable",
            )
        })?
        .clone();
    Ok(Json(EngineInventory {
        engines,
        installation,
    }))
}

#[derive(Clone, Serialize)]
pub(crate) struct EngineInstallation {
    id: String,
    name: String,
    operation: &'static str,
    status: &'static str,
    message: String,
    /// Bytes of the file being fetched, while one is.
    downloaded: Option<u64>,
    total: Option<u64>,
    #[serde(skip)]
    stop: Arc<std::sync::atomic::AtomicBool>,
}

fn engine_progress(
    state: &AppState,
    job: &EngineInstallation,
) -> crate::inference::engines::update::ProgressReporter {
    use crate::inference::engines::{download::format_bytes, update::UpdateEvent};
    let status = state.engine_installation.clone();
    let identity = job.stop.clone();
    Arc::new(move |event| {
        let Ok(mut current) = status.lock() else {
            return;
        };
        let Some(job) = current
            .as_mut()
            .filter(|job| Arc::ptr_eq(&job.stop, &identity))
        else {
            return;
        };
        (job.downloaded, job.total) = match &event {
            UpdateEvent::Download(progress) if !progress.extracting => {
                (Some(progress.downloaded), progress.total)
            }
            _ => (None, None),
        };
        job.message = match event {
            UpdateEvent::Progress(message) => message,
            UpdateEvent::Download(progress) => {
                let stage = if progress.extracting {
                    "Extracting"
                } else {
                    "Downloading"
                };
                let bytes = format_bytes(progress.downloaded);
                let size = progress.total.filter(|total| *total > 0).map_or_else(
                    || bytes.clone(),
                    |total| {
                        format!(
                            "{bytes} / {} ({:.0}%)",
                            format_bytes(total),
                            100.0 * progress.downloaded.min(total) as f64 / total as f64
                        )
                    },
                );
                format!("{stage} {} · {size}", progress.filename)
            }
        };
    })
}

// Workers serialize writes. Retain the latest status of each kind for reconnecting dashboards.
pub(super) async fn transfers(
    State(state): State<Arc<AppState>>,
) -> Reply<Json<serde_json::Value>> {
    store(&state)?;
    let _guard = state
        .management_operation
        .lock()
        .map_err(|_| (StatusCode::INTERNAL_SERVER_ERROR, "Management unavailable"))?;
    let model = state.model_downloads.status();
    let engine = state.engine_installation.lock().map_err(|_| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "Engine status unavailable",
        )
    })?;
    Ok(Json(serde_json::json!({"model": model,"engine": *engine})))
}

/// Empties the log files of this worker.
pub(super) async fn clear_logs(State(state): State<Arc<AppState>>) -> Reply<StatusCode> {
    store(&state)?;
    crate::web::clear_log();
    tokio::task::spawn_blocking(crate::telemetry::payload::clear_files)
        .await
        .map_err(|_| (StatusCode::INTERNAL_SERVER_ERROR, "Log cleanup failed"))?
        .map_err(|error| {
            tracing::warn!(%error, "Log files could not be cleared");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                "Log files could not be cleared",
            )
        })?;
    Ok(StatusCode::NO_CONTENT)
}

pub(super) async fn cancel_transfer(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Reply<StatusCode> {
    store(&state)?;
    if state.model_downloads.cancel_matching(&id) {
        return Ok(StatusCode::ACCEPTED);
    }
    let mut current = state.engine_installation.lock().map_err(|_| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "Engine status unavailable",
        )
    })?;
    let job = current
        .as_mut()
        .filter(|job| job.id == id && job.status == "running")
        .ok_or((
            StatusCode::CONFLICT,
            "Transfer finished or was replaced. Refresh the transfer list.",
        ))?;
    request_engine_stop(job);
    Ok(StatusCode::ACCEPTED)
}

fn request_engine_stop(job: &mut EngineInstallation) {
    job.stop.store(true, std::sync::atomic::Ordering::Relaxed);
    job.message = "Cancelling engine operation; waiting for current step".into();
}

fn cancel_engine(state: &AppState, name: &str, operation: &str) -> Reply<Json<EngineInstallation>> {
    store(state)?;
    let name = crate::engine_inventory::engine_id(name);
    let mut current = state.engine_installation.lock().map_err(|_| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "Engine operation status unavailable",
        )
    })?;
    let job = current
        .as_mut()
        .filter(|job| job.name == name && job.operation == operation)
        .ok_or((StatusCode::NOT_FOUND, "No matching engine operation found"))?;
    if job.status != "running" {
        return Err((
            StatusCode::CONFLICT,
            "Engine operation is no longer running",
        ));
    }
    request_engine_stop(job);
    Ok(Json(job.clone()))
}

pub(super) async fn cancel_engine_installation(
    State(state): State<Arc<AppState>>,
    Path(name): Path<String>,
) -> Reply<Json<EngineInstallation>> {
    cancel_engine(&state, &name, "install")
}

pub(super) async fn cancel_engine_update(
    State(state): State<Arc<AppState>>,
    Path(name): Path<String>,
) -> Reply<Json<EngineInstallation>> {
    cancel_engine(&state, &name, "update")
}

pub(super) async fn engine_installation(
    State(state): State<Arc<AppState>>,
    Path(name): Path<String>,
) -> Reply<Json<EngineInstallation>> {
    store(&state)?;
    let name = crate::engine_inventory::engine_id(&name);
    let current = state.engine_installation.lock().map_err(|_| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "Engine installation status unavailable",
        )
    })?;
    current
        .as_ref()
        .filter(|job| job.name == name && job.operation == "install")
        .cloned()
        .map(Json)
        .ok_or((StatusCode::NOT_FOUND, "No engine installation found"))
}

pub(super) async fn start_engine_installation(
    State(state): State<Arc<AppState>>,
    Path(name): Path<String>,
) -> Reply<(StatusCode, Json<EngineInstallation>)> {
    store(&state)?;
    let name = crate::engine_inventory::engine_id(&name).to_owned();
    crate::engine_inventory::install_engine_kind(&name)
        .ok_or((StatusCode::BAD_REQUEST, "Engine installation unavailable"))?;
    let root = crate::engine_inventory::managed_root().map_err(|_| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "Cannot resolve Infer engine storage",
        )
    })?;
    let checked_name = name.clone();
    let available = tokio::task::spawn_blocking(move || {
        crate::engine_inventory::discover_engines(&root)
            .iter()
            .any(|row| row.name == checked_name && available_action(row) == EngineAction::Install)
    })
    .await
    .map_err(|_| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "Engine inventory unavailable",
        )
    })?;
    if !available {
        return Err((
            StatusCode::CONFLICT,
            "Engine installation unavailable or already installed",
        ));
    }
    let job = EngineInstallation {
        id: crate::setup::generate_api_key(),
        name: name.clone(),
        operation: "install",
        status: "running",
        message: "Installing engine".into(),
        downloaded: None,
        total: None,
        stop: Arc::new(std::sync::atomic::AtomicBool::new(false)),
    };
    {
        let _guard = state.management_operation.lock().map_err(|_| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                "Infer management is unavailable",
            )
        })?;
        if matches!(
            state.model_downloads.status().phase.as_str(),
            "preparing" | "downloading" | "engine"
        ) {
            return Err((StatusCode::CONFLICT, "A model operation is already running"));
        }
        let mut current = state.engine_installation.lock().map_err(|_| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                "Engine installation status unavailable",
            )
        })?;
        if current.as_ref().is_some_and(|job| job.status == "running") {
            return Err((
                StatusCode::CONFLICT,
                "An engine installation is already running",
            ));
        }
        *current = Some(job.clone());
    }
    let status = state.engine_installation.clone();
    let inference = state.inference.clone();
    let stop = job.stop.clone();
    let events = engine_progress(&state, &job);
    tokio::spawn(async move {
        let worker_stop = stop.clone();
        let worker_name = name.clone();
        let result = tokio::task::spawn_blocking(move || {
            let stop = worker_stop;
            crate::inference::engines::download::with_cancellation(stop.clone(), || {
                crate::inference::engines::update::install_engine(
                    inference,
                    stop,
                    &worker_name,
                    events,
                )
            })
        })
        .await;
        if let Ok(mut current) = status.lock() {
            if let Some(job) = current.as_mut().filter(|job| job.name == name) {
                match result {
                    Ok(Ok(message)) => {
                        job.status = "completed";
                        job.message = message;
                    }
                    Err(error) => {
                        tracing::error!(engine = %name, %error, "Engine installation task failed");
                        job.status = "failed";
                        job.message = "Engine installation failed; check Infer logs".into();
                    }
                    Ok(Err(error)) => {
                        if stop.load(std::sync::atomic::Ordering::Relaxed) {
                            job.status = "cancelled";
                            job.message = "Engine installation cancelled".into();
                            return;
                        }
                        tracing::warn!(engine = %name, %error, "Engine installation failed");
                        job.status = "failed";
                        job.message = "Engine installation failed; check Infer logs".into();
                    }
                }
            }
        }
    });
    Ok((StatusCode::ACCEPTED, Json(job)))
}

pub(super) async fn engine_update(
    State(state): State<Arc<AppState>>,
    Path(name): Path<String>,
) -> Reply<Json<EngineInstallation>> {
    store(&state)?;
    let name = crate::engine_inventory::engine_id(&name);
    let current = state.engine_installation.lock().map_err(|_| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "Engine update status unavailable",
        )
    })?;
    current
        .as_ref()
        .filter(|job| job.name == name && job.operation == "update")
        .cloned()
        .map(Json)
        .ok_or((StatusCode::NOT_FOUND, "No engine update found"))
}

pub(super) async fn start_engine_update(
    State(state): State<Arc<AppState>>,
    Path(name): Path<String>,
) -> Reply<(StatusCode, Json<EngineInstallation>)> {
    store(&state)?;
    let name = crate::engine_inventory::engine_id(&name).to_owned();
    let root = crate::engine_inventory::managed_root().map_err(|_| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "Cannot resolve Infer engine storage",
        )
    })?;
    let checked_name = name.clone();
    let discovery_root = root.clone();
    let row = tokio::task::spawn_blocking(move || {
        crate::engine_inventory::discover_engines(&discovery_root)
            .into_iter()
            .find(|row| row.name == checked_name && available_action(row) == EngineAction::Update)
    })
    .await
    .map_err(|_| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "Engine inventory unavailable",
        )
    })?
    .ok_or((StatusCode::CONFLICT, "Engine update unavailable"))?;
    let job = EngineInstallation {
        id: crate::setup::generate_api_key(),
        name: name.clone(),
        operation: "update",
        status: "running",
        message: "Checking and updating engine".into(),
        downloaded: None,
        total: None,
        stop: Arc::new(std::sync::atomic::AtomicBool::new(false)),
    };
    {
        let _guard = state.management_operation.lock().map_err(|_| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                "Infer management is unavailable",
            )
        })?;
        if matches!(
            state.model_downloads.status().phase.as_str(),
            "preparing" | "downloading" | "engine"
        ) {
            return Err((StatusCode::CONFLICT, "A model operation is already running"));
        }
        let mut current = state.engine_installation.lock().map_err(|_| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                "Engine update status unavailable",
            )
        })?;
        if current.as_ref().is_some_and(|job| job.status == "running") {
            return Err((
                StatusCode::CONFLICT,
                "An engine operation is already running",
            ));
        }
        *current = Some(job.clone());
    }
    let status = state.engine_installation.clone();
    let inference = state.inference.clone();
    let stop = job.stop.clone();
    let events = engine_progress(&state, &job);
    tokio::spawn(async move {
        let worker_stop = stop.clone();
        let result = tokio::task::spawn_blocking(move || {
            let release = crate::engine_releases::check_latest_release(row.name)?;
            if worker_stop.load(std::sync::atomic::Ordering::Relaxed) {
                return Err("Engine update cancelled".into());
            }
            let mut engine = row;
            crate::engine_releases::apply_release(&mut engine, release, &root);
            match crate::engine_releases::engine_action(&engine) {
                crate::engine_releases::EngineAction::Update => {}
                crate::engine_releases::EngineAction::Unavailable(reason)
                    if matches!(
                        crate::engine_releases::release_status(&engine),
                        "Up to date" | "Ahead"
                    ) =>
                {
                    return Ok(reason);
                }
                crate::engine_releases::EngineAction::Unavailable(reason) => return Err(reason),
                crate::engine_releases::EngineAction::Install => {
                    return Err("Engine installation is required before updating".into());
                }
            }
            let stop = worker_stop;
            crate::inference::engines::download::with_cancellation(stop.clone(), || {
                crate::engine_releases::perform_update(inference, stop, engine, events)
            })
        })
        .await;
        if let Ok(mut current) = status.lock() {
            if let Some(job) = current
                .as_mut()
                .filter(|job| job.name == name && job.operation == "update")
            {
                match result {
                    Ok(Ok(message)) => {
                        job.status = "completed";
                        job.message = message;
                    }
                    Ok(Err(error)) => {
                        if stop.load(std::sync::atomic::Ordering::Relaxed) {
                            job.status = "cancelled";
                            job.message = "Engine update cancelled".into();
                            return;
                        }
                        tracing::warn!(engine = %name, %error, "Engine update failed");
                        job.status = "failed";
                        job.message = "Engine update failed; check Infer logs".into();
                    }
                    Err(error) => {
                        tracing::error!(engine = %name, %error, "Engine update task failed");
                        job.status = "failed";
                        job.message = "Engine update failed; check Infer logs".into();
                    }
                }
            }
        }
    });
    Ok((StatusCode::ACCEPTED, Json(job)))
}

#[derive(Serialize)]
pub(super) struct EngineRelease {
    latest: String,
    display_version: String,
    detail: String,
}

fn can_check_engine_release(name: &str) -> bool {
    if name == crate::inference::engines::speech::NAME {
        return crate::inference::engines::registry::speech_package().is_some();
    }
    if name == crate::inference::engines::trellis::NAME {
        return crate::inference::engines::registry::trellis_windows().is_some();
    }
    if name == "keyhole" {
        return crate::inference::engines::registry::keyhole_package().is_some();
    }
    if name == "basalt" {
        return crate::inference::engines::registry::basalt_package().is_some();
    }
    if name == crate::inference::engines::audio::unsloth::NAME {
        return crate::inference::engines::registry::preferred_audio().is_some();
    }
    if name == crate::inference::engines::sd_server::unsloth::NAME {
        return crate::inference::engines::registry::preferred_sd().is_some();
    }
    if name == crate::inference::engines::whisper::unsloth::NAME {
        return crate::inference::engines::registry::preferred_whisper().is_some();
    }
    crate::engine_inventory::supports_update(name)
}

pub(super) async fn check_engine_release(
    State(state): State<Arc<AppState>>,
    Path(name): Path<String>,
) -> Reply<Json<EngineRelease>> {
    store(&state)?;
    let name = crate::engine_inventory::engine_id(&name).to_owned();
    if !can_check_engine_release(&name) {
        return Err((
            StatusCode::BAD_REQUEST,
            "Release checks are unavailable for this engine",
        ));
    }
    static CHECKS: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(1);
    let permit = CHECKS.acquire().await.map_err(|_| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "Engine release checks have stopped",
        )
    })?;
    let checked_name = name.clone();
    let (release, display_version) = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        crate::engine_releases::check_latest_release(&name).map(|release| {
            let version = crate::engine_releases::display_release_version(
                &name,
                &release.tag,
                release.published_at.as_deref(),
            );
            (release, version)
        })
    })
    .await
    .map_err(|_| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "Engine release check failed",
        )
    })?
    .map_err(|error| {
        tracing::warn!("Engine release check failed: {error}");
        (
            StatusCode::BAD_GATEWAY,
            "Engine release check failed; retry later",
        )
    })?;
    state
        .checked_engine_versions
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .insert(checked_name, display_version.clone());
    Ok(Json(EngineRelease {
        latest: release.tag,
        display_version,
        detail: release.detail,
    }))
}

#[derive(Serialize)]
pub(super) struct EffectiveRoles {
    roles: std::collections::BTreeMap<String, String>,
}

pub(super) async fn roles(State(state): State<Arc<AppState>>) -> Reply<Json<EffectiveRoles>> {
    store(&state)?;
    let config = state.config();
    let mut roles = std::collections::BTreeMap::new();
    for model in &config.models {
        for role in &model.roles {
            roles
                .entry(role.to_ascii_lowercase())
                .or_insert_with(|| model.id.clone());
        }
    }
    for (role, id) in &config.roles {
        if config.models.iter().any(|model| model.id == *id) {
            roles.insert(role.clone(), id.clone());
        }
    }
    Ok(Json(EffectiveRoles { roles }))
}

fn store(state: &AppState) -> Reply<&CatalogStore> {
    let configured = state.config().server.effective_api_key();
    // Without a key anyone who reaches the port could change the catalog. The app's own window
    // does not come through the port.
    if !state.own_pages && configured.is_none() {
        return Err((
            StatusCode::FORBIDDEN,
            "Catalog management requires an API key",
        ));
    }
    state.management.as_deref().ok_or((
        StatusCode::NOT_IMPLEMENTED,
        "Catalog management is unavailable",
    ))
}

fn references_only(raw: &str) -> bool {
    let Ok(value) = serde_json::from_str::<serde_json::Value>(raw) else {
        return false;
    };
    value
        .get("models")
        .and_then(|v| v.as_array())
        .is_some_and(|models| {
            models.iter().all(|model| {
                let Some(remote) = model.get("remote").filter(|v| !v.is_null()) else {
                    return true;
                };
                remote
                    .get("api_key")
                    .and_then(|v| v.as_str())
                    .is_some_and(|key| {
                        key.starts_with("{{")
                            && key.ends_with("}}")
                            && key.len() > 4
                            && !key[2..key.len() - 2].contains(['{', '}'])
                    })
            })
        })
}

#[derive(Serialize)]
pub(super) struct CatalogSnapshot {
    #[serde(flatten)]
    document: CatalogDocument,
    blockers: std::collections::BTreeMap<String, String>,
    unsupported: Vec<(String, String)>,
}

pub(super) async fn read(State(state): State<Arc<AppState>>) -> Reply<Json<CatalogSnapshot>> {
    let document = read_document(&state)?;
    let models = state.config().models.clone();
    tokio::task::spawn_blocking(move || {
        use crate::{config::EngineKind, engine_inventory as engines};
        let available = engines::managed_root()
            .ok()
            .map(|root| engines::installed_engine_kinds(&root));
        let mut blockers = std::collections::BTreeMap::new();
        for m in models.iter().filter(|m| m.is_local()) {
            let plan = m.engine_plan();
            let issue = if let Some(reason) = super::unavailable_reason(m, false) {
                reason
            // Upscalers run sd-cli, which the check above has already looked for.
            } else if (m.modality == crate::config::Modality::ImageUpscale
                && plan.contains(&EngineKind::SdServer))
                || plan.iter().any(|kind| {
                    matches!(kind, EngineKind::Gnm | EngineKind::SherpaOnnx)
                        || available.as_ref().is_some_and(|list| list.contains(kind))
                })
            {
                continue;
            } else if available.is_none() {
                "Cannot verify engine storage".into()
            } else {
                format!(
                    "No installed engine for {}",
                    plan.iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join(" / ")
                )
            };
            blockers.insert(m.id.clone(), issue);
        }
        Json(CatalogSnapshot {
            document,
            blockers,
            unsupported: crate::model_registry::unsupported_entries().unwrap_or_default(),
        })
    })
    .await
    .map_err(|_| (StatusCode::INTERNAL_SERVER_ERROR, "Inventory unavailable"))
}

fn read_document(state: &AppState) -> Reply<CatalogDocument> {
    let store = store(state)?;
    let _guard = store
        .lock
        .lock()
        .map_err(|_| (StatusCode::INTERNAL_SERVER_ERROR, "Catalog unavailable"))?;
    let bytes = crate::model_registry::read_regular(&store.catalog)
        .ok()
        .flatten()
        .ok_or((StatusCode::INTERNAL_SERVER_ERROR, "Cannot read catalog"))?;
    if bytes.len() > 1_048_576 {
        return Err((
            StatusCode::PAYLOAD_TOO_LARGE,
            "Catalog is too large to edit",
        ));
    }
    let raw = std::str::from_utf8(&bytes)
        .map_err(|_| (StatusCode::UNPROCESSABLE_ENTITY, "Catalog is not UTF-8"))?;
    let catalog = crate::config::profile_catalog(raw, false)
        .map_err(|_| (StatusCode::UNPROCESSABLE_ENTITY, "Invalid catalog JSON"))?;
    if !references_only(&catalog) {
        return Err((
            StatusCode::UNPROCESSABLE_ENTITY,
            "Catalog contains inline credentials or invalid JSON",
        ));
    }
    Ok(CatalogDocument {
        revision: crate::catalog_management::revision(&bytes),
        catalog,
    })
}

pub(super) async fn write(
    State(state): State<Arc<AppState>>,
    Json(document): Json<CatalogDocument>,
) -> Reply<Json<CatalogDocument>> {
    let store = store(&state)?;
    if document.catalog.len() > 1_048_576 || !references_only(&document.catalog) {
        return Err((
            StatusCode::UNPROCESSABLE_ENTITY,
            "Invalid catalog or inline credentials",
        ));
    }
    let _guard = store
        .lock
        .lock()
        .map_err(|_| (StatusCode::INTERNAL_SERVER_ERROR, "Catalog unavailable"))?;
    let current = crate::model_registry::read_regular(&store.catalog)
        .ok()
        .flatten()
        .ok_or((StatusCode::INTERNAL_SERVER_ERROR, "Cannot read catalog"))?;
    let catalog = merge_worker_catalog(&current, &document.catalog).map_err(|_| {
        (
            StatusCode::UNPROCESSABLE_ENTITY,
            "Worker catalogs accept local models only",
        )
    })?;
    commit(store, &current, &document.revision, &catalog)?;
    Ok(Json(CatalogDocument {
        revision: crate::catalog_management::revision(catalog.as_bytes()),
        catalog: document.catalog,
    }))
}

fn merge_worker_catalog(current: &[u8], worker: &str) -> anyhow::Result<String> {
    let local = crate::config::profile_catalog(worker, false)?;
    anyhow::ensure!(local == worker, "Worker update contains remote models");
    let current = std::str::from_utf8(current)?;
    let remote = crate::config::profile_catalog(current, true)?;
    let remote: serde_json::Value = serde_json::from_str(&remote)?;
    let models = remote["models"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("Invalid catalog"))?;
    if models.is_empty() {
        return Ok(worker.to_owned());
    }
    let mut merged: serde_json::Value = serde_json::from_str(worker)?;
    let local = merged["models"]
        .as_array_mut()
        .ok_or_else(|| anyhow::anyhow!("Invalid catalog"))?;
    for model in models {
        anyhow::ensure!(
            !local.iter().any(|entry| entry["id"] == model["id"]),
            "Conflicting remote model ID"
        );
        local.push(model.clone());
    }
    for field in ["roles", "aliases"] {
        if let Some(items) = remote[field].as_object() {
            if merged.get(field).is_none() {
                merged[field] = serde_json::json!({});
            }
            if let Some(merged_items) = merged[field].as_object_mut() {
                for (key, value) in items {
                    merged_items
                        .entry(key.clone())
                        .or_insert_with(|| value.clone());
                }
            }
        }
    }
    Ok(serde_json::to_string_pretty(&merged)?)
}

fn commit(store: &CatalogStore, current: &[u8], revision: &str, catalog: &str) -> Reply<()> {
    use std::io::Write;
    if crate::catalog_management::revision(current) != revision {
        return Err((
            StatusCode::CONFLICT,
            "Catalog changed; reload before saving",
        ));
    }
    let server = std::fs::read_to_string(&store.server).map_err(|_| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "Cannot read server configuration",
        )
    })?;
    let env_path = store
        .server
        .parent()
        .and_then(|p| p.parent())
        .map(|p| p.join(".env"));
    let mut variables = std::collections::HashMap::new();
    if let Some(path) = env_path.filter(|p| p.exists()) {
        for entry in dotenvy::from_path_iter(path).map_err(|_| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                "Cannot read Infer environment",
            )
        })? {
            let (key, value) = entry.map_err(|_| {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "Invalid Infer environment",
                )
            })?;
            variables.insert(key, value);
        }
    }
    let worker_catalog = crate::config::profile_catalog(catalog, false)
        .map_err(|_| (StatusCode::UNPROCESSABLE_ENTITY, "Invalid catalog JSON"))?;
    crate::catalog_management::validate_update(
        current,
        revision,
        &server,
        &worker_catalog,
        &|key| {
            std::env::var(key)
                .ok()
                .or_else(|| variables.get(key).cloned())
        },
    )
    .map_err(|_| {
        (
            StatusCode::UNPROCESSABLE_ENTITY,
            "Catalog validation failed",
        )
    })?;
    let parent = store
        .catalog
        .parent()
        .ok_or((StatusCode::INTERNAL_SERVER_ERROR, "Invalid catalog path"))?;
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|_| (StatusCode::INTERNAL_SERVER_ERROR, "Clock error"))?
        .as_nanos();
    let temp = parent.join(format!(".catalog-{}-{stamp}.tmp", std::process::id()));
    let backup = parent.join(format!(".catalog-{}-{stamp}.backup", std::process::id()));
    let result = (|| -> anyhow::Result<()> {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp)?;
        file.write_all(catalog.as_bytes())?;
        file.sync_all()?;
        drop(file);
        if crate::model_registry::read_regular(&store.catalog)?.as_deref() != Some(current) {
            anyhow::bail!("catalog changed");
        }
        crate::model_registry::move_no_replace(&store.catalog, &backup)?;
        let publish = (|| -> anyhow::Result<()> {
            anyhow::ensure!(
                crate::model_registry::read_regular(&backup)?.as_deref() == Some(current),
                "catalog changed during save"
            );
            crate::model_registry::move_no_replace(&temp, &store.catalog)?;
            Ok(())
        })();
        if let Err(error) = publish {
            if crate::model_registry::move_no_replace(&backup, &store.catalog).is_err() {
                return Err(error.context(format!(
                    "Previous catalog preserved at {}",
                    backup.display()
                )));
            }
            return Err(error);
        }
        Ok(())
    })();
    if let Err(error) = result {
        tracing::warn!(%error, "Catalog replacement failed");
        let _ = std::fs::remove_file(&temp);
        return Err((
            StatusCode::CONFLICT,
            "Catalog could not be saved; reload and retry",
        ));
    }
    Ok(())
}

#[derive(Serialize)]
pub(super) struct Removal {
    revision: String,
    removed: Vec<String>,
    failed: Vec<String>,
}

/// Every text in a JSON value.
pub(crate) fn strings(value: &serde_json::Value, out: &mut Vec<String>) {
    match value {
        serde_json::Value::String(text) => out.push(text.clone()),
        serde_json::Value::Array(items) => items.iter().for_each(|item| strings(item, out)),
        serde_json::Value::Object(map) => map.values().for_each(|item| strings(item, out)),
        _ => {}
    }
}

pub(super) async fn remove_model(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Reply<Json<Removal>> {
    store(&state)?;
    if !crate::model_registry::valid_model_id(&id) {
        return Err((StatusCode::BAD_REQUEST, "Invalid model ID"));
    }
    let registered = crate::model_registry::bundled()
        .ok()
        .and_then(|models| crate::model_registry::resolve_installable_model(&models, &id))
        .ok_or((
            StatusCode::UNPROCESSABLE_ENTITY,
            "Only reviewed registry models can be removed",
        ))?;
    tokio::task::spawn_blocking(move || {
        let store = store(&state)?;
        let _guard = removal_guard(&state)?;
        if let Ok(root) = crate::engine_inventory::managed_root()
            && let Some(reason) = locked_models(&root, &store.server)
        {
            return Err((StatusCode::CONFLICT, reason));
        }
        state
            .inference
            .unload_model(&id)
            .map_err(|e| residency_error(&e))?;
        // Hold the runtime registry while removing the catalog entry and files
        // so a new inference request cannot reopen the bundle.
        let mut registry = state.inference.registry.lock().map_err(|_| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                "Model registry unavailable",
            )
        })?;
        if registry.loading.contains_key(&id) || registry.engines.contains_key(&id) {
            return Err((StatusCode::CONFLICT, "Model is busy; retry shortly"));
        }
        let result = remove_with(store, &id, &registered)?;
        registry.config.models.retain(|model| model.id != id);
        drop(registry);
        state
            .config
            .write()
            .unwrap_or_else(|err| err.into_inner())
            .models
            .retain(|model| model.id != id);
        Ok(result)
    })
    .await
    .map_err(|_| (StatusCode::INTERNAL_SERVER_ERROR, "Model removal failed"))?
}

fn removal_guard(state: &AppState) -> Reply<std::sync::MutexGuard<'_, ()>> {
    let guard = state.management_operation.lock().map_err(|_| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "Infer management is unavailable",
        )
    })?;
    let engine = state.engine_installation.lock().map_err(|_| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "Engine operation status unavailable",
        )
    })?;
    if engine.as_ref().is_some_and(|job| job.status == "running")
        || matches!(
            state.model_downloads.status().phase.as_str(),
            "preparing" | "downloading" | "engine" | "checking"
        )
    {
        return Err((StatusCode::CONFLICT, "An install or update is running"));
    }
    Ok(guard)
}

pub(super) async fn remove_engine(
    State(state): State<Arc<AppState>>,
    Path(name): Path<String>,
) -> Reply<StatusCode> {
    store(&state)?;
    tokio::task::spawn_blocking(move || {
        use crate::engine_inventory::{
            bin_dir, discover_engines, engine_id, install_engine_kind, managed_root,
        };
        let _guard = removal_guard(&state)?;
        let name = engine_id(&name);
        let kind = install_engine_kind(name).ok_or((
            StatusCode::UNPROCESSABLE_ENTITY,
            "This engine cannot be uninstalled",
        ))?;
        let root = managed_root().map_err(|_| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                "Cannot resolve Infer engine storage",
            )
        })?;
        let row = discover_engines(&root)
            .into_iter()
            .find(|row| row.name == name && row.installed && row.managed)
            .ok_or((
                StatusCode::NOT_FOUND,
                "No managed installation for this engine",
            ))?;
        let _reservation = state.inference.try_reserve_engine_update(kind).ok_or((
            StatusCode::CONFLICT,
            "Engine is in use; unload its models first",
        ))?;
        crate::inference::engines::update::remove_managed_bundle(&bin_dir(&root), &row.path)
            .map_err(|error| {
                tracing::warn!(engine = name, %error, "Engine removal failed");
                (StatusCode::CONFLICT, "Engine bundle could not be removed")
            })?;
        Ok(StatusCode::NO_CONTENT)
    })
    .await
    .map_err(|_| (StatusCode::INTERNAL_SERVER_ERROR, "Engine removal failed"))?
}

fn remove_with(
    store: &CatalogStore,
    id: &str,
    registered: &crate::model_registry::LocalModel,
) -> Reply<Json<Removal>> {
    let _guard = store
        .lock
        .lock()
        .map_err(|_| (StatusCode::INTERNAL_SERVER_ERROR, "Catalog unavailable"))?;
    let current = crate::model_registry::read_regular(&store.catalog)
        .ok()
        .flatten()
        .ok_or((StatusCode::INTERNAL_SERVER_ERROR, "Cannot read catalog"))?;
    let mut catalog: serde_json::Value = serde_json::from_slice(&current)
        .map_err(|_| (StatusCode::UNPROCESSABLE_ENTITY, "Invalid catalog"))?;
    let models = catalog
        .get("models")
        .and_then(|value| value.as_array())
        .ok_or((StatusCode::UNPROCESSABLE_ENTITY, "Invalid catalog"))?;
    let index = models
        .iter()
        .position(|model| model.get("id").and_then(|value| value.as_str()) == Some(id))
        .ok_or((StatusCode::NOT_FOUND, "Model is not installed"))?;
    let is_adapter = registered
        .catalog
        .as_ref()
        .is_some_and(|catalog| catalog.image_adapter.is_some());
    let path = if is_adapter {
        models[index].pointer("/extra/lora/0/path")
    } else {
        models[index].pointer("/local/path")
    }
    .and_then(serde_json::Value::as_str)
    .map(std::path::PathBuf::from)
    .filter(|path| path.is_absolute())
    .ok_or((
        StatusCode::UNPROCESSABLE_ENTITY,
        "Model has no managed local files",
    ))?;
    for key in ["roles", "aliases"] {
        if catalog
            .get(key)
            .and_then(|value| value.as_object())
            .is_some_and(|map| map.values().any(|value| value.as_str() == Some(id)))
        {
            return Err((
                StatusCode::CONFLICT,
                "Model is used by a role or alias; choose another model first",
            ));
        }
    }
    let server_before = crate::model_registry::read_regular(&store.server).map_err(|_| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "Cannot read server config",
        )
    })?;
    let root = store
        .server
        .parent()
        .and_then(|parent| parent.parent())
        .and_then(|root| {
            crate::model_registry::model_install_root(root, server_before.as_deref()).ok()
        })
        .and_then(|root| std::fs::canonicalize(root).ok())
        .ok_or((
            StatusCode::INTERNAL_SERVER_ERROR,
            "Cannot find model storage",
        ))?;
    let model_dir = path
        .parent()
        .and_then(|dir| std::fs::canonicalize(dir).ok())
        .filter(|dir| dir.starts_with(&root) && *dir != root)
        .ok_or((
            StatusCode::UNPROCESSABLE_ENTITY,
            "Model files are outside managed storage",
        ))?;
    if is_adapter
        && registered
            .install_dir
            .as_deref()
            .is_none_or(|directory| root.join(directory) != model_dir)
    {
        return Err((
            StatusCode::UNPROCESSABLE_ENTITY,
            "Adapter is outside its managed install directory",
        ));
    }
    let mut shared = Vec::new();
    for (position, model) in models.iter().enumerate() {
        if position != index {
            strings(model, &mut shared);
        }
    }
    let files: std::collections::BTreeSet<_> = registered
        .versions
        .values()
        .flat_map(|version| version.files.iter())
        .map(|file| {
            (
                crate::model_registry::bundle_path(&model_dir, file),
                file.sha256.to_ascii_lowercase(),
                file.id.clone(),
            )
        })
        .collect();
    if let Some(models) = catalog
        .get_mut("models")
        .and_then(|value| value.as_array_mut())
    {
        models.remove(index);
    }
    let text = crate::schema::render_catalog(&catalog)
        .map_err(|_| (StatusCode::INTERNAL_SERVER_ERROR, "Invalid catalog"))?;
    let revision = crate::catalog_management::revision(&current);
    commit(store, &current, &revision, &text)?;
    let mut removed = Vec::new();
    let mut failed = Vec::new();
    for (target, sha, file_id) in files {
        let name = target
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        let shared_file = shared
            .iter()
            .any(|value| std::path::Path::new(value) == target);
        let staged = target
            .parent()
            .map(|parent| parent.join(format!(".rune-model-download-{file_id}-{sha}.part")));
        if let Some(staged) = staged {
            let _ = std::fs::remove_file(staged);
        }
        let regular = std::fs::symlink_metadata(&target)
            .is_ok_and(|meta| meta.is_file() && !meta.file_type().is_symlink());
        if shared_file || !regular {
            continue;
        }
        match std::fs::remove_file(&target) {
            Ok(()) => removed.push(name),
            Err(_) => failed.push(name),
        }
    }
    let _ = std::fs::remove_dir(model_dir.join("text_encoder"));
    let leftovers: Vec<_> = std::fs::read_dir(&model_dir)
        .map(|entries| entries.flatten().map(|entry| entry.file_name()).collect())
        .unwrap_or_default();
    if leftovers
        .iter()
        .all(|name| name == ".rune-model-install.lock")
    {
        let _ = std::fs::remove_file(model_dir.join(".rune-model-install.lock"));
        let _ = std::fs::remove_dir(&model_dir);
    }
    Ok(Json(Removal {
        revision: crate::catalog_management::revision(text.as_bytes()),
        removed,
        failed,
    }))
}

#[derive(Serialize)]
pub(super) struct Residency {
    changed: bool,
}

fn residency_error(message: &str) -> (StatusCode, &'static str) {
    if message == crate::inference::engines::speech::LIVE_ONLY {
        (
            StatusCode::UNPROCESSABLE_ENTITY,
            crate::inference::engines::speech::LIVE_ONLY,
        )
    } else if message.contains("exact local model") {
        (StatusCode::UNPROCESSABLE_ENTITY, "Select a local model")
    } else if message == crate::inference::BUSY
        || message.contains("still loading")
        || message.contains("in use")
    {
        (StatusCode::CONFLICT, "Model is busy; retry shortly")
    } else {
        (StatusCode::BAD_GATEWAY, "Model could not be changed")
    }
}

/// Unlike a client's request, this answers the owner, so a failure says why.
pub(super) async fn load_model(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Result<Json<Residency>, (StatusCode, String)> {
    let plain = |(status, message): (StatusCode, &'static str)| (status, message.to_owned());
    store(&state).map_err(plain)?;
    let inference = state.inference.clone();
    tokio::task::spawn_blocking(move || inference.load_model(&id))
        .await
        .map_err(|_| plain((StatusCode::INTERNAL_SERVER_ERROR, "Load was interrupted")))?
        .map_err(|message| match residency_error(&message) {
            (StatusCode::BAD_GATEWAY, _) => (
                StatusCode::BAD_GATEWAY,
                format!(
                    "Could not load: {}",
                    message.chars().take(600).collect::<String>()
                ),
            ),
            known => plain(known),
        })?;
    Ok(Json(Residency { changed: true }))
}

pub(super) async fn unload_model(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Reply<Json<Residency>> {
    store(&state)?;
    let inference = state.inference.clone();
    let changed = tokio::task::spawn_blocking(move || inference.unload_model(&id))
        .await
        .map_err(|_| (StatusCode::INTERNAL_SERVER_ERROR, "Unload was interrupted"))?
        .map_err(|message| residency_error(&message))?;
    Ok(Json(Residency { changed }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        body::{Body, to_bytes},
        extract::Request,
    };
    use tower::ServiceExt;

    #[test]
    fn rejects_inline_provider_credentials() {
        assert!(!references_only(
            r#"{"models":[{"remote":{"api_key":"secret"}}]}"#
        ));
        assert!(references_only(
            r#"{"models":[{"remote":{"api_key":"{{PROVIDER_KEY}}"}}]}"#
        ));
        assert!(!references_only(
            r#"{"models":[{"remote":{"api_key":"{{KEY}}suffix"}}]}"#
        ));
    }

    #[tokio::test]
    async fn effective_roles_use_running_config_and_require_authentication() {
        let mut config = crate::config::ModelRegistry::new();
        config.server.api_key = Some("test-key".into());
        for (id, roles) in [("first", vec!["voice"]), ("second", vec!["VOICE"])] {
            let entry: crate::schema::ModelEntry = serde_json::from_value(serde_json::json!({
                "id": id, "name": id, "modality": "Text", "roles": roles,
                "engine": {"supported": ["llama-server"]}, "local": {"path": "model.gguf"}
            }))
            .unwrap();
            config.models.push(entry.try_into().unwrap());
        }
        config.roles.insert("agent".into(), "second".into());
        config.roles.insert("voice".into(), "second".into());
        let mut state = AppState::new(
            Arc::new(crate::inference::AppState::new(&config)),
            config.clone(),
        );
        state.management = Some(Arc::new(CatalogStore::new(
            "unused-server".into(),
            "unused-catalog".into(),
        )));
        let router = crate::api::create_router(state.clone());
        let request = |authorized| {
            let builder = Request::builder().uri("/v1/management/roles");
            let builder = if authorized {
                builder.header("authorization", "Bearer test-key")
            } else {
                builder
            };
            builder.body(Body::empty()).unwrap()
        };
        assert_eq!(
            router
                .clone()
                .oneshot(request(false))
                .await
                .unwrap()
                .status(),
            StatusCode::UNAUTHORIZED
        );
        let response = router.clone().oneshot(request(true)).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body: serde_json::Value =
            serde_json::from_slice(&to_bytes(response.into_body(), 8192).await.unwrap()).unwrap();
        assert_eq!(
            body,
            serde_json::json!({"roles":{"agent":"second","voice":"second"}})
        );
        config.roles.remove("voice");
        config.roles.remove("agent");
        state.reload_catalog(config);
        let response = router.oneshot(request(true)).await.unwrap();
        let body: serde_json::Value =
            serde_json::from_slice(&to_bytes(response.into_body(), 8192).await.unwrap()).unwrap();
        assert_eq!(body, serde_json::json!({"roles":{"voice":"first"}}));
    }

    #[tokio::test]
    async fn model_download_and_scan_require_auth_and_reject_invalid_requests() {
        let mut config = crate::config::ModelRegistry::new();
        config.server.api_key = Some("test-key".into());
        let mut state = AppState::new(Arc::new(crate::inference::AppState::new(&config)), config);
        state.management = Some(Arc::new(CatalogStore::new(
            "unused-server".into(),
            "unused-catalog".into(),
        )));
        let jobs = state.engine_installation.clone();
        let router = crate::api::create_router(state);
        let request = |method: &str, path: &str, authorized: bool, body: &str| {
            let builder = Request::builder()
                .method(method)
                .uri(path)
                .header("content-type", "application/json");
            let builder = if authorized {
                builder.header("authorization", "Bearer test-key")
            } else {
                builder
            };
            builder.body(Body::from(body.to_owned())).unwrap()
        };
        assert_eq!(
            router
                .clone()
                .oneshot(request("GET", "/v1/management/model-download", false, ""))
                .await
                .unwrap()
                .status(),
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            router
                .clone()
                .oneshot(request(
                    "POST",
                    "/v1/management/model-scan",
                    false,
                    r#"{"directory":"relative"}"#
                ))
                .await
                .unwrap()
                .status(),
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            router
                .clone()
                .oneshot(request(
                    "POST",
                    "/v1/management/model-scan",
                    true,
                    r#"{"directory":"relative"}"#
                ))
                .await
                .unwrap()
                .status(),
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            router
                .clone()
                .oneshot(request(
                    "POST",
                    "/v1/management/model-download",
                    true,
                    r#"{"id":"missing","revision":"x","manifest":"x"}"#
                ))
                .await
                .unwrap()
                .status(),
            StatusCode::CONFLICT
        );
        let response = router
            .clone()
            .oneshot(request("GET", "/v1/management/model-download", true, ""))
            .await
            .unwrap();
        let status: serde_json::Value =
            serde_json::from_slice(&to_bytes(response.into_body(), 65536).await.unwrap()).unwrap();
        assert_eq!(status["phase"], "");
        *jobs.lock().unwrap() = Some(EngineInstallation {
            id: crate::setup::generate_api_key(),
            name: "needle".into(),
            operation: "update",
            status: "running",
            message: "Updating".into(),
            downloaded: None,
            total: None,
            stop: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        });
        let blocked = router
            .clone()
            .oneshot(request(
                "POST",
                "/v1/management/model-download",
                true,
                r#"{"id":"missing","revision":"x","manifest":"x"}"#,
            ))
            .await
            .unwrap();
        assert_eq!(blocked.status(), StatusCode::CONFLICT);
        assert!(
            String::from_utf8_lossy(&to_bytes(blocked.into_body(), 1024).await.unwrap())
                .contains("engine operation")
        );
        assert_eq!(
            router
                .oneshot(request("DELETE", "/v1/management/model-download", true, ""))
                .await
                .unwrap()
                .status(),
            StatusCode::OK
        );
    }

    #[tokio::test]
    async fn model_candidates_require_auth_and_validate_purpose() {
        let mut config = crate::config::ModelRegistry::new();
        config.server.api_key = Some("test-key".into());
        let mut state = AppState::new(Arc::new(crate::inference::AppState::new(&config)), config);
        state.management = Some(Arc::new(CatalogStore::new(
            "unused-server".into(),
            "unused-catalog".into(),
        )));
        let router = crate::api::create_router(state);
        let request = |query: &str, authorized: bool| {
            let builder = Request::builder().uri(format!("/v1/management/model-candidates{query}"));
            let builder = if authorized {
                builder.header("authorization", "Bearer test-key")
            } else {
                builder
            };
            builder.body(Body::empty()).unwrap()
        };
        assert_eq!(
            router
                .clone()
                .oneshot(request("", false))
                .await
                .unwrap()
                .status(),
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            router
                .clone()
                .oneshot(request("?purpose=unknown", true))
                .await
                .unwrap()
                .status(),
            StatusCode::BAD_REQUEST
        );
        let response = router
            .oneshot(request("?purpose=computer-use", true))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body: serde_json::Value =
            serde_json::from_slice(&to_bytes(response.into_body(), 1_000_000).await.unwrap())
                .unwrap();
        assert!(
            body.as_array()
                .is_some_and(|candidates| !candidates.is_empty())
        );
    }

    #[tokio::test]
    async fn engine_inventory_requires_authentication_and_reports_entries() {
        let mut config = crate::config::ModelRegistry::new();
        config.server.api_key = Some("test-key".into());
        let mut state = AppState::new(Arc::new(crate::inference::AppState::new(&config)), config);
        state.management = Some(Arc::new(CatalogStore::new(
            "unused-server".into(),
            "unused-catalog".into(),
        )));
        let jobs = state.engine_installation.clone();
        let checked_versions = state.checked_engine_versions.clone();
        let router = crate::api::create_router(state);
        let request = |authorized| {
            let builder = Request::builder().uri("/v1/management/engines");
            let builder = if authorized {
                builder.header("authorization", "Bearer test-key")
            } else {
                builder
            };
            builder.body(Body::empty()).unwrap()
        };
        assert_eq!(
            router
                .clone()
                .oneshot(request(false))
                .await
                .unwrap()
                .status(),
            StatusCode::UNAUTHORIZED
        );
        let inventory = router.clone().oneshot(request(true)).await.unwrap();
        assert_eq!(inventory.status(), StatusCode::OK);
        let body: serde_json::Value =
            serde_json::from_slice(&to_bytes(inventory.into_body(), 65536).await.unwrap()).unwrap();
        let engines = body["engines"].as_array().unwrap();
        assert!(
            engines
                .iter()
                .all(|row| row["available_display_version"] != "Checking…")
        );
        if let Ok(runtime) = crate::inference::engines::registry::needle_runtime() {
            let needle = engines.iter().find(|row| row["name"] == "needle").unwrap();
            assert_eq!(needle["available_display_version"], runtime.version);
        }
        for (id, name) in [
            ("llama-server", "llama-cpp"),
            (UNSLOTH_NAME, "llama-cpp-unsloth"),
            ("llama-server-prism", "llama-cpp-prism"),
            ("sd-server", "sd-cpp"),
            (
                crate::inference::engines::sd_server::unsloth::NAME,
                "sd-cpp-unsloth",
            ),
        ] {
            let entries = engines
                .iter()
                .filter(|entry| entry["name"] == id)
                .collect::<Vec<_>>();
            assert_eq!(entries.len(), 1);
            assert_eq!(entries[0]["display_name"], name);
        }
        let release_request = |authorized: bool, name: &str| {
            let builder = Request::builder()
                .method("POST")
                .uri(format!("/v1/management/engines/{name}/release-check"));
            let builder = if authorized {
                builder.header("authorization", "Bearer test-key")
            } else {
                builder
            };
            builder.body(Body::empty()).unwrap()
        };
        assert_eq!(
            router
                .clone()
                .oneshot(release_request(false, "needle"))
                .await
                .unwrap()
                .status(),
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            router
                .clone()
                .oneshot(release_request(true, "encoder"))
                .await
                .unwrap()
                .status(),
            StatusCode::BAD_REQUEST
        );
        if let Ok(runtime) = crate::inference::engines::registry::needle_runtime() {
            let checked = router
                .clone()
                .oneshot(release_request(true, "needle"))
                .await
                .unwrap();
            assert_eq!(checked.status(), StatusCode::OK);
            assert_eq!(
                checked_versions.lock().unwrap().get("needle"),
                Some(&runtime.version)
            );
        }
        let installation_request = |method: &str, authorized: bool, name: &str| {
            let builder = Request::builder()
                .method(method)
                .uri(format!("/v1/management/engines/{name}/installation"));
            let builder = if authorized {
                builder.header("authorization", "Bearer test-key")
            } else {
                builder
            };
            builder.body(Body::empty()).unwrap()
        };
        assert_eq!(
            router
                .clone()
                .oneshot(installation_request("POST", false, "needle"))
                .await
                .unwrap()
                .status(),
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            router
                .clone()
                .oneshot(installation_request("POST", true, "encoder"))
                .await
                .unwrap()
                .status(),
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            router
                .clone()
                .oneshot(installation_request("GET", true, "needle"))
                .await
                .unwrap()
                .status(),
            StatusCode::NOT_FOUND
        );
        *jobs.lock().unwrap() = Some(EngineInstallation {
            id: crate::setup::generate_api_key(),
            name: "llama-server".into(),
            operation: "install",
            status: "running",
            message: "Installing engine".into(),
            downloaded: None,
            total: None,
            stop: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        });
        assert_eq!(
            router
                .clone()
                .oneshot(installation_request("GET", true, "llama-server"))
                .await
                .unwrap()
                .status(),
            StatusCode::OK
        );
        assert_eq!(
            router
                .clone()
                .oneshot(installation_request("DELETE", false, "needle"))
                .await
                .unwrap()
                .status(),
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            router
                .clone()
                .oneshot(installation_request("DELETE", true, "other"))
                .await
                .unwrap()
                .status(),
            StatusCode::NOT_FOUND
        );
        let cancelled = router
            .clone()
            .oneshot(installation_request("DELETE", true, "llama-cpp"))
            .await
            .unwrap();
        assert_eq!(cancelled.status(), StatusCode::OK);
        assert!(
            jobs.lock()
                .unwrap()
                .as_ref()
                .unwrap()
                .stop
                .load(std::sync::atomic::Ordering::Relaxed)
        );
        let body: serde_json::Value =
            serde_json::from_slice(&to_bytes(cancelled.into_body(), 65536).await.unwrap()).unwrap();
        assert_eq!(body["status"], "running");
        assert!(body["message"].as_str().unwrap().contains("Cancelling"));
        assert_eq!(
            router
                .clone()
                .oneshot(installation_request("POST", true, "needle"))
                .await
                .unwrap()
                .status(),
            StatusCode::CONFLICT
        );
        let update_request = |method: &str, authorized: bool, name: &str| {
            let builder = Request::builder()
                .method(method)
                .uri(format!("/v1/management/engines/{name}/update"));
            let builder = if authorized {
                builder.header("authorization", "Bearer test-key")
            } else {
                builder
            };
            builder.body(Body::empty()).unwrap()
        };
        assert_eq!(
            router
                .clone()
                .oneshot(update_request("POST", false, "needle"))
                .await
                .unwrap()
                .status(),
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            router
                .clone()
                .oneshot(update_request("POST", true, "encoder"))
                .await
                .unwrap()
                .status(),
            StatusCode::CONFLICT
        );
        assert_eq!(
            router
                .clone()
                .oneshot(update_request("GET", true, "needle"))
                .await
                .unwrap()
                .status(),
            StatusCode::NOT_FOUND
        );
        *jobs.lock().unwrap() = Some(EngineInstallation {
            id: crate::setup::generate_api_key(),
            name: "needle".into(),
            operation: "update",
            status: "running",
            message: "Updating engine".into(),
            downloaded: None,
            total: None,
            stop: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        });
        assert_eq!(
            router
                .clone()
                .oneshot(update_request("GET", true, "needle"))
                .await
                .unwrap()
                .status(),
            StatusCode::OK
        );
        let transfer_status = router
            .clone()
            .oneshot(
                Request::get("/v1/management/transfers")
                    .header("authorization", "Bearer test-key")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(transfer_status.status(), StatusCode::OK);
        let body: serde_json::Value = serde_json::from_slice(
            &axum::body::to_bytes(transfer_status.into_body(), 65536)
                .await
                .unwrap(),
        )
        .unwrap();
        let id = body["engine"]["id"].as_str().unwrap();
        for (target, expected) in [("stale", StatusCode::CONFLICT), (id, StatusCode::ACCEPTED)] {
            let result = router
                .clone()
                .oneshot(
                    Request::delete(format!("/v1/management/transfers/{target}"))
                        .header("authorization", "Bearer test-key")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(result.status(), expected);
            assert_eq!(
                jobs.lock()
                    .unwrap()
                    .as_ref()
                    .unwrap()
                    .stop
                    .load(std::sync::atomic::Ordering::Relaxed),
                target == id
            );
        }
        assert_eq!(
            router
                .clone()
                .oneshot(update_request("DELETE", true, "needle"))
                .await
                .unwrap()
                .status(),
            StatusCode::OK
        );
        assert!(
            jobs.lock()
                .unwrap()
                .as_ref()
                .unwrap()
                .stop
                .load(std::sync::atomic::Ordering::Relaxed)
        );
        jobs.lock().unwrap().as_mut().unwrap().status = "completed";
        assert_eq!(
            router
                .clone()
                .oneshot(update_request("DELETE", true, "needle"))
                .await
                .unwrap()
                .status(),
            StatusCode::CONFLICT
        );
        assert_eq!(
            router
                .clone()
                .oneshot(installation_request("GET", true, "needle"))
                .await
                .unwrap()
                .status(),
            StatusCode::NOT_FOUND
        );
        let response = router.oneshot(request(true)).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body: serde_json::Value =
            serde_json::from_slice(&to_bytes(response.into_body(), 32768).await.unwrap()).unwrap();
        let engines = body["engines"].as_array().unwrap();
        assert!(engines.iter().any(|item| item["name"] == "onnx"));
        assert!(!engines.iter().any(|item| item["name"] == "encoder"));
    }

    #[tokio::test]
    #[ignore = "requires an isolated RUNE_HOME and network access"]
    async fn managed_needle_update_reports_current_without_replacing_binary() {
        let root = crate::engine_inventory::managed_root().unwrap();
        let config = crate::config::ModelRegistry::new();
        let inference = Arc::new(crate::inference::AppState::new(&config));
        let installer_state = inference.clone();
        tokio::task::spawn_blocking(move || {
            let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
            crate::inference::engines::update::install_engine(
                installer_state,
                stop,
                "needle",
                Arc::new(|_| {}),
            )
            .unwrap();
        })
        .await
        .unwrap();
        let binary = root.join("bin/needle").join(if cfg!(windows) {
            "needle.exe"
        } else {
            "needle"
        });
        let before = crate::inference::engines::download::file_sha256(&binary).unwrap();
        let runtime = crate::inference::engines::registry::needle_runtime().unwrap();
        let events = Arc::new(|_| {});
        let current = crate::inference::engines::update::update_needle(
            inference.clone(),
            Arc::new(std::sync::atomic::AtomicBool::new(false)),
            format!("revision {}", runtime.revision),
            events,
        )
        .unwrap();
        assert!(current.contains("up to date"));
        let mut config = config;
        config.server.api_key = Some("test-key".into());
        let mut state = AppState::new(inference, config);
        state.management = Some(Arc::new(CatalogStore::new(
            "unused-server".into(),
            "unused-catalog".into(),
        )));
        let router = crate::api::create_router(state);
        let request = |method| {
            Request::builder()
                .method(method)
                .uri("/v1/management/engines/needle/update")
                .header("authorization", "Bearer test-key")
                .body(Body::empty())
                .unwrap()
        };
        assert_eq!(
            router
                .clone()
                .oneshot(request("POST"))
                .await
                .unwrap()
                .status(),
            StatusCode::ACCEPTED
        );
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(30);
        loop {
            let response = router.clone().oneshot(request("GET")).await.unwrap();
            let body: serde_json::Value =
                serde_json::from_slice(&to_bytes(response.into_body(), 32768).await.unwrap())
                    .unwrap();
            if body["status"] != "running" {
                assert_eq!(body["status"], "completed", "{body}");
                assert!(
                    body["message"].as_str().unwrap().contains("up to date"),
                    "{body}"
                );
                break;
            }
            assert!(tokio::time::Instant::now() < deadline, "Update timed out");
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
        assert_eq!(
            crate::inference::engines::download::file_sha256(&binary).unwrap(),
            before
        );
    }

    #[tokio::test]
    async fn management_requires_auth_and_rejects_stale_updates() {
        let dir = std::env::temp_dir().join(format!(
            "infer-catalog-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&dir).unwrap();
        let server = dir.join("server.json");
        let catalog = dir.join("catalog.json");
        std::fs::write(&server, r#"{"schema_version":3,"server":{"host":"127.0.0.1","port":8080,"api_key":"test-key","max_loaded_models":1,"idle_unload_seconds":300}}"#).unwrap();
        let original = r#"{"schema_version":3,"models":[]}"#;
        std::fs::write(&catalog, original).unwrap();
        let mut config = crate::config::ModelRegistry::new();
        config.server.api_key = Some("test-key".into());
        let mut state = AppState::new(Arc::new(crate::inference::AppState::new(&config)), config);
        state.management = Some(Arc::new(CatalogStore::new(server.clone(), catalog.clone())));
        let router = crate::api::create_router(state);
        let request = |key: bool| {
            let builder = Request::builder().uri("/v1/management/catalog");
            let builder = if key {
                builder.header("authorization", "Bearer test-key")
            } else {
                builder
            };
            builder.body(Body::empty()).unwrap()
        };
        assert_eq!(
            router
                .clone()
                .oneshot(request(false))
                .await
                .unwrap()
                .status(),
            StatusCode::UNAUTHORIZED
        );
        let response = router.clone().oneshot(request(true)).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let document: CatalogDocument =
            serde_json::from_slice(&to_bytes(response.into_body(), 8192).await.unwrap()).unwrap();
        std::fs::write(&catalog, format!("{original}\n")).unwrap();
        let response = router
            .clone()
            .oneshot(
                Request::builder()
                    .method("PUT")
                    .uri("/v1/management/catalog")
                    .header("authorization", "Bearer test-key")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&document).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::CONFLICT);
        assert_eq!(
            std::fs::read_to_string(&catalog).unwrap(),
            format!("{original}\n")
        );
        let current = std::fs::read(&catalog).unwrap();
        let updated = CatalogDocument {
            revision: crate::catalog_management::revision(&current),
            catalog: "{\"schema_version\":3,\"models\":[],\"aliases\":{\"alias\":\"example\"}}\n"
                .into(),
        };
        let response = router
            .oneshot(
                Request::builder()
                    .method("PUT")
                    .uri("/v1/management/catalog")
                    .header("authorization", "Bearer test-key")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&updated).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(std::fs::read_to_string(&catalog).unwrap(), updated.catalog);
        std::fs::remove_file(server).unwrap();
        std::fs::remove_file(catalog).unwrap();
        for entry in std::fs::read_dir(&dir).unwrap() {
            std::fs::remove_file(entry.unwrap().path()).unwrap();
        }
        std::fs::remove_dir(dir).unwrap();
    }

    #[tokio::test]
    async fn removing_a_model_deletes_its_files_and_refuses_models_in_use() {
        let registered: crate::model_registry::LocalModel = serde_json::from_value(serde_json::json!({
            "id": "test-model", "name": "Test model", "description": "Test",
            "license": "MIT", "source_url": "https://example.invalid",
            "engine": "llama-server", "format": "gguf", "capabilities": ["Chat"],
            "latest": "v1",
            "versions": {"v1": {"release_number": 1, "files": [
                {"id": "model", "filename": "test.gguf", "url": "https://example.invalid/test.gguf",
                 "sha256": "00", "size_bytes": 4}
            ]}}
        }))
        .unwrap();
        let file = registered.versions[&registered.latest]
            .files
            .iter()
            .find(|file| file.id == "model")
            .unwrap()
            .filename
            .clone();
        let root = std::env::temp_dir().join(format!(
            "infer-remove-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let config_dir = root.join("config");
        let model_dir = root.join("models").join("maker").join("family");
        std::fs::create_dir_all(&config_dir).unwrap();
        std::fs::create_dir_all(&model_dir).unwrap();
        let model_dir = std::fs::canonicalize(&model_dir).unwrap();
        let weights = model_dir.join(&file);
        std::fs::write(&weights, b"GGUF").unwrap();
        let server = config_dir.join("server.json");
        let catalog = config_dir.join("catalog.json");
        std::fs::write(&server, r#"{"schema_version":3,"server":{"host":"127.0.0.1","port":8080,"api_key":"test-key","max_loaded_models":1,"idle_unload_seconds":300}}"#).unwrap();
        let entry = serde_json::json!({
            "id": registered.id, "name": registered.name, "modality": "Text",
            "engine": {"supported": ["llama-server"]},
            "local": {"path": weights.to_string_lossy()}
        });
        let write_catalog = |roles: serde_json::Value| {
            std::fs::write(
                &catalog,
                serde_json::json!({"schema_version": 3, "models": [entry], "roles": roles})
                    .to_string(),
            )
            .unwrap();
        };
        let store = CatalogStore::new(server.clone(), catalog.clone());
        write_catalog(serde_json::json!({"agent": registered.id}));
        let refused = remove_with(&store, &registered.id, &registered)
            .err()
            .unwrap();
        assert_eq!(refused.0, StatusCode::CONFLICT);
        assert!(weights.exists());
        let missing = remove_with(&store, "other-model", &registered)
            .err()
            .unwrap();
        assert_eq!(missing.0, StatusCode::NOT_FOUND);
        write_catalog(serde_json::json!({}));
        let done = remove_with(&store, &registered.id, &registered)
            .ok()
            .unwrap();
        assert_eq!(done.0.removed, vec![file.clone()]);
        assert!(!weights.exists());
        let after: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&catalog).unwrap()).unwrap();
        assert!(after["models"].as_array().unwrap().is_empty());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn removing_image_adapter_preserves_its_base_weights() {
        let registered = crate::model_registry::bundled()
            .unwrap()
            .into_iter()
            .find(|model| model.id == "moss-image-sft-uncensored")
            .unwrap();
        let file = &registered.versions[&registered.latest].files[0];
        let root = std::env::temp_dir().join(format!(
            "infer-remove-image-adapter-{}",
            crate::setup::generate_api_key()
        ));
        let config_dir = root.join("config");
        let adapter_dir = root
            .join("models")
            .join(registered.install_dir.as_ref().unwrap());
        std::fs::create_dir_all(&config_dir).unwrap();
        std::fs::create_dir_all(&adapter_dir).unwrap();
        let adapter = std::fs::canonicalize(adapter_dir)
            .unwrap()
            .join(&file.filename);
        let base = root.join("external-base.gguf");
        std::fs::write(&adapter, b"GGUF").unwrap();
        std::fs::write(&base, b"GGUF").unwrap();
        let server = config_dir.join("server.json");
        let catalog = config_dir.join("catalog.json");
        std::fs::write(&server, r#"{"schema_version":3,"server":{"host":"127.0.0.1","port":8080,"api_key":"test-key","max_loaded_models":1,"idle_unload_seconds":300}}"#).unwrap();
        std::fs::write(
            &catalog,
            serde_json::json!({
                "schema_version": 3,
                "models": [{
                    "id": registered.id, "name": registered.name,
                    "engine": ["sd-server"], "tasks": ["text-to-image"],
                    "local": {"path": base},
                    "extra": {"lora": [{"name": registered.id, "path": adapter, "scale": 0.8}]}
                }]
            })
            .to_string(),
        )
        .unwrap();
        let store = CatalogStore::new(server, catalog);
        let removed = remove_with(&store, &registered.id, &registered).unwrap();
        assert_eq!(removed.0.removed, vec![file.filename.clone()]);
        assert!(!adapter.exists());
        assert!(base.is_file());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn loading_requires_auth_and_an_exact_local_model() {
        let mut config = crate::config::ModelRegistry::new();
        config.server.api_key = Some("test-key".into());
        let dialogue: crate::schema::ModelEntry = serde_json::from_value(serde_json::json!({
            "id":"dialogue-fixture", "name":"Dialogue", "engine":["speech-cpp"],
            "tasks":["audio-to-audio"], "local":{"path":"unused.gguf"}
        }))
        .unwrap();
        config.models.push(dialogue.try_into().unwrap());
        let broken: crate::schema::ModelEntry = serde_json::from_value(serde_json::json!({
            "id":"broken-fixture", "name":"Broken", "engine":["onnx"],
            "tasks":["image-to-detection"], "local":{"path":"missing-weights.onnx"}
        }))
        .unwrap();
        config.models.push(broken.try_into().unwrap());
        let mut state = AppState::new(Arc::new(crate::inference::AppState::new(&config)), config);
        state.management = Some(Arc::new(CatalogStore::new("s".into(), "c".into())));
        let router = crate::api::create_router(state);
        let post = |action: &str, key: bool| {
            let builder = Request::builder()
                .method("POST")
                .uri(format!("/v1/management/models/missing/{action}"));
            let builder = if key {
                builder.header("authorization", "Bearer test-key")
            } else {
                builder
            };
            builder.body(Body::empty()).unwrap()
        };
        for action in ["load", "unload"] {
            assert_eq!(
                router
                    .clone()
                    .oneshot(post(action, false))
                    .await
                    .unwrap()
                    .status(),
                StatusCode::UNAUTHORIZED
            );
            assert_eq!(
                router
                    .clone()
                    .oneshot(post(action, true))
                    .await
                    .unwrap()
                    .status(),
                StatusCode::UNPROCESSABLE_ENTITY
            );
        }
        for (id, status, reason) in [
            (
                "dialogue-fixture",
                StatusCode::UNPROCESSABLE_ENTITY,
                "/v1/live/sessions",
            ),
            // The owner reads why it failed, not only that it did.
            ("broken-fixture", StatusCode::BAD_GATEWAY, "missing-weights"),
        ] {
            let request = Request::builder()
                .method("POST")
                .uri(format!("/v1/management/models/{id}/load"))
                .header("authorization", "Bearer test-key")
                .body(Body::empty())
                .unwrap();
            let response = router.clone().oneshot(request).await.unwrap();
            let (got, body) = (response.status(), response.into_body());
            let body = to_bytes(body, 4096).await.unwrap();
            let body = String::from_utf8_lossy(&body);
            assert_eq!(got, status, "{body}");
            assert!(body.contains(reason), "{body}");
        }
    }
}
