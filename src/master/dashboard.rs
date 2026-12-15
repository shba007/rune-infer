use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Result, ensure};
use ratatui::Frame;
use ratatui::crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use ratatui::layout::{Constraint, Layout};
use ratatui::widgets::{
    Clear, List, ListState, Paragraph, Row as TableRow, Table, TableState, Wrap,
};
use reqwest::{Method, Url};
use serde_json::{Value, json};

use super::{Master, available_models, remove_expired};
use crate::config::defaults;
use crate::model_management::Candidate;
use crate::tui::theme::{DIM, panel, terminal_compatibility};
use crate::tui::{MasterPanels, ModelRow, ModelSnapshot};

const MODELS: &str = "/v1/management/model-candidates";
const DOWNLOAD: &str = "/v1/management/model-download";
const ENGINES: &str = "/v1/management/engines";

#[derive(Clone, Copy, PartialEq)]
enum Page {
    Overview,
    Workers,
    Catalog,
    Storage,
    Logs,
    Engines,
}

#[derive(Clone)]
struct Row {
    label: String,
    operation: Option<String>,
    installed: bool,
    version: Option<String>,
    available: Option<String>,
    release: Option<String>,
    remove: Option<String>,
}

#[derive(Clone)]
struct Dashboard {
    page: Page,
    selected: usize,
    worker_index: usize,
    rows: Vec<Row>,
    note: String,
    confirm: Option<Operation>,
}

impl Dashboard {
    fn new() -> Self {
        Self {
            page: Page::Workers,
            selected: 0,
            worker_index: 0,
            rows: Vec::new(),
            note: String::new(),
            confirm: None,
        }
    }
}

async fn read_engines(master: &Master, target: &Url) -> Result<Vec<Row>> {
    let response = request(master, target, Method::GET, ENGINES, None).await?;
    let data: Value = response.json().await?;
    Ok(data["engines"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|item| {
            let id = item.get("name")?.as_str()?;
            let action = if item["installation_available"] == true {
                Some("installation")
            } else if item["update_available"] == true {
                Some("update")
            } else {
                None
            };
            let name = item["display_name"].as_str().unwrap_or(id);
            let version = item["installed_display_version"]
                .as_str()
                .or_else(|| item["version"].as_str())
                .filter(|s| !s.is_empty())
                .unwrap_or("unavailable");
            Some(Row {
                label: name.into(),
                operation: action.and_then(|action| engine_path(id, action)),
                installed: item["installed"] == true,
                version: Some(
                    if item["installed"] == false {
                        "Not installed"
                    } else {
                        version
                    }
                    .into(),
                ),
                available: item["available_display_version"]
                    .as_str()
                    .map(str::to_owned),
                release: (item["release_check_available"] == true)
                    .then(|| engine_path(id, "release-check"))
                    .flatten(),
                remove: (item["installed"] == true && item["managed"] == true)
                    .then(|| engine_path(id, ""))
                    .flatten(),
            })
        })
        .collect())
}

fn engine_path(id: &str, action: &str) -> Option<String> {
    id.bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_')
        .then(|| {
            if action.is_empty() {
                format!("{ENGINES}/{id}")
            } else {
                format!("{ENGINES}/{id}/{action}")
            }
        })
}

async fn request(
    master: &Master,
    target: &Url,
    method: Method,
    path: &str,
    body: Option<&Value>,
) -> Result<reqwest::Response> {
    let key = {
        let mut pool = master
            .workers
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        remove_expired(&mut pool);
        pool.get(target.as_str())
            .map(|worker| worker.api_key.clone())
            .ok_or_else(|| anyhow::anyhow!("This worker is no longer registered"))?
    };
    let mut request = master
        .client
        .request(method, target.join(path)?)
        .bearer_auth(key)
        .timeout(Duration::from_secs(
            defaults().registry.request_timeout_seconds,
        ));
    if let Some(body) = body {
        request = request.json(body);
    }
    let response = request.send().await?;
    ensure!(
        response.status().is_success(),
        "Worker returned {}",
        response.status()
    );
    Ok(response)
}

fn workers(master: &Master) -> Vec<(Url, String)> {
    let mut pool = master
        .workers
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    remove_expired(&mut pool);
    let mut rows: Vec<_> = pool
        .values()
        .map(|worker| {
            let target = worker.url.clone();
            let description = format!(
                "{}  ·  {} models  ·  {} active",
                worker.url,
                worker.models.len(),
                worker.active.load(std::sync::atomic::Ordering::Relaxed)
            );
            (target, description)
        })
        .collect();
    rows.sort_unstable_by(|a, b| a.0.as_str().cmp(b.0.as_str()));
    rows
}

const INVENTORY_INTERVAL: Duration = Duration::from_secs(5);

struct WorkerSnapshot {
    models: crate::types::ModelsResponse,
    catalog: Option<Vec<crate::config::ModelConfig>>,
}

#[derive(serde::Deserialize)]
struct WorkerCatalog {
    catalog: String,
}

async fn read_models(master: &Master, target: &Url, with_catalog: bool) -> Result<WorkerSnapshot> {
    let models = request(master, target, Method::GET, "/v1/models", None)
        .await?
        .json::<crate::types::ModelsResponse>()
        .await?;
    let catalog = if with_catalog {
        match request(master, target, Method::GET, "/v1/management/catalog", None).await {
            Ok(response) => response
                .json::<WorkerCatalog>()
                .await
                .ok()
                .and_then(|data| {
                    serde_json::from_str::<crate::schema::CatalogFile>(&data.catalog).ok()
                })
                .map(|data| {
                    data.models
                        .into_iter()
                        .filter_map(|entry| entry.try_into().ok())
                        .collect()
                }),
            Err(_) => None,
        }
    } else {
        None
    };
    Ok(WorkerSnapshot { models, catalog })
}

fn model_snapshots(
    master: &Master,
    remote: &[crate::types::ModelInfo],
    catalog: &[crate::config::ModelConfig],
    candidates: &BTreeMap<String, Candidate>,
) -> Vec<ModelSnapshot> {
    let mut available = available_models(master);
    available.extend(remote.iter().map(|model| (model.id.clone(), model.clone())));
    let mut snapshots: Vec<_> = available
        .into_values()
        .map(|model| {
            let local = remote.iter().find(|entry| entry.id == model.id);
            let config = master
                .cloud
                .models
                .iter()
                .chain(catalog)
                .find(|entry| entry.id == model.id);
            let info = local.unwrap_or(&model);
            let modality = config
                .map(|m| m.modality.as_str().to_owned())
                .unwrap_or_else(|| {
                    let input = info.modalities_in.as_deref().unwrap_or_default().join("+");
                    let output = info.modalities_out.as_deref().unwrap_or_default().join("+");
                    if input.is_empty() || output.is_empty() {
                        "—".into()
                    } else {
                        format!("{input} → {output}")
                    }
                });
            ModelSnapshot {
                row: ModelRow {
                    id: model.id.clone(),
                    name: config.map_or_else(|| model.id.clone(), |m| m.name.clone()),
                    modality,
                    provider: (model.locality.as_deref() == Some("cloud"))
                        .then(|| model.owned_by.clone())
                        .flatten(),
                    engine: info.engine.clone(),
                    locality: model
                        .locality
                        .as_deref()
                        .unwrap_or("worker")
                        .to_ascii_uppercase(),
                    capabilities: info.capabilities.clone().unwrap_or_default(),
                    tasks: info.tasks.clone(),
                    total_params: config.and_then(|m| m.total_params),
                    benchmarks: config.and_then(|m| m.benchmarks.clone()),
                },
                resident: local.and_then(|m| m.resident),
                loading: local.and_then(|m| m.status.as_deref()) == Some("loading"),
                load_ms: local.and_then(|m| m.load_ms_estimate),
                installed: local.is_some_and(|info| info.installed != Some(false)),
                download_bytes: candidates.get(&model.id).map(|item| item.bytes),
            }
        })
        .collect();
    let configured: std::collections::BTreeSet<_> =
        snapshots.iter().map(|model| model.row.id.clone()).collect();
    snapshots.extend(
        candidates
            .values()
            .filter(|item| !configured.contains(&item.id))
            .map(|item| ModelSnapshot {
                row: ModelRow {
                    id: item.id.clone(),
                    name: item.name.clone(),
                    modality: item.tasks.first().cloned().unwrap_or_default(),
                    provider: None,
                    engine: (!item.engine.is_empty()).then(|| item.engine.clone()),
                    locality: "LOCAL".into(),
                    capabilities: item.capabilities.clone(),
                    tasks: item.tasks.clone(),
                    total_params: item.params,
                    benchmarks: None,
                },
                resident: None,
                loading: false,
                load_ms: None,
                installed: false,
                download_bytes: Some(item.bytes),
            }),
    );
    snapshots
}

fn model_path(id: &str, action: Option<&str>) -> Result<String> {
    ensure!(!matches!(id, "" | "." | ".."), "Invalid model ID");
    let mut url = Url::parse("http://localhost/v1/management/models/")?;
    {
        let mut segments = url
            .path_segments_mut()
            .map_err(|_| anyhow::anyhow!("Invalid management URL"))?;
        segments.pop_if_empty().push(id);
        if let Some(action) = action {
            segments.push(action);
        }
    }
    Ok(url.path().to_owned())
}

#[derive(Clone)]
enum Operation {
    Install {
        path: String,
        body: Option<Value>,
        label: String,
    },
    Cancel {
        path: String,
    },
    Release {
        path: String,
    },
    Residency {
        model: String,
        loaded: bool,
    },
    Remove {
        worker: Url,
        path: String,
        label: String,
    },
    Storage,
}

enum OperationResult {
    Note(String),
    Transfer {
        path: String,
        label: Option<String>,
        status: Value,
    },
    Release {
        path: String,
        available: Option<String>,
        detail: String,
    },
    Storage(Vec<crate::model_storage::Entry>, usize),
}

async fn perform(master: &Master, worker: &Url, operation: Operation) -> Result<OperationResult> {
    match operation {
        Operation::Install { path, body, label } => {
            let status = request(master, worker, Method::POST, &path, body.as_ref())
                .await?
                .json()
                .await?;
            Ok(OperationResult::Transfer {
                path,
                label: Some(label),
                status,
            })
        }
        Operation::Cancel { path } => {
            let status = request(master, worker, Method::DELETE, &path, None)
                .await?
                .json()
                .await?;
            Ok(OperationResult::Transfer {
                path,
                label: None,
                status,
            })
        }
        Operation::Release { path } => {
            let result = request(master, worker, Method::POST, &path, None)
                .await?
                .json::<Value>()
                .await?;
            let available = result["display_version"]
                .as_str()
                .or_else(|| result["latest"].as_str())
                .map(str::to_owned);
            Ok(OperationResult::Release {
                path,
                available,
                detail: result["detail"].as_str().unwrap_or("").to_owned(),
            })
        }
        Operation::Residency { model, loaded } => {
            let path = model_path(&model, Some(if loaded { "unload" } else { "load" }))?;
            request(master, worker, Method::POST, &path, None).await?;
            Ok(OperationResult::Note(format!(
                "{model} {}",
                if loaded { "unloaded" } else { "loaded" }
            )))
        }
        Operation::Remove { path, label, .. } => {
            let response = request(master, worker, Method::DELETE, &path, None).await?;
            if response.status() != reqwest::StatusCode::NO_CONTENT {
                let result: Value = response.json().await?;
                if let Some(failed) = result["failed"]
                    .as_array()
                    .filter(|files| !files.is_empty())
                {
                    return Ok(OperationResult::Note(format!(
                        "{label} removed from catalog · {} files could not be deleted",
                        failed.len()
                    )));
                }
            }
            Ok(OperationResult::Note(format!("Uninstalled {label}")))
        }
        Operation::Storage => {
            let (entries, skipped) =
                request(master, worker, Method::GET, "/v1/management/storage", None)
                    .await?
                    .json()
                    .await?;
            Ok(OperationResult::Storage(entries, skipped))
        }
    }
}

struct Transfer {
    path: String,
    label: String,
    status: Value,
}

impl Transfer {
    fn active(&self) -> bool {
        matches!(
            self.status["phase"]
                .as_str()
                .or_else(|| self.status["status"].as_str()),
            Some("preparing" | "downloading" | "engine" | "running")
        )
    }

    fn message(&self) -> String {
        let status = &self.status;
        let info = status["error"]
            .as_str()
            .or_else(|| status["message"].as_str())
            .or_else(|| status["phase"].as_str())
            .or_else(|| status["status"].as_str())
            .unwrap_or("Preparing");
        let mut description = format!("{} · {info}", self.label);
        if let Some(bytes) = status["downloaded"].as_u64() {
            use crate::inference::engines::download::format_bytes;
            description.push_str(&format!(" · {}", format_bytes(bytes)));
            if let Some(total) = status["total"].as_u64().filter(|total| *total > 0) {
                description.push_str(&format!(
                    " / {} ({:.0}%)",
                    format_bytes(total),
                    100.0 * bytes.min(total) as f64 / total as f64
                ));
            }
        }
        if let Some(filename) = status["filename"].as_str() {
            description.push_str(&format!(" · {filename}"));
        }
        description
    }
}

type WorkerTask<T> = tokio::task::JoinHandle<(Url, Result<T>)>;

fn worker_task<T: Send + 'static>(
    worker: &Url,
    action: impl Future<Output = Result<T>> + Send + 'static,
) -> WorkerTask<T> {
    let worker = worker.clone();
    tokio::spawn(async move { (worker, action.await) })
}

async fn completed<T>(task: &mut Option<WorkerTask<T>>) -> Option<(Url, Result<T>)> {
    if !task.as_ref().is_some_and(|task| task.is_finished()) {
        return None;
    }
    task.take()?.await.ok()
}

pub(super) async fn run(
    master: Arc<Master>,
    address: SocketAddr,
    mut events: tokio::sync::mpsc::Receiver<crate::telemetry::UiEvent>,
) -> Result<()> {
    use std::time::Instant;
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            ratatui::restore();
        }
    }

    let mut terminal = ratatui::init();
    let _restore = Restore;
    let mut ui = Dashboard::new();
    ui.page = Page::Overview;
    let mut panels = MasterPanels::new();
    let mut ticks = tokio::time::interval(Duration::from_millis(40));
    ticks.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut focus = None::<Url>;
    let mut remote = Vec::new();
    let mut catalog = Vec::new();
    let mut candidates = BTreeMap::new();
    let mut transfers = BTreeMap::<String, Transfer>::new();
    let mut models_at = Instant::now();
    let mut engines_at = models_at;
    let mut progress_at = models_at;
    let mut redraw_at = models_at;
    let mut workers_at = models_at;
    let mut entries = Vec::new();
    let mut with_catalog = true;
    let mut need_candidates = true;
    let mut model_task: Option<WorkerTask<WorkerSnapshot>> = None;
    let mut engine_task: Option<WorkerTask<Vec<Row>>> = None;
    let mut candidate_task: Option<WorkerTask<BTreeMap<String, Candidate>>> = None;
    let mut action_task: Option<WorkerTask<OperationResult>> = None;
    let mut progress_task: Option<WorkerTask<(String, Value)>> = None;
    let mut help = false;
    let mut sync_models = true;

    loop {
        ticks.tick().await;
        let now = Instant::now();
        let mut dirty = now >= redraw_at;
        if now >= workers_at {
            entries = workers(&master);
            workers_at = now + Duration::from_millis(250);
        }
        if let Some((worker, result)) = completed(&mut model_task).await
            && focus.as_ref() == Some(&worker)
            && let Ok(snapshot) = result
        {
            panels.vram(
                snapshot
                    .models
                    .vram_used_bytes
                    .zip(snapshot.models.vram_total_bytes),
            );
            remote = snapshot.models.data;
            if let Some(metadata) = snapshot.catalog {
                catalog = metadata;
                with_catalog = false;
            }
            sync_models = true;
        }
        if let Some((worker, result)) = completed(&mut engine_task).await
            && focus.as_ref() == Some(&worker)
        {
            match result {
                Ok(mut rows) => {
                    ui.selected = ui
                        .rows
                        .get(ui.selected)
                        .and_then(|old| rows.iter().position(|row| row.label == old.label))
                        .unwrap_or_default();
                    for row in &mut rows {
                        if row
                            .available
                            .as_deref()
                            .is_none_or(|version| version == "Checking…")
                            && let Some(available) = ui
                                .rows
                                .iter()
                                .find(|old| old.label == row.label)
                                .and_then(|old| old.available.clone())
                        {
                            row.available = Some(available);
                        }
                    }
                    ui.rows = rows;
                }
                Err(error) if ui.page == Page::Engines && ui.rows.is_empty() => {
                    ui.note = error.to_string()
                }
                Err(_) => {}
            }
            dirty = true;
        }
        if let Some((worker, result)) = completed(&mut candidate_task).await
            && focus.as_ref() == Some(&worker)
        {
            match result {
                Ok(items) => {
                    candidates = items;
                    sync_models = true;
                }
                Err(error) if ui.page == Page::Catalog => ui.note = error.to_string(),
                Err(_) => {}
            }
            dirty = true;
        }
        if let Some((worker, result)) = completed(&mut progress_task).await
            && let Ok((path, status)) = result
            && let Some(transfer) = transfers.get_mut(worker.as_str())
            && transfer.path == path
            && transfer.active()
        {
            transfer.status = status;
            if !transfer.active() && focus.as_ref() == Some(&worker) {
                with_catalog = true;
                models_at = now;
                engines_at = now;
            }
            dirty = true;
        }
        if let Some((worker, result)) = completed(&mut action_task).await {
            let focused = focus.as_ref() == Some(&worker);
            match result {
                Ok(OperationResult::Transfer {
                    path,
                    label,
                    status,
                }) => {
                    if let Some(label) = label {
                        transfers.insert(
                            worker.to_string(),
                            Transfer {
                                path,
                                label,
                                status,
                            },
                        );
                    } else if let Some(transfer) = transfers.get_mut(worker.as_str()) {
                        transfer.status = status;
                    }
                    if focused {
                        ui.note.clear();
                        progress_at = now;
                        with_catalog = true;
                        models_at = now;
                        engines_at = now;
                    }
                }
                Ok(OperationResult::Release {
                    path,
                    available,
                    detail,
                }) if focused => {
                    ui.note = format!(
                        "Available {} · {detail}",
                        available.as_deref().unwrap_or("unknown")
                    );
                    if let Some(row) = ui
                        .rows
                        .iter_mut()
                        .find(|row| row.release.as_ref() == Some(&path))
                    {
                        row.available = available;
                    }
                }
                Ok(OperationResult::Storage(entries, skipped)) if focused => {
                    panels.set_storage(entries, skipped)
                }
                Ok(OperationResult::Note(note)) if focused => {
                    ui.note = note;
                    with_catalog = true;
                    models_at = now;
                    if ui.page == Page::Engines {
                        engines_at = now;
                    }
                }
                Err(error) if focused => ui.note = error.to_string(),
                _ => {}
            }
            if focused && !ui.note.is_empty() {
                panels.action_note(ui.note.clone());
                panels.log(tracing::Level::INFO, ui.note.clone());
            }
            dirty = true;
        }
        for _ in 0..64 {
            let Ok(event) = events.try_recv() else { break };
            panels.record(event);
            dirty = true;
        }

        let mut next_focus = focus
            .clone()
            .filter(|url| entries.iter().any(|(entry, _)| entry == url))
            .or_else(|| entries.first().map(|(url, _)| url.clone()));
        let mut operation = None;
        for _ in 0..16 {
            if !event::poll(Duration::ZERO)? {
                break;
            }
            let Event::Key(key) = event::read()? else {
                continue;
            };
            if !matches!(key.kind, KeyEventKind::Press | KeyEventKind::Repeat) {
                continue;
            }
            if key.code == KeyCode::Char('q')
                || (key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL))
            {
                if let Some(task) = model_task {
                    task.abort();
                }
                if let Some(task) = engine_task {
                    task.abort();
                }
                if let Some(task) = candidate_task {
                    task.abort();
                }
                if let Some(task) = progress_task {
                    task.abort();
                }
                return Ok(());
            }
            dirty = true;
            if help {
                help = false;
                continue;
            }
            if key.code == KeyCode::Char('?') {
                help = true;
                continue;
            }
            let can_act = action_task.is_none() && operation.is_none();
            match key.code {
                KeyCode::Esc if ui.confirm.is_some() => ui.confirm = None,
                KeyCode::Enter
                    if ui.confirm.is_some() && can_act && key.kind == KeyEventKind::Press =>
                {
                    operation = ui.confirm.take();
                }
                _ if ui.confirm.is_some() => {}
                KeyCode::Esc if ui.page == Page::Storage && panels.storage_key(KeyCode::Esc) => {}
                KeyCode::Esc | KeyCode::Char('o') => ui.page = Page::Overview,
                KeyCode::Char('l') => ui.page = Page::Logs,
                KeyCode::Char('w') if ui.page != Page::Logs => {
                    ui.worker_index = entries
                        .iter()
                        .position(|(url, _)| Some(url) == next_focus.as_ref())
                        .unwrap_or(0);
                    ui.page = Page::Workers;
                }
                KeyCode::Char('m') => ui.page = Page::Catalog,
                KeyCode::Char('d') if can_act => {
                    ui.page = Page::Storage;
                    operation = Some(Operation::Storage);
                }
                KeyCode::Char('e') => ui.page = Page::Engines,
                KeyCode::Up if ui.page == Page::Workers => {
                    ui.worker_index = ui.worker_index.saturating_sub(1)
                }
                KeyCode::Down if ui.page == Page::Workers => {
                    ui.worker_index = (ui.worker_index + 1).min(entries.len().saturating_sub(1));
                }
                KeyCode::Enter if ui.page == Page::Workers => {
                    next_focus = entries.get(ui.worker_index).map(|(url, _)| url.clone());
                    ui.page = Page::Overview;
                }
                KeyCode::Char('i') if ui.page == Page::Catalog && can_act => {
                    if let Some((row, _)) = panels.selected() {
                        if remote
                            .iter()
                            .any(|model| model.id == row.id && model.installed != Some(false))
                        {
                            ui.note =
                                "This model is already configured on the selected worker.".into();
                        } else if let Some(item) = candidates.get(&row.id) {
                            ui.confirm = Some(Operation::Install {
                                path: DOWNLOAD.into(),
                                body: Some(
                                    json!({"id":item.id,"revision":item.revision,"manifest":item.manifest}),
                                ),
                                label: item.name.clone(),
                            });
                        } else {
                            ui.note = "This model is unavailable for installation on the selected worker.".into();
                        }
                    }
                }
                KeyCode::Delete if ui.page == Page::Catalog && can_act => {
                    if let (Some((row, _)), Some(worker)) = (panels.selected(), focus.clone())
                        && remote.iter().any(|model| model.id == row.id)
                        && let Ok(path) = model_path(&row.id, None)
                    {
                        ui.confirm = Some(Operation::Remove {
                            worker,
                            path,
                            label: row.id.clone(),
                        });
                    } else {
                        ui.note = "Select a model configured on this worker to uninstall.".into();
                    }
                }
                KeyCode::Enter
                    if ui.page == Page::Catalog && can_act && key.kind == KeyEventKind::Press =>
                {
                    if let Some((row, loaded)) = panels.selected() {
                        if !remote
                            .iter()
                            .any(|model| model.id == row.id && model.installed != Some(false))
                        {
                            ui.note = "Press i to install a model available on this worker.".into();
                        } else if row.engine.as_deref()
                            == Some(crate::inference::engines::speech::NAME)
                        {
                            ui.note = "Start a live session to run this model.".into();
                        } else {
                            operation = Some(Operation::Residency {
                                model: row.id.clone(),
                                loaded,
                            });
                        }
                    }
                }
                KeyCode::Char('c')
                    if matches!(ui.page, Page::Catalog | Page::Engines) && can_act =>
                {
                    if let Some(transfer) = focus
                        .as_ref()
                        .and_then(|url| transfers.get(url.as_str()))
                        .filter(|transfer| transfer.active())
                    {
                        operation = Some(Operation::Cancel {
                            path: transfer.path.clone(),
                        });
                    }
                }
                KeyCode::Char('r') if ui.page == Page::Catalog => {
                    with_catalog = true;
                    models_at = now;
                    need_candidates = true;
                }
                key if ui.page == Page::Catalog => panels.catalog_key(key),
                KeyCode::Char('r') if ui.page == Page::Storage && can_act => {
                    operation = Some(Operation::Storage)
                }
                key if ui.page == Page::Storage => {
                    panels.storage_key(key);
                }
                key if ui.page == Page::Logs => panels.log_key(key),
                KeyCode::Up if ui.page == Page::Engines => {
                    ui.selected = ui.selected.saturating_sub(1)
                }
                KeyCode::Down if ui.page == Page::Engines => {
                    ui.selected = (ui.selected + 1).min(ui.rows.len().saturating_sub(1));
                }
                KeyCode::Char('i') if ui.page == Page::Engines && can_act => {
                    ui.confirm = ui.rows.get(ui.selected).and_then(|row| {
                        Some(Operation::Install {
                            path: row.operation.clone()?,
                            body: None,
                            label: row.label.clone(),
                        })
                    });
                }
                KeyCode::Delete if ui.page == Page::Engines && can_act => {
                    if let (Some(row), Some(worker)) = (ui.rows.get(ui.selected), focus.clone())
                        && let Some(path) = row.remove.clone()
                    {
                        ui.confirm = Some(Operation::Remove {
                            worker,
                            path,
                            label: row.label.clone(),
                        });
                    } else {
                        ui.note = "Select an installed, managed engine to uninstall.".into();
                    }
                }
                KeyCode::Char('r') if ui.page == Page::Engines && can_act => {
                    if let Some(path) = ui.rows.get(ui.selected).and_then(|row| row.release.clone())
                    {
                        operation = Some(Operation::Release { path });
                    } else {
                        engines_at = now;
                    }
                }
                _ => {}
            }
        }

        if next_focus != focus {
            if let Some(task) = model_task.take() {
                task.abort();
            }
            if let Some(task) = engine_task.take() {
                task.abort();
            }
            if let Some(task) = candidate_task.take() {
                task.abort();
            }
            if let Some(task) = progress_task.take() {
                task.abort();
            }
            focus = next_focus;
            remote.clear();
            catalog.clear();
            candidates.clear();
            ui.rows.clear();
            ui.selected = 0;
            ui.confirm = None;
            ui.note.clear();
            panels.vram(None);
            panels.set_storage(Vec::new(), 0);
            with_catalog = true;
            need_candidates = true;
            models_at = now;
            engines_at = now;
            progress_at = now;
            sync_models = true;
            operation = None;
        }
        if let Some(worker) = focus.as_ref() {
            if let Some(operation) = operation {
                let master = master.clone();
                let target = worker.clone();
                action_task = Some(worker_task(worker, async move {
                    perform(&master, &target, operation).await
                }));
                ui.note.clear();
            }
            if model_task.is_none() && now >= models_at {
                let master = master.clone();
                let target = worker.clone();
                let include_catalog = with_catalog;
                model_task = Some(worker_task(worker, async move {
                    read_models(&master, &target, include_catalog).await
                }));
                models_at = now + INVENTORY_INTERVAL;
            }
            if engine_task.is_none() && now >= engines_at {
                let master = master.clone();
                let target = worker.clone();
                engine_task = Some(worker_task(worker, async move {
                    read_engines(&master, &target).await
                }));
                engines_at = now + Duration::from_secs(30);
            }
            if ui.page == Page::Catalog && candidate_task.is_none() && need_candidates {
                let master = master.clone();
                let target = worker.clone();
                candidate_task = Some(worker_task(worker, async move {
                    let items = request(&master, &target, Method::GET, MODELS, None)
                        .await?
                        .json::<Vec<Candidate>>()
                        .await?;
                    Ok(items
                        .into_iter()
                        .map(|item| (item.id.clone(), item))
                        .collect::<BTreeMap<_, _>>())
                }));
                need_candidates = false;
            }
            if progress_task.is_none()
                && now >= progress_at
                && let Some(transfer) = transfers
                    .get(worker.as_str())
                    .filter(|transfer| transfer.active())
            {
                let master = master.clone();
                let target = worker.clone();
                let path = transfer.path.clone();
                progress_task = Some(worker_task(worker, async move {
                    let status = request(&master, &target, Method::GET, &path, None)
                        .await?
                        .json::<Value>()
                        .await?;
                    Ok((path, status))
                }));
                progress_at = now + Duration::from_millis(500);
            }
        } else if operation.is_some() {
            ui.note = "Select a registered worker first.".into();
        }
        if sync_models {
            panels.sync_models(model_snapshots(&master, &remote, &catalog, &candidates));
            sync_models = false;
            dirty = true;
        }
        if dirty {
            let worker = focus.as_ref().map_or("No registered worker", Url::as_str);
            let transfer = transfers.get(worker);
            terminal.draw(|frame| {
                draw(
                    frame,
                    &mut panels,
                    &ui,
                    address,
                    worker,
                    &entries,
                    action_task.is_some(),
                    help,
                    transfer,
                )
            })?;
            redraw_at = now + Duration::from_millis(250);
        }
    }
}

fn draw(
    frame: &mut Frame,
    panels: &mut MasterPanels,
    ui: &Dashboard,
    address: SocketAddr,
    worker: &str,
    workers: &[(Url, String)],
    pending: bool,
    help: bool,
    transfer: Option<&Transfer>,
) {
    let [header, body, footer] = Layout::vertical([
        Constraint::Length(3),
        Constraint::Min(8),
        Constraint::Length(4),
    ])
    .areas(frame.area());
    frame.render_widget(
        Paragraph::new(format!(
            "http://{address} · API key required · {} workers · {worker}",
            workers.len()
        ))
        .block(panel(format!("Rune Infer v{}", env!("CARGO_PKG_VERSION")))),
        header,
    );
    match ui.page {
        Page::Overview => {
            let lines = ui
                .rows
                .iter()
                .map(|row| {
                    format!(
                        "{} · {}",
                        row.label,
                        row.version.as_deref().unwrap_or("unknown")
                    )
                })
                .collect::<Vec<_>>();
            panels.draw_overview(frame, body, worker, &lines);
        }
        Page::Workers => {
            let labels = workers.iter().map(|(url, label)| {
                format!("{} {label}", if url.as_str() == worker { "●" } else { " " })
            });
            let mut selection = ListState::default().with_selected(
                (!workers.is_empty())
                    .then_some(ui.worker_index.min(workers.len().saturating_sub(1))),
            );
            frame.render_stateful_widget(
                List::new(labels)
                    .highlight_symbol("› ")
                    .block(panel("Registered workers")),
                body,
                &mut selection,
            );
        }
        Page::Catalog => panels.draw_catalog(frame, body),
        Page::Storage => panels.draw_storage(frame, body),
        Page::Logs => panels.draw_logs(frame, body),
        Page::Engines => {
            let mut selection =
                TableState::default().with_selected((!ui.rows.is_empty()).then_some(ui.selected));
            let table = Table::new(
                ui.rows.iter().map(|row| {
                    TableRow::new([
                        row.label.as_str(),
                        row.version.as_deref().unwrap_or("—"),
                        row.available.as_deref().unwrap_or("—"),
                        if row.operation.is_some() { "i" } else { "—" },
                    ])
                    .style(if row.installed {
                        ratatui::style::Style::new().fg(crate::tui::theme::INSTALLED)
                    } else {
                        ratatui::style::Style::default()
                    })
                }),
                [
                    Constraint::Min(16),
                    Constraint::Percentage(26),
                    Constraint::Percentage(21),
                    Constraint::Length(7),
                ],
            )
            .header(
                TableRow::new(["Engine", "Installed version", "Available version", "Action"])
                    .style(ratatui::style::Style::new().fg(DIM)),
            );
            frame.render_stateful_widget(
                table
                    .highlight_symbol("› ")
                    .row_highlight_style(
                        ratatui::style::Style::new().add_modifier(ratatui::style::Modifier::BOLD),
                    )
                    .block(panel(format!("Worker engines · {worker}"))),
                body,
                &mut selection,
            );
        }
    }
    let keys = match ui.page {
        Page::Overview => {
            "o overview · w workers · m models · e engines · d disk usage · l logs · ? help · q quit"
        }
        Page::Workers => "↑↓ select · Enter focus worker · Esc overview",
        Page::Catalog => {
            "↑↓ select · i install · Enter load/unload · Del uninstall · c cancel · s sort · b benchmarks · g task · z size · r refresh"
        }
        Page::Engines => {
            "↑↓ select · i install/update · Del uninstall · r release · c cancel · Esc overview"
        }
        Page::Storage => "↑↓ select · Enter open · ← back · r rescan · Esc overview",
        Page::Logs => "↑↓ PgUp/PgDn scroll · f follow · w warnings/errors · c clear · Esc overview",
    };
    let status = if let Some(Operation::Remove { label, worker, .. }) = &ui.confirm {
        format!("Enter uninstalls {label} from {worker} · Esc cancels")
    } else if let Some(Operation::Install { label, .. }) = &ui.confirm {
        format!("Enter installs or updates {label} on this worker · Esc cancels")
    } else if let Some(transfer) = transfer.filter(|transfer| transfer.active()) {
        transfer.message()
    } else if pending {
        "Waiting for worker…".into()
    } else {
        transfer
            .filter(|_| ui.note.is_empty())
            .map_or_else(|| ui.note.clone(), Transfer::message)
    };
    frame.render_widget(
        Paragraph::new(format!("{keys}\n{status}")).block(panel("Actions")),
        footer,
    );
    if help {
        let area = crate::tui::theme::centered(frame.area(), 74, 16);
        frame.render_widget(Clear, area);
        frame.render_widget(
            Paragraph::new(
                [
                    "o Overview   w Choose worker   m Model catalog   e Worker engines",
                    "d Model disk usage   l Activity log   q Quit",
                    "",
                    "Select a worker with w and Enter before managing its models.",
                    "Models: i installs; Enter loads/unloads; Del uninstalls.",
                    "Engines: r checks releases; i installs/updates; Del uninstalls.",
                    "Models and engines: c cancels the active download.",
                    "Disk usage: Enter opens a bundle; Left goes back; r rescans.",
                    "Logs: w filters warnings, f follows, c clears the view.",
                    "",
                    "Press any key to close.",
                ]
                .join("\n"),
            )
            .wrap(Wrap { trim: true })
            .block(panel("Help")),
            area,
        );
    }
    terminal_compatibility(frame);
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::extract::Request;
    use axum::http::header;
    use axum::routing::any;
    use axum::{Json, Router};

    #[test]
    fn restored_dashboard_renders_the_previous_operational_views() {
        let mut terminal =
            ratatui::Terminal::new(ratatui::backend::TestBackend::new(144, 48)).unwrap();
        let address: SocketAddr = "127.0.0.1:8081".parse().unwrap();
        let mut panels = MasterPanels::new();
        let mut ui = Dashboard::new();
        let worker = "http://127.0.0.1:8080/";
        let entries = vec![(Url::parse(worker).unwrap(), worker.to_owned())];
        panels.set_storage(
            vec![crate::model_storage::Entry {
                label: "publisher/model".into(),

                bytes: 4096,
                children: Vec::new(),
            }],
            0,
        );
        panels.log(tracing::Level::WARN, "Test activity record".into());
        for (page, expected) in [
            (
                Page::Overview,
                &["Recent requests", "Performance", "Engines", "Activity"][..],
            ),
            (Page::Workers, &["Registered workers"][..]),
            (Page::Catalog, &["Models Catalog", "Sort: Default"][..]),
            (
                Page::Engines,
                &["Installed version", "Available version"][..],
            ),
            (Page::Storage, &["Model storage", "publisher/model"][..]),
            (Page::Logs, &["Test activity record"][..]),
        ] {
            ui.page = page;
            let result = terminal
                .draw(|frame| {
                    draw(
                        frame,
                        &mut panels,
                        &ui,
                        address,
                        worker,
                        &entries,
                        false,
                        false,
                        None,
                    )
                })
                .unwrap();
            let text = result
                .buffer
                .content
                .iter()
                .map(|cell| cell.symbol())
                .collect::<String>();
            for label in expected {
                assert!(text.contains(label), "missing {label}");
            }
        }
    }

    #[test]
    fn catalog_combines_worker_models_and_candidates_and_displays_download_progress() {
        let mut config = crate::ModelRegistry::default();
        config.server.api_key = Some("test-master".into());
        let master = super::super::create_master(config, None).unwrap();
        let mut installed = crate::types::ModelInfo::new("installed-chat");
        installed.installed = Some(true);
        let candidate = Candidate {
            id: "next-chat".into(),
            name: "Next Chat".into(),
            bytes: 1024,
            revision: "selected-revision".into(),
            manifest: "selected-manifest".into(),
            engine: "llama-server".into(),
            tasks: vec!["text-to-text".into()],
            capabilities: vec!["Chat".into()],
            params: None,
            license: "MIT".into(),
            source_url: "https://example.com/test-model".into(),
            available_bytes: None,
            recommended: false,
            recommendation_basis: None,
        };
        let mut panels = MasterPanels::new();
        panels.sync_models(model_snapshots(
            &master,
            &[installed],
            &[],
            &BTreeMap::from([(candidate.id.clone(), candidate)]),
        ));
        let mut ui = Dashboard::new();
        ui.page = Page::Catalog;
        let transfer = Transfer {
            path: DOWNLOAD.into(),
            label: "Next Chat".into(),
            status: json!({"phase":"downloading","filename":"weights.gguf","downloaded":1024,"total":2048}),
        };
        let mut terminal =
            ratatui::Terminal::new(ratatui::backend::TestBackend::new(150, 36)).unwrap();
        let result = terminal
            .draw(|frame| {
                draw(
                    frame,
                    &mut panels,
                    &ui,
                    "127.0.0.1:8081".parse().unwrap(),
                    "http://127.0.0.1:8080/",
                    &[],
                    false,
                    false,
                    Some(&transfer),
                );
            })
            .unwrap();
        let text: String = result
            .buffer
            .content
            .iter()
            .map(|cell| cell.symbol())
            .collect();
        assert!(text.contains("installed-chat") && text.contains("next-chat"));
        assert!(text.contains("weights.gguf") && text.contains("(50%)"));
        let catalog = terminal
            .draw(|frame| panels.draw_catalog(frame, frame.area()))
            .unwrap();
        assert!(
            catalog
                .buffer
                .content
                .iter()
                .any(|cell| cell.fg == crate::tui::theme::INSTALLED)
        );
    }

    #[tokio::test]
    async fn controls_use_the_selected_workers_lease_and_reviewed_manifest() {
        let mut catalog = crate::ModelRegistry::default();
        catalog.server.api_key = Some("test-master".into());
        let master =
            super::super::create_master(catalog, Some("test-registration".into())).unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin = Url::parse(&format!("http://{}/", listener.local_addr().unwrap())).unwrap();
        let stub = Router::new().fallback(any(|request: Request| async move {
            assert_eq!(request.headers()[header::AUTHORIZATION], "Bearer test-worker");
            match (request.method().clone(), request.uri().path()) {
                (Method::GET, MODELS) => Json(json!([{
                    "id":"test-model", "name":"Test", "bytes":128, "revision":"rev", "manifest":"checked",
                    "license":"MIT", "sourceUrl":"https://example.com/test-model", "recommended":false
                }])),
                (Method::POST, DOWNLOAD) => {
                    let body = axum::body::to_bytes(request.into_body(), 4096).await.unwrap();
                    assert_eq!(serde_json::from_slice::<Value>(&body).unwrap(),
                        json!({"id":"test-model","revision":"rev","manifest":"checked"}));
                    Json(json!({"phase":"downloading"}))
                }
                (Method::GET, ENGINES) => Json(json!({
                    "engines":[{"name":"llama-cpp","installation_available":true, "installed":true, "managed":true,
                        "available_display_version":"26.12.12"}]
                })),
                (Method::POST, "/v1/management/engines/llama-cpp/installation") =>
                    Json(json!({"message":"installing"})),
                (Method::GET, "/v1/management/engines/llama-cpp/installation") =>
                    Json(json!({"message":"verifying"})),
                (Method::DELETE, "/v1/management/engines/llama-cpp/installation") =>
                    Json(json!({"message":"cancelled"})),
                (Method::GET, "/v1/management/storage") =>
                    Json(json!([[{"label":"test/bundle","bytes":4096,"children":[]}],0])),
                (Method::POST, "/v1/management/models/test%2Fmodel/load") =>
                    Json(json!({"changed":true})),
                (Method::DELETE, "/v1/management/models/test%2Fmodel") =>
                    Json(json!({"removed":["fixture.gguf"],"failed":[]})),
                (Method::DELETE, "/v1/management/engines/llama-cpp") =>
                    Json(json!({"removed":true})),
                _ => panic!("unexpected management request"),

            }
        }));
        let task = tokio::spawn(async move { axum::serve(listener, stub).await.unwrap() });
        master.workers.lock().unwrap().insert(
            origin.to_string(),
            super::super::Worker {
                url: origin.clone(),
                api_key: "test-worker".into(),
                models: Vec::new(),
                active: Arc::default(),
                expires: std::time::Instant::now() + Duration::from_secs(60),
            },
        );
        let candidates: Vec<Candidate> = request(&master, &origin, Method::GET, MODELS, None)
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(candidates[0].id, "test-model");
        let result = perform(&master, &origin, Operation::Install {
            path: DOWNLOAD.into(),
            body: Some(json!({"id":candidates[0].id,"revision":candidates[0].revision,"manifest":candidates[0].manifest})),
            label: candidates[0].name.clone(),
        }).await.unwrap();
        assert!(
            matches!(result, OperationResult::Transfer { status, .. } if status["phase"] == "downloading")
        );
        let rows = read_engines(&master, &origin).await.unwrap();
        assert!(rows[0].installed);
        assert_eq!(rows[0].available.as_deref(), Some("26.12.12"));
        let path = rows[0].operation.clone().unwrap();
        let started = perform(
            &master,
            &origin,
            Operation::Install {
                path: path.clone(),
                body: None,
                label: rows[0].label.clone(),
            },
        )
        .await
        .unwrap();
        assert!(
            matches!(started, OperationResult::Transfer { status, .. } if status["message"] == "installing")
        );
        let progress = request(&master, &origin, Method::GET, &path, None)
            .await
            .unwrap()
            .json::<Value>()
            .await
            .unwrap();
        assert_eq!(progress["message"], "verifying");
        let cancelled = perform(&master, &origin, Operation::Cancel { path })
            .await
            .unwrap();
        assert!(
            matches!(cancelled, OperationResult::Transfer { status, .. } if status["message"] == "cancelled")
        );
        let storage = perform(&master, &origin, Operation::Storage).await.unwrap();
        assert!(
            matches!(storage, OperationResult::Storage(entries, 0) if entries[0].bytes == 4096)
        );
        let load = perform(
            &master,
            &origin,
            Operation::Residency {
                model: "test/model".into(),
                loaded: false,
            },
        )
        .await
        .unwrap();
        assert!(matches!(load, OperationResult::Note(note) if note == "test/model loaded"));
        for (path, label) in [
            (model_path("test/model", None).unwrap(), "test/model"),
            (rows[0].remove.clone().unwrap(), "llama-cpp"),
        ] {
            let result = perform(
                &master,
                &origin,
                Operation::Remove {
                    worker: origin.clone(),
                    path,
                    label: label.into(),
                },
            )
            .await
            .unwrap();
            assert!(
                matches!(result, OperationResult::Note(note) if note == format!("Uninstalled {label}"))
            );
        }
        master.workers.lock().unwrap().clear();
        assert!(
            request(&master, &origin, Method::GET, MODELS, None)
                .await
                .unwrap_err()
                .to_string()
                .contains("no longer registered")
        );
        task.abort();
    }
}
