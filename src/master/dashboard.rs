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
use crate::tui::theme::{ACCENT, DIM, panel, terminal_compatibility};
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
    Models,
    Engines,
}

#[derive(Clone)]
struct Row {
    label: String,
    operation: Option<String>,
    body: Option<Value>,
    version: Option<String>,
    available: Option<String>,
    release: Option<String>,
    remove: Option<String>,
}

#[derive(Clone)]
struct Dashboard {
    page: Page,
    target: Option<Url>,
    selected: usize,
    worker_index: usize,
    rows: Vec<Row>,
    note: String,
    confirm: Option<Operation>,
    tracking: Option<(Page, String)>,
}

impl Dashboard {
    fn new() -> Self {
        Self {
            page: Page::Workers,
            target: None,
            selected: 0,
            worker_index: 0,
            rows: Vec::new(),
            note: String::new(),
            confirm: None,
            tracking: None,
        }
    }

    async fn open(&mut self, master: &Master, target: Url, page: Page) -> Result<()> {
        let path = if page == Page::Models {
            MODELS
        } else {
            ENGINES
        };
        let response = request(master, &target, Method::GET, path, None).await?;
        let data: Value = response.json().await?;
        let items = if page == Page::Models {
            data.as_array()
        } else {
            data["engines"].as_array()
        };
        self.rows = items
            .into_iter()
            .flatten()
            .filter_map(|item| {
                if page == Page::Models {
                    let id = item.get("id")?.as_str()?;
                    let bytes = item.get("bytes")?.as_u64()?;
                    let name = item["name"].as_str().unwrap_or(id);
                    let revision = item.get("revision")?;
                    let manifest = item.get("manifest")?;
                    Some(Row {
                        label: format!("{name} [{id}] - {:.2} GiB", bytes as f64 / 1_073_741_824.0),
                        operation: Some(DOWNLOAD.into()),
                        body: Some(json!({"id":id,"revision":revision,"manifest":manifest})),
                        version: None,
                        available: None,
                        release: None,
                        remove: None,
                    })
                } else {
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
                        body: None,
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
                }
            })
            .collect();
        self.page = page;
        if self.target.as_ref() != Some(&target) {
            self.tracking = None;
        }
        self.target = Some(target);
        self.selected = 0;
        self.note.clear();
        Ok(())
    }

    async fn operate(&mut self, master: &Master, method: Method) -> Result<()> {
        let Some(target) = self.target.as_ref() else {
            return Ok(());
        };
        let choice = self.rows.get(self.selected);
        let active = self
            .tracking
            .as_ref()
            .filter(|(page, _)| *page == self.page && method != Method::POST)
            .map(|(_, path)| path.as_str());
        let Some(path) = active.or_else(|| choice?.operation.as_deref()) else {
            self.note = "This selection has no install or update action.".into();
            return Ok(());
        };
        let path = path.to_owned();
        let body = if method == Method::POST {
            choice.and_then(|row| row.body.as_ref())
        } else {
            None
        };
        let response = request(master, target, method.clone(), &path, body).await?;
        self.note = "Worker accepted the request".to_owned();
        if let Ok(status) = response.json::<Value>().await {
            let phase = status["phase"]
                .as_str()
                .or_else(|| status["status"].as_str());
            let busy = matches!(
                phase,
                Some("preparing" | "downloading" | "engine" | "running")
            );
            if busy || (method == Method::POST && phase.is_none()) {
                self.tracking = Some((self.page, path));
            } else if self
                .tracking
                .as_ref()
                .is_some_and(|(page, _)| *page == self.page)
            {
                self.tracking = None;
            }
            self.note = status["error"]
                .as_str()
                .or_else(|| status["message"].as_str())
                .or_else(|| status["phase"].as_str())
                .unwrap_or("Worker accepted the request")
                .to_owned();
            if let Some(downloaded) = status["downloaded"].as_u64() {
                self.note
                    .push_str(&format!(" · {:.1} MiB", downloaded as f64 / 1_048_576.0));
            }
        }
        Ok(())
    }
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

struct WorkerRefresh {
    target: Url,
    snapshot: Result<WorkerSnapshot>,
    engines: Option<Vec<Row>>,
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
            Ok(response) => {
                let data = response.json::<WorkerCatalog>().await?;
                let data = serde_json::from_str::<crate::schema::CatalogFile>(&data.catalog)?;
                Some(
                    data.models
                        .into_iter()
                        .filter_map(|entry| entry.try_into().ok())
                        .collect(),
                )
            }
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
) -> Vec<ModelSnapshot> {
    available_models(master)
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
            }
        })
        .collect()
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
    Open(Page),
    Install,
    Progress,
    Cancel,
    Release,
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
    Dashboard(Box<Dashboard>),
    Storage(Vec<crate::model_storage::Entry>, usize),
}

async fn perform(
    master: &Master,
    mut dashboard: Dashboard,
    worker: Url,
    operation: Operation,
) -> Result<OperationResult> {
    match operation {
        Operation::Open(page) => dashboard.open(master, worker, page).await?,
        Operation::Install => dashboard.operate(master, Method::POST).await?,
        Operation::Progress => dashboard.operate(master, Method::GET).await?,
        Operation::Cancel => dashboard.operate(master, Method::DELETE).await?,
        Operation::Release => {
            let path = dashboard
                .rows
                .get(dashboard.selected)
                .and_then(|row| row.release.as_deref())
                .ok_or_else(|| anyhow::anyhow!("Release checks are unavailable for this engine"))?;
            let result = request(master, &worker, Method::POST, path, None)
                .await?
                .json::<Value>()
                .await?;
            let available = result["display_version"]
                .as_str()
                .or_else(|| result["latest"].as_str());
            dashboard.note = format!(
                "Available: {} · {}",
                available.unwrap_or("unknown"),
                result["detail"].as_str().unwrap_or(""),
            );
            if let Some(row) = dashboard.rows.get_mut(dashboard.selected) {
                row.available = available.map(str::to_owned);
            }
        }
        Operation::Residency { model, loaded } => {
            let path = model_path(&model, Some(if loaded { "unload" } else { "load" }))?;
            request(master, &worker, Method::POST, &path, None).await?;
            dashboard.note = format!("{model} {}", if loaded { "unloaded" } else { "loaded" });
        }
        Operation::Remove { path, label, .. } => {
            let response = request(master, &worker, Method::DELETE, &path, None).await?;
            if dashboard.page == Page::Engines {
                dashboard.open(master, worker, Page::Engines).await?;
            }
            dashboard.note = format!("Uninstalled {label}");
            if response.status() != reqwest::StatusCode::NO_CONTENT {
                let result: Value = response.json().await?;
                if let Some(failed) = result["failed"]
                    .as_array()
                    .filter(|files| !files.is_empty())
                {
                    dashboard.note = format!(
                        "{label} removed from catalog · {} files could not be deleted",
                        failed.len()
                    );
                }
            }
        }
        Operation::Storage => {
            let (entries, skipped) =
                request(master, &worker, Method::GET, "/v1/management/storage", None)
                    .await?
                    .json()
                    .await?;
            return Ok(OperationResult::Storage(entries, skipped));
        }
    }
    Ok(OperationResult::Dashboard(Box::new(dashboard)))
}

pub(super) async fn run(
    master: Arc<Master>,
    address: SocketAddr,
    mut events: tokio::sync::mpsc::Receiver<crate::telemetry::UiEvent>,
) -> Result<()> {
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
    let mut ticks = tokio::time::interval(Duration::from_millis(150));
    let mut focus = None::<Url>;
    let mut remote = Vec::new();
    let mut catalog = Vec::new();
    let mut engines = Vec::new();
    let mut with_catalog = true;
    let mut refresh_at = std::time::Instant::now();
    let mut refresh = None::<tokio::task::JoinHandle<WorkerRefresh>>;
    let mut inventory_at = refresh_at;
    let mut sync_models = true;
    let mut job = None::<tokio::task::JoinHandle<Result<OperationResult>>>;
    let mut help = false;
    let mut progress_at = refresh_at;
    loop {
        let entries = workers(&master);
        if !focus
            .as_ref()
            .is_some_and(|url| entries.iter().any(|(entry, _)| entry == url))
        {
            if let Some(task) = refresh.take() {
                task.abort();
            }
            focus = entries.first().map(|entry| entry.0.clone());
            remote.clear();
            catalog.clear();
            engines.clear();
            panels.vram(None);
            panels.set_storage(Vec::new(), 0);
            with_catalog = true;
            refresh_at = std::time::Instant::now();
            inventory_at = refresh_at;
            sync_models = true;
        }
        if refresh.as_ref().is_some_and(|task| task.is_finished())
            && let Ok(result) = refresh.take().unwrap().await
            && focus.as_ref() == Some(&result.target)
        {
            if let Ok(snapshot) = result.snapshot {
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
            }
            if let Some(rows) = result.engines {
                engines = rows;
            }
            sync_models = true;
        }
        if refresh.is_none()
            && std::time::Instant::now() >= refresh_at
            && let Some(target) = focus.clone()
        {
            let master = master.clone();
            let include_catalog = with_catalog;
            let check_engines = std::time::Instant::now() >= inventory_at;
            refresh_at = std::time::Instant::now() + INVENTORY_INTERVAL;
            if check_engines {
                inventory_at = std::time::Instant::now() + Duration::from_secs(30);
            }
            refresh = Some(tokio::spawn(async move {
                let (snapshot, engines) =
                    tokio::join!(read_models(&master, &target, include_catalog), async {
                        if !check_engines {
                            return None;
                        }
                        let mut inventory = Dashboard::new();
                        inventory
                            .open(&master, target.clone(), Page::Engines)
                            .await
                            .ok()?;
                        Some(inventory.rows)
                    },);
                WorkerRefresh {
                    target,
                    snapshot,
                    engines,
                }
            }));
        }
        if sync_models || focus.is_none() {
            panels.sync_models(model_snapshots(&master, &remote, &catalog));
            sync_models = false;
        }
        while let Ok(event) = events.try_recv() {
            panels.record(event);
        }
        if job.as_ref().is_some_and(|task| task.is_finished()) {
            match job.take().unwrap().await {
                Ok(Ok(OperationResult::Dashboard(result))) => {
                    let note_changed = ui.note != result.note;
                    refresh_at = std::time::Instant::now();
                    ui = *result;
                    progress_at = std::time::Instant::now() + Duration::from_secs(2);
                    if ui.page == Page::Engines {
                        engines = ui.rows.clone();
                    }
                    panels.action_note(ui.note.clone());
                    if note_changed && !ui.note.is_empty() {
                        panels.log(tracing::Level::INFO, ui.note.clone());
                    }
                }
                Ok(Ok(OperationResult::Storage(entries, skipped))) => {
                    panels.set_storage(entries, skipped);
                    ui.note.clear();
                }
                Ok(Err(error)) => {
                    ui.tracking = None;
                    ui.note = error.to_string();
                    panels.action_note(ui.note.clone());
                    panels.log(tracing::Level::WARN, ui.note.clone());
                }
                Err(error) => ui.note = error.to_string(),
            }
        }
        let worker = focus.as_ref().map_or("No registered worker", Url::as_str);
        terminal.draw(|frame| {
            draw(
                frame,
                &mut panels,
                &ui,
                address,
                worker,
                &entries,
                &engines,
                job.is_some(),
                help,
            );
        })?;
        ticks.tick().await;
        if !event::poll(Duration::ZERO)? {
            if job.is_none()
                && ui.confirm.is_none()
                && std::time::Instant::now() >= progress_at
                && ui
                    .tracking
                    .as_ref()
                    .is_some_and(|(page, _)| ui.page == *page)
                && let Some(target) = ui.target.clone()
            {
                let master = master.clone();
                let snapshot = ui.clone();
                progress_at = std::time::Instant::now() + Duration::from_secs(2);
                job = Some(tokio::spawn(async move {
                    perform(&master, snapshot, target, Operation::Progress).await
                }));
            }
            continue;
        }
        let Event::Key(key) = event::read()? else {
            continue;
        };
        if key.kind != KeyEventKind::Press {
            continue;
        }
        if key.code == KeyCode::Char('q')
            || (key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL))
        {
            if let Some(task) = job {
                task.abort();
            }
            if let Some(task) = refresh {
                task.abort();
            }
            return Ok(());
        }
        if help {
            help = false;
            continue;
        }
        if key.code == KeyCode::Char('?') {
            help = true;
            continue;
        }
        if job.is_some() {
            continue;
        }
        let mut operation = None;
        match key.code {
            KeyCode::Esc if ui.confirm.is_some() => ui.confirm = None,
            KeyCode::Enter if ui.confirm.is_some() => {
                operation = ui.confirm.take();
            }
            _ if ui.confirm.is_some() => {}
            KeyCode::Esc if ui.page == Page::Storage && panels.storage_key(KeyCode::Esc) => {}
            KeyCode::Esc | KeyCode::Char('o') => ui.page = Page::Overview,
            KeyCode::Char('l') => ui.page = Page::Logs,
            KeyCode::Char('w') if ui.page != Page::Logs => {
                ui.worker_index = entries
                    .iter()
                    .position(|(url, _)| Some(url) == focus.as_ref())
                    .unwrap_or(0);
                ui.page = Page::Workers;
            }
            KeyCode::Char('m') => ui.page = Page::Catalog,
            KeyCode::Char('d') => {
                ui.page = Page::Storage;
                operation = Some(Operation::Storage);
            }
            KeyCode::Char('e') => operation = Some(Operation::Open(Page::Engines)),
            KeyCode::Up if ui.page == Page::Workers => {
                ui.worker_index = ui.worker_index.saturating_sub(1)
            }
            KeyCode::Down if ui.page == Page::Workers => {
                ui.worker_index = (ui.worker_index + 1).min(entries.len().saturating_sub(1))
            }
            KeyCode::Enter if ui.page == Page::Workers => {
                let selection = entries.get(ui.worker_index).map(|(url, _)| url.clone());
                if selection != focus {
                    if let Some(task) = refresh.take() {
                        task.abort();
                    }
                    focus = selection;
                    remote.clear();
                    catalog.clear();
                    engines.clear();
                    panels.vram(None);
                    panels.set_storage(Vec::new(), 0);
                    with_catalog = true;
                    refresh_at = std::time::Instant::now();
                    inventory_at = refresh_at;
                    sync_models = true;
                }
                ui.page = Page::Overview;
            }
            KeyCode::Char('i') if ui.page == Page::Catalog => {
                operation = Some(Operation::Open(Page::Models))
            }
            KeyCode::Delete if ui.page == Page::Catalog => {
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
                    ui.note = "Select a model on the current worker to uninstall.".into();
                }
            }
            KeyCode::Enter if ui.page == Page::Catalog => {
                if let Some((row, loaded)) = panels.selected() {
                    if row.engine.as_deref() == Some(crate::inference::engines::speech::NAME) {
                        ui.note = "Start a live session to run this model.".into();
                    } else if remote.iter().any(|m| m.id == row.id) {
                        operation = Some(Operation::Residency {
                            model: row.id.clone(),
                            loaded,
                        });
                    } else {
                        ui.note = "Select a worker that serves this model.".into();
                    }
                }
            }
            KeyCode::Char('r') if ui.page == Page::Catalog => {
                with_catalog = true;
                refresh_at = std::time::Instant::now();
            }
            key if ui.page == Page::Catalog => panels.catalog_key(key),
            KeyCode::Char('r') if ui.page == Page::Storage => operation = Some(Operation::Storage),
            key if ui.page == Page::Storage => {
                panels.storage_key(key);
            }
            key if ui.page == Page::Logs => panels.log_key(key),
            KeyCode::Up if matches!(ui.page, Page::Models | Page::Engines) => {
                ui.selected = ui.selected.saturating_sub(1)
            }
            KeyCode::Down if matches!(ui.page, Page::Models | Page::Engines) => {
                ui.selected = (ui.selected + 1).min(ui.rows.len().saturating_sub(1))
            }
            KeyCode::Char('i' | 'u') if matches!(ui.page, Page::Models | Page::Engines) => {
                ui.confirm = ui
                    .rows
                    .get(ui.selected)
                    .filter(|row| row.operation.is_some())
                    .map(|_| Operation::Install);
            }
            KeyCode::Delete if ui.page == Page::Engines => {
                if let (Some(row), Some(worker)) = (ui.rows.get(ui.selected), ui.target.clone())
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
            KeyCode::Char('p') if matches!(ui.page, Page::Models | Page::Engines) => {
                operation = Some(Operation::Progress)
            }
            KeyCode::Char('c') if matches!(ui.page, Page::Models | Page::Engines) => {
                operation = Some(Operation::Cancel)
            }
            KeyCode::Char('r') if ui.page == Page::Engines => operation = Some(Operation::Release),
            KeyCode::Char('r') if ui.page == Page::Models => {
                operation = Some(Operation::Open(Page::Models))
            }
            _ => {}
        }
        if let Some(operation) = operation {
            let target = if let Operation::Remove { worker, .. } = &operation {
                Some(worker.clone())
            } else if matches!(
                operation,
                Operation::Install | Operation::Progress | Operation::Cancel | Operation::Release
            ) {
                ui.target.clone()
            } else {
                focus.clone()
            };
            if let Some(target) = target {
                let master = master.clone();
                let snapshot = ui.clone();
                ui.note.clear();
                job = Some(tokio::spawn(async move {
                    perform(&master, snapshot, target, operation).await
                }));
            } else {
                ui.note = "Select a registered worker first.".into();
            }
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
    engines: &[Row],
    pending: bool,
    help: bool,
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
        .block(panel(format!(
            "Rune Infer Master v{}",
            env!("CARGO_PKG_VERSION")
        ))),
        header,
    );
    match ui.page {
        Page::Overview => {
            let lines = engines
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
        Page::Models | Page::Engines => {
            let title = if ui.page == Page::Models {
                "Worker model registry"
            } else {
                "Worker engines"
            };
            let target = ui.target.as_ref().map_or(worker, Url::as_str);
            let mut selection =
                TableState::default().with_selected((!ui.rows.is_empty()).then_some(ui.selected));
            let table = if ui.page == Page::Engines {
                Table::new(
                    ui.rows.iter().map(|row| {
                        TableRow::new([
                            row.label.as_str(),
                            row.version.as_deref().unwrap_or("—"),
                            row.available.as_deref().unwrap_or("—"),
                            if row.operation.is_some() { "i" } else { "—" },
                        ])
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
                )
            } else {
                Table::new(
                    ui.rows
                        .iter()
                        .map(|row| TableRow::new([row.label.as_str()])),
                    [Constraint::Min(10)],
                )
            };
            frame.render_stateful_widget(
                table
                    .highlight_symbol("› ")
                    .row_highlight_style(ratatui::style::Style::new().fg(ACCENT))
                    .block(panel(format!("{title} · {target}"))),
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
            "↑↓ select · Enter load/unload · Del uninstall · i registry · s sort · b benchmarks · g task · z size · r refresh · Esc overview"
        }
        Page::Models => {
            "↑↓ select · i install · p progress · c cancel · r refresh · m model catalog · Esc overview"
        }
        Page::Engines => {
            "↑↓ select · i install/update · Del uninstall · r release · p progress · c cancel · Esc overview"
        }
        Page::Storage => "↑↓ select · Enter open · ← back · r rescan · Esc overview",
        Page::Logs => "↑↓ PgUp/PgDn scroll · f follow · w warnings/errors · c clear · Esc overview",
    };
    let status = if let Some(Operation::Remove { label, worker, .. }) = &ui.confirm {
        format!("Enter uninstalls {label} from {worker} · Esc cancels")
    } else if ui.confirm.is_some() {
        "Enter confirms the displayed install/update on this worker · Esc cancels".into()
    } else if pending {
        "Waiting for worker…".into()
    } else {
        ui.note.clone()
    };
    frame.render_widget(
        Paragraph::new(format!("{keys}\n{status}"))
            .wrap(Wrap { trim: true })
            .block(panel("Actions")),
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
                    "Models: Enter loads/unloads; i opens the registry; Del uninstalls.",
                    "Engines: r checks releases; i installs/updates; Del uninstalls.",
                    "Registry and engines: p reads progress; c cancels.",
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
                        &[],
                        false,
                        false,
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
                    "id":"test-model", "name":"Test", "bytes":128, "revision":"rev", "manifest":"checked"
                }])),
                (Method::POST, DOWNLOAD) => {
                    let body = axum::body::to_bytes(request.into_body(), 4096).await.unwrap();
                    assert_eq!(serde_json::from_slice::<Value>(&body).unwrap(),
                        json!({"id":"test-model","revision":"rev","manifest":"checked"}));
                    Json(json!({"phase":"downloading"}))
                }
                (Method::GET, ENGINES) => Json(json!({
                    "engines":[{"name":"llama-cpp","installation_available":true, "installed":true, "managed":true}]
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
        let mut dashboard = Dashboard::new();
        dashboard
            .open(&master, origin.clone(), Page::Models)
            .await
            .unwrap();
        dashboard.operate(&master, Method::POST).await.unwrap();
        assert_eq!(dashboard.note, "downloading");
        dashboard
            .open(&master, origin.clone(), Page::Engines)
            .await
            .unwrap();
        for (method, message) in [
            (Method::POST, "installing"),
            (Method::GET, "verifying"),
            (Method::DELETE, "cancelled"),
        ] {
            dashboard.operate(&master, method).await.unwrap();
            assert_eq!(dashboard.note, message);
        }
        let storage = perform(
            &master,
            dashboard.clone(),
            origin.clone(),
            Operation::Storage,
        )
        .await
        .unwrap();
        assert!(
            matches!(storage, OperationResult::Storage(entries, 0) if entries[0].bytes == 4096)
        );
        let load = perform(
            &master,
            dashboard.clone(),
            origin.clone(),
            Operation::Residency {
                model: "test/model".into(),
                loaded: false,
            },
        )
        .await
        .unwrap();
        assert!(
            matches!(load, OperationResult::Dashboard(result) if result.note == "test/model loaded")
        );
        for (path, label) in [
            (model_path("test/model", None).unwrap(), "test/model"),
            (dashboard.rows[0].remove.clone().unwrap(), "llama-cpp"),
        ] {
            let result = perform(
                &master,
                dashboard.clone(),
                origin.clone(),
                Operation::Remove {
                    worker: origin.clone(),
                    path,
                    label: label.into(),
                },
            )
            .await
            .unwrap();
            assert!(
                matches!(result, OperationResult::Dashboard(result) if result.note == format!("Uninstalled {label}"))
            );
        }
        master.workers.lock().unwrap().clear();
        assert!(
            dashboard
                .operate(&master, Method::POST)
                .await
                .unwrap_err()
                .to_string()
                .contains("no longer registered")
        );
        task.abort();
    }
}
