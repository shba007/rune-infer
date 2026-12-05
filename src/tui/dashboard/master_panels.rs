use super::*;
use crate::model_storage::Entry;

pub(crate) struct ModelSnapshot {
    pub(crate) row: ModelRow,
    pub(crate) resident: Option<bool>,
    pub(crate) loading: bool,
    pub(crate) load_ms: Option<u64>,
}

pub(crate) struct MasterPanels(App);

impl MasterPanels {
    pub(crate) fn new(address: String) -> Self {
        Self(App::new(
            DashboardInfo {
                version: env!("CARGO_PKG_VERSION"),
                addr: address,
                auth_enabled: true,
                exposed_to_network: false,
                root: PathBuf::new(),
                config_path: PathBuf::new(),
                server_path: PathBuf::new(),
                server: Default::default(),
                model_registry_path: None,
                models: Vec::new(),
            },
            Arc::new(Mutex::new(None)),
        ))
    }

    pub(crate) fn sync_models(&mut self, snapshots: Vec<ModelSnapshot>) {
        let app = &mut self.0;
        let selected = app.selected_model().map(|model| model.row.id.clone());
        let mut previous: HashMap<_, _> = app
            .models
            .drain(..)
            .map(|model| (model.row.id.clone(), model))
            .collect();
        for (original_index, snapshot) in snapshots.into_iter().enumerate() {
            let mut model = previous
                .remove(&snapshot.row.id)
                .unwrap_or_else(|| ModelState {
                    row: snapshot.row.clone(),
                    status: Status::Idle,
                    requests: 0,
                    errors: 0,
                    tps_sum: 0.0,
                    tps_n: 0,
                    last_used: None,
                    original_index,
                });
            model.row = snapshot.row;
            model.original_index = original_index;
            model.status = if snapshot.loading {
                match model.status {
                    Status::Loading(since) => Status::Loading(since),
                    _ => Status::Loading(Instant::now()),
                }
            } else if snapshot.resident == Some(true) {
                Status::Loaded {
                    load_ms: snapshot.load_ms.unwrap_or_default(),
                    detail: model.row.engine.clone().unwrap_or_default(),
                }
            } else {
                Status::Idle
            };
            app.models.push(model);
        }
        app.apply_model_sort();
        app.model_selected = selected
            .and_then(|id| {
                app.filtered_model_indices()
                    .iter()
                    .position(|i| app.models[*i].row.id == id)
            })
            .unwrap_or_else(|| {
                app.model_selected
                    .min(app.filtered_model_indices().len().saturating_sub(1))
            });
    }

    pub(crate) fn selected(&self) -> Option<(&ModelRow, bool)> {
        let model = self.0.selected_model()?;
        Some((&model.row, matches!(model.status, Status::Loaded { .. })))
    }

    pub(crate) fn action_note(&mut self, note: String) {
        self.0.model_action_status = Some(note);
    }

    pub(crate) fn vram(&mut self, value: Option<(u64, u64)>) {
        if let Ok(mut vram) = self.0.vram.lock() {
            *vram = value;
        }
    }

    pub(crate) fn set_storage(&mut self, entries: Vec<Entry>, skipped: usize) {
        self.0.storage.replace(entries, skipped);
    }

    pub(crate) fn catalog_key(&mut self, code: KeyCode) {
        if matches!(
            code,
            KeyCode::Up | KeyCode::Down | KeyCode::Char('s' | 'b' | 'g' | 'z')
        ) {
            self.0.tab = Tab::Models;
            self.0.on_key(code, KeyModifiers::NONE);
        }
    }

    pub(crate) fn storage_key(&mut self, code: KeyCode) -> bool {
        self.0.storage.on_key(code)
    }

    pub(crate) fn log_key(&mut self, code: KeyCode) {
        if matches!(
            code,
            KeyCode::Up
                | KeyCode::Down
                | KeyCode::PageUp
                | KeyCode::PageDown
                | KeyCode::Char('c' | 'f' | 'w')
        ) {
            self.0.tab = Tab::Logs;
            self.0.on_key(code, KeyModifiers::NONE);
        }
    }

    pub(crate) fn record(&mut self, event: UiEvent) {
        if let UiEvent::Request(request) = &event
            && request.phase.is_finished()
        {
            self.log(
                if request.phase == RequestPhase::Failed {
                    Level::WARN
                } else {
                    Level::INFO
                },
                format!(
                    "{} · HTTP {} · {} ms",
                    request.model, request.status, request.latency_ms
                ),
            );
        }
        self.0.on_event(event);
    }

    pub(crate) fn log(&mut self, level: Level, message: String) {
        self.0.on_event(UiEvent::Log(LogLine {
            ts: chrono::Local::now().format("%H:%M:%S").to_string(),
            level,
            target: "master".into(),
            message,
        }));
    }

    pub(crate) fn draw_catalog(&self, frame: &mut Frame, area: Rect) {
        draw_all_models(frame, area, &self.0);
    }

    pub(crate) fn draw_storage(&mut self, frame: &mut Frame, area: Rect) {
        self.0.storage.draw(frame, area);
    }

    pub(crate) fn draw_logs(&mut self, frame: &mut Frame, area: Rect) {
        draw_logs(frame, area, &mut self.0);
    }

    pub(crate) fn draw_overview(
        &mut self,
        frame: &mut Frame,
        area: Rect,
        worker: &str,
        engines: &[String],
    ) {
        self.0.tick = self.0.tick.wrapping_add(1);
        let [top, middle, bottom] = Layout::vertical([
            Constraint::Percentage(42),
            Constraint::Percentage(35),
            Constraint::Percentage(23),
        ])
        .areas(area);
        let [models, inventory] =
            Layout::horizontal([Constraint::Percentage(62), Constraint::Percentage(38)]).areas(top);
        let [requests, stats] =
            Layout::horizontal([Constraint::Percentage(62), Constraint::Percentage(38)])
                .areas(middle);
        draw_models(frame, models, &self.0);
        frame.render_widget(
            List::new(engines.iter().map(String::as_str))
                .block(panel(format!("Engines · {worker}"))),
            inventory,
        );
        draw_requests(frame, requests, &self.0);
        draw_stats(frame, stats, &self.0);
        draw_recent_logs(frame, bottom, &self.0);
    }
}
