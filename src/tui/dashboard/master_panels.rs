use super::*;
use crate::model_storage::Entry;
use ratatui::crossterm::event::KeyCode;

pub(crate) struct ModelSnapshot {
    pub(crate) row: ModelRow,
    pub(crate) resident: Option<bool>,
    pub(crate) loading: bool,
    pub(crate) load_ms: Option<u64>,
    pub(crate) installed: bool,
    pub(crate) download_bytes: Option<u64>,
}

pub(crate) struct MasterPanels(App);

impl MasterPanels {
    pub(crate) fn new() -> Self {
        Self(App::new())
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
                    installed: false,
                    download_bytes: None,
                    status: Status::Idle,
                    requests: 0,
                    errors: 0,
                    tps_sum: 0.0,
                    tps_n: 0,
                    last_used: None,
                    original_index,
                });
            model.row = snapshot.row;
            model.installed = snapshot.installed;
            model.download_bytes = snapshot.download_bytes;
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
        self.0.vram = value;
    }

    pub(crate) fn set_storage(&mut self, entries: Vec<Entry>, skipped: usize) {
        self.0.storage.replace(entries, skipped);
    }

    pub(crate) fn catalog_key(&mut self, code: KeyCode) {
        let app = &mut self.0;
        match code {
            KeyCode::Up => app.model_selected = app.model_selected.saturating_sub(1),
            KeyCode::Down => {
                let total = app.filtered_model_indices().len();
                app.model_selected = (app.model_selected + 1).min(total.saturating_sub(1));
            }
            KeyCode::Char('s') => app.cycle_model_sort(),
            KeyCode::Char('b') => app.benchmark_view = !app.benchmark_view,
            KeyCode::Char('g') => app.cycle_task_filter(),
            KeyCode::Char('z') => app.cycle_size_filter(),
            _ => {}
        }
    }

    pub(crate) fn storage_key(&mut self, code: KeyCode) -> bool {
        self.0.storage.on_key(code)
    }

    pub(crate) fn log_key(&mut self, code: KeyCode) {
        let app = &mut self.0;
        match code {
            KeyCode::Up | KeyCode::PageUp => {
                app.follow = false;
                let count = if code == KeyCode::PageUp { 15 } else { 1 };
                app.log_scroll = app.log_scroll.saturating_sub(count);
            }
            KeyCode::Down => app.log_scroll += 1,
            KeyCode::PageDown => app.log_scroll += 15,
            KeyCode::Char('c') => {
                app.logs.clear();
                app.log_scroll = 0;
            }
            KeyCode::Char('f') => app.follow = true,
            KeyCode::Char('w') => {
                app.errors_only = !app.errors_only;
                app.follow = true;
            }
            _ => {}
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
