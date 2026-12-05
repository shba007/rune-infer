use std::sync::mpsc::{self, Receiver, TryRecvError};

use ratatui::Frame;
use ratatui::crossterm::event::KeyCode;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::Style;
use ratatui::widgets::{Paragraph, Row, Table, TableState};

use crate::config::ModelRegistry;
use crate::inference::engines::download::format_bytes;
use crate::model_storage::{Entry, scan};

use super::DashboardInfo;
use super::theme::{ACCENT, DIM, panel};

#[derive(Default)]
pub(super) struct StorageView {
    entries: Vec<Entry>,
    parents: Vec<usize>,
    table: TableState,
    skipped: usize,
    refresh: bool,
    scan: Option<Receiver<(Vec<Entry>, usize)>>,
}

impl StorageView {
    pub(super) fn replace(&mut self, entries: Vec<Entry>, skipped: usize) {
        self.entries = entries;
        self.skipped = skipped;
        self.parents.clear();
        self.table = TableState::default().with_selected(Some(0));
    }

    pub(super) fn refresh(&mut self) {
        self.refresh = true;
    }

    pub(super) fn process(
        &mut self,
        info: &DashboardInfo,
        state: Option<&crate::inference::AppState>,
    ) {
        if let Some(result) = self.scan.as_ref().map(Receiver::try_recv) {
            match result {
                Ok((entries, skipped)) => {
                    self.replace(entries, skipped);
                    self.scan = None;
                }
                Err(TryRecvError::Disconnected) => {
                    self.skipped += 1;
                    self.scan = None;
                }
                Err(TryRecvError::Empty) => {}
            }
        }
        if self.refresh && self.scan.is_none() {
            self.refresh = false;
            let root = info.root.join("models");
            let config = state
                .and_then(|state| state.registry.lock().ok())
                .map(|registry| registry.config.clone());
            let server = info.server_path.clone();
            let catalog = info.config_path.clone();
            let (sender, receiver) = mpsc::channel();
            self.scan = Some(receiver);
            std::thread::spawn(move || {
                let config = config.unwrap_or_else(|| {
                    ModelRegistry::from_files(server, catalog).unwrap_or_default()
                });
                let _ = sender.send(scan(root, &config));
            });
        }
    }

    pub(super) fn on_key(&mut self, key: KeyCode) -> bool {
        let (entries, _) = current_level(&self.entries, &self.parents);
        let selected = self.table.selected().unwrap_or(0);
        match key {
            KeyCode::Up => self.table.select(Some(selected.saturating_sub(1))),
            KeyCode::Down => self
                .table
                .select(Some((selected + 1).min(entries.len().saturating_sub(1)))),
            KeyCode::Enter | KeyCode::Right => {
                if entries
                    .get(selected)
                    .is_some_and(|entry| !entry.children.is_empty())
                {
                    self.parents.push(selected);
                    self.table = TableState::default().with_selected(Some(0));
                }
            }
            KeyCode::Backspace | KeyCode::Left | KeyCode::Esc => {
                if let Some(parent) = self.parents.pop() {
                    self.table = TableState::default().with_selected(Some(parent));
                } else {
                    return false;
                }
            }
            KeyCode::Char('r') => self.refresh(),
            _ => return false,
        }
        true
    }

    pub(super) fn draw(&mut self, f: &mut Frame, area: Rect) {
        let [table_area, details] =
            Layout::vertical([Constraint::Min(3), Constraint::Length(2)]).areas(area);
        let (entries, folder) = current_level(&self.entries, &self.parents);
        let total: u64 = entries.iter().map(|entry| entry.bytes).sum();
        let title = folder.map_or("Model storage", |entry| entry.label.as_str());
        let selected = self
            .table
            .selected()
            .and_then(|index| entries.get(index))
            .map_or_else(String::new, |entry| entry.path.display().to_string());
        let rows = entries.iter().map(|entry| {
            let size = format_bytes(entry.bytes);
            let name = if entry.children.is_empty() {
                entry.label.clone()
            } else {
                format!("{}/", entry.label)
            };
            Row::new([size, name])
        });
        let table = Table::new(rows, [Constraint::Length(13), Constraint::Min(10)])
            .header(Row::new(["Size", "Model / file"]).style(Style::new().fg(DIM)))
            .row_highlight_style(Style::new().fg(ACCENT))
            .highlight_symbol("> ")
            .block(panel(title));
        f.render_stateful_widget(table, table_area, &mut self.table);
        let status = if self.scan.is_some() {
            "Scanning model storage…".to_string()
        } else if entries.is_empty() {
            "No local model files found".to_string()
        } else {
            format!(
                "{} in files · {} entries",
                format_bytes(total),
                entries.len()
            )
        };
        let status = if self.skipped > 0 {
            format!("{status} · {} unreadable paths", self.skipped)
        } else {
            status
        };
        f.render_widget(
            Paragraph::new(format!("{status}\n{selected}")).style(Style::new().fg(DIM)),
            details,
        );
    }
}

fn current_level<'a>(
    mut entries: &'a [Entry],
    parents: &[usize],
) -> (&'a [Entry], Option<&'a Entry>) {
    let mut folder = None;
    for &index in parents {
        let entry = &entries[index];
        folder = Some(entry);
        entries = &entry.children;
    }
    (entries, folder)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_storage::allocated_bytes;
    use std::fs;

    #[test]
    fn storage_sorts_families_across_roots_and_can_open_a_bundle() {
        let fixture =
            std::env::temp_dir().join(format!("rune-storage-{}", crate::setup::generate_api_key()));
        let managed = fixture.join("models");
        let external = fixture.join("model-store");
        let large = external.join("lab/large");
        let small = managed.join("creator/small");
        fs::create_dir_all(&large).unwrap();
        fs::create_dir_all(&small).unwrap();
        let main = large.join("model.gguf");
        let projector = large.join("projector.gguf");
        fs::write(&main, vec![1; 96 * 1024]).unwrap();
        fs::write(&projector, vec![2; 32 * 1024]).unwrap();
        fs::write(small.join("model.onnx"), b"model").unwrap();
        let mut config = ModelRegistry::new();
        config.server.model_storage_roots = vec![external, large];

        let (entries, skipped) = scan(managed, &config);
        assert_eq!(skipped, 0);
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].label, "lab/large");
        assert_eq!(entries[1].label, "creator/small");
        assert_eq!(
            entries[0].bytes,
            allocated_bytes(&main, &fs::metadata(&main).unwrap())
                + allocated_bytes(&projector, &fs::metadata(&projector).unwrap())
        );
        let mut view = StorageView {
            entries,
            ..Default::default()
        };
        assert!(view.on_key(KeyCode::Enter));
        let (children, folder) = current_level(&view.entries, &view.parents);
        assert_eq!(folder.unwrap().label, "lab/large");
        assert_eq!(children[0].label, "model.gguf");
        assert!(view.on_key(KeyCode::Left));
        assert!(view.parents.is_empty());
        fs::remove_dir_all(fixture).unwrap();
    }
}
