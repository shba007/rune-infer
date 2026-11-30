use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, TryRecvError};

use ratatui::Frame;
use ratatui::crossterm::event::KeyCode;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::Style;
use ratatui::widgets::{Paragraph, Row, Table, TableState};

use crate::config::ModelRegistry;
use crate::inference::engines::download::format_bytes;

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

struct Entry {
    label: String,
    path: PathBuf,
    bytes: u64,
    children: Vec<Entry>,
}

impl StorageView {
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
                    self.entries = entries;
                    self.skipped = skipped;
                    self.parents.clear();
                    self.table = TableState::default().with_selected(Some(0));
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

fn sort(entries: &mut [Entry]) {
    entries.sort_unstable_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.label.cmp(&b.label)));
}

fn read_entry(path: &Path, skipped: &mut usize) -> Option<Entry> {
    let metadata = fs::symlink_metadata(path)
        .inspect_err(|_| *skipped += 1)
        .ok()?;
    if metadata.is_symlink() {
        return None;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        use windows_sys::Win32::Storage::FileSystem::FILE_ATTRIBUTE_REPARSE_POINT;
        if metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
            return None;
        }
    }
    let (bytes, children) = if metadata.is_dir() {
        let listing = fs::read_dir(path).inspect_err(|_| *skipped += 1).ok()?;
        let mut children = Vec::new();
        for entry in listing {
            match entry {
                Ok(entry) => children.extend(read_entry(&entry.path(), skipped)),
                Err(_) => *skipped += 1,
            }
        }
        sort(&mut children);
        (children.iter().map(|entry| entry.bytes).sum(), children)
    } else if metadata.is_file() {
        (allocated_bytes(path, &metadata), Vec::new())
    } else {
        return None;
    };
    Some(Entry {
        label: path
            .file_name()
            .unwrap_or(path.as_os_str())
            .to_string_lossy()
            .into_owned(),
        path: path.to_path_buf(),
        bytes,
        children,
    })
}

#[cfg(unix)]
fn allocated_bytes(_: &Path, metadata: &fs::Metadata) -> u64 {
    use std::os::unix::fs::MetadataExt;
    const STAT_BLOCK_BYTES: u64 = 512;
    metadata.blocks().saturating_mul(STAT_BLOCK_BYTES)
}

#[cfg(windows)]
fn allocated_bytes(path: &Path, metadata: &fs::Metadata) -> u64 {
    use std::{mem::MaybeUninit, os::windows::io::AsRawHandle};
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_STANDARD_INFO, FileStandardInfo, GetFileInformationByHandleEx,
    };
    let Ok(file) = fs::File::open(path) else {
        return metadata.len();
    };
    let mut info = MaybeUninit::<FILE_STANDARD_INFO>::uninit();
    // The buffer has the exact type and size required by FileStandardInfo.
    let ok = unsafe {
        GetFileInformationByHandleEx(
            file.as_raw_handle(),
            FileStandardInfo,
            info.as_mut_ptr().cast(),
            size_of::<FILE_STANDARD_INFO>() as u32,
        )
    };
    if ok == 0 {
        return metadata.len();
    }
    // On success, Windows initialized the output struct.
    u64::try_from(unsafe { info.assume_init() }.AllocationSize).unwrap_or(metadata.len())
}

#[cfg(not(any(unix, windows)))]
fn allocated_bytes(_: &Path, metadata: &fs::Metadata) -> u64 {
    metadata.len()
}

fn scan(managed_root: PathBuf, config: &ModelRegistry) -> (Vec<Entry>, usize) {
    let mut skipped = 0;
    let mut roots: Vec<_> = config
        .server
        .model_storage_roots
        .iter()
        .chain(config.server.model_install_root.iter())
        .filter_map(|path| path.canonicalize().inspect_err(|_| skipped += 1).ok())
        .chain(managed_root.canonicalize().ok())
        .collect();
    roots.sort_unstable();
    roots.dedup();
    let mut included: Vec<PathBuf> = Vec::new();
    let mut entries = Vec::new();
    for root in roots {
        if included.iter().any(|parent| root.starts_with(parent)) {
            continue;
        }
        if let Some(entry) = read_entry(&root, &mut skipped) {
            // Managed stores use creator/family directories. Show the families
            // together at the top level instead of grouping the ranking by creator.
            for creator in entry.children {
                if creator.children.is_empty() {
                    entries.push(creator);
                } else {
                    for mut family in creator.children {
                        family.label = format!("{}/{}", creator.label, family.label);
                        entries.push(family);
                    }
                }
            }
            included.push(root);
        }
    }
    let mut seen = HashSet::new();
    for model in config.models.iter().filter(|model| model.is_local()) {
        let paths = [
            Some(model.model_path.as_str()),
            model.mmproj_path.as_deref(),
            model.mtp_path.as_deref(),
            model.vae_path.as_deref(),
            model.text_encoder_path.as_deref(),
            model.tokenizer_path.as_deref(),
            model.llm_vision_path.as_deref(),
            model.embeddings_connectors_path.as_deref(),
            model.audio_vae_path.as_deref(),
        ];
        let mut files: Vec<_> = paths
            .into_iter()
            .flatten()
            .chain(model.lora.iter().map(|lora| lora.path.as_str()))
            .filter_map(|path| Path::new(path).canonicalize().ok())
            .filter(|path| {
                !included.iter().any(|root| path.starts_with(root)) && seen.insert(path.clone())
            })
            .filter_map(|path| read_entry(&path, &mut skipped))
            .collect();
        if !files.is_empty() {
            sort(&mut files);
            entries.push(Entry {
                label: model.id.clone(),
                path: PathBuf::from(&model.model_path),
                bytes: files.iter().map(|file| file.bytes).sum(),
                children: files,
            });
        }
    }
    sort(&mut entries);
    (entries, skipped)
}

#[cfg(test)]
mod tests {
    use super::*;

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
