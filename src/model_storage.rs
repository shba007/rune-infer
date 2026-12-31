//! What is on the disk of the model folders, and which of it no model needs.

use crate::config::ModelRegistry;
use std::{
    collections::{BTreeSet, HashMap, HashSet},
    fs,
    path::{Path, PathBuf},
};

/// What a file is for. Engines also open files that no catalog entry names, such as a decoder
/// next to its encoder, so a file near a model never counts as unused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(test, derive(ts_rs::TS), ts(export))]
pub(crate) enum Usage {
    /// A model names it, or the registry lists it for an installed model.
    Used,
    /// Not named, but in the folder of a model that may need it.
    Nearby,
    /// A download that did not finish.
    Unfinished,
    Unused,
}

#[derive(serde::Serialize, serde::Deserialize)]
#[cfg_attr(test, derive(ts_rs::TS), ts(export, rename = "StorageEntry"))]
pub(crate) struct Entry {
    pub(crate) label: String,
    pub(crate) bytes: u64,
    pub(crate) children: Vec<Entry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) path: Option<String>,
    /// Only for files. Missing from workers older than this field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) usage: Option<Usage>,
    /// The models that use the file, or that it lies beside.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) models: Vec<String>,
    /// The file has more than one name on the disk. Only the first one counts its size.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(crate) linked: bool,
    /// Nothing in it is used, and this worker may delete it.
    #[serde(default)]
    pub(crate) removable: bool,
}

/// The files that models need, looked up by path.
#[derive(Default)]
struct References {
    named: HashMap<PathBuf, BTreeSet<String>>,
    /// Folders that directly hold a named file.
    homes: HashMap<PathBuf, BTreeSet<String>>,
    /// Those folders and everything above them.
    above: HashMap<PathBuf, BTreeSet<String>>,
    shards: HashMap<(PathBuf, String, String), BTreeSet<String>>,
}

impl References {
    /// `catalog` is the file on disk. It holds arguments and settings that the parsed
    /// configuration does not keep as paths, and edits that are not loaded yet.
    fn new(config: &ModelRegistry, catalog: Option<&serde_json::Value>, roots: &[PathBuf]) -> Self {
        let mut references = Self::default();
        let listing = crate::model_registry::bundled_listing().unwrap_or_default();
        for model in config.models.iter().filter(|model| model.is_local()) {
            for path in model_paths(model) {
                references.add(Path::new(path), &model.id);
            }
            let installed = crate::model_registry::resolve_installable_model(&listing, &model.id);
            if let Some(entry) = installed
                && let Some(folder) = Path::new(&model.model_path).parent()
            {
                for file in entry.versions.values().flat_map(|version| &version.files) {
                    let path = crate::model_registry::bundle_path(folder, file);
                    if path.exists() {
                        references.add(&path, &model.id);
                    }
                }
            }
        }
        let models = catalog
            .and_then(|catalog| catalog["models"].as_array())
            .into_iter()
            .flatten();
        for model in models {
            let id = model["id"].as_str().unwrap_or("a model in the catalog");
            let mut texts = Vec::new();
            crate::api::management::strings(model, &mut texts);
            for text in &texts {
                let words = text.split(['"', '\'']).chain(text.split_whitespace());
                for word in words
                    .flat_map(|word| [word, word.split_once('=').map_or("", |(_, value)| value)])
                {
                    let path = Path::new(word.trim());
                    // A slash between two words is the root folder on Linux. A folder above the
                    // models says nothing about any of them.
                    let above = roots
                        .iter()
                        .any(|root| root != path && root.starts_with(path));
                    if !above
                        && (path.is_absolute() || (word.contains(['/', '\\']) && path.exists()))
                    {
                        references.add(path, id);
                    }
                }
            }
        }
        references
    }

    fn add(&mut self, path: &Path, model: &str) {
        // A name can be a link, and both the link and the file behind it are needed.
        for path in [Some(path.to_path_buf()), path.canonicalize().ok()]
            .into_iter()
            .flatten()
        {
            if let Some(folder) = path.parent() {
                let name = path.file_name().and_then(|name| name.to_str());
                if let Some((start, end)) = name.and_then(shard) {
                    let key = (folder.to_path_buf(), start.to_owned(), end.to_owned());
                    self.shards.entry(key).or_default().insert(model.to_owned());
                }
                let note = |map: &mut HashMap<PathBuf, BTreeSet<String>>, folder: &Path| {
                    map.entry(folder.to_path_buf())
                        .or_default()
                        .insert(model.to_owned());
                };
                note(&mut self.homes, folder);
                for folder in folder.ancestors() {
                    note(&mut self.above, folder);
                }
            }
            self.named.entry(path).or_default().insert(model.to_owned());
        }
    }

    fn usage(&self, path: &Path, roots: &[PathBuf]) -> (Usage, Vec<String>) {
        let list = |models: &BTreeSet<String>| models.iter().cloned().collect::<Vec<_>>();
        // A model can also name the whole folder.
        if let Some(models) = path.ancestors().find_map(|path| self.named.get(path)) {
            return (Usage::Used, list(models));
        }
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        let folder = path.parent().unwrap_or(path);
        if let Some((start, end)) = shard(&name) {
            let key = (folder.to_path_buf(), start.to_owned(), end.to_owned());
            if let Some(models) = self.shards.get(&key) {
                return (Usage::Used, list(models));
            }
        }
        if unfinished(&name) {
            return (Usage::Unfinished, Vec::new());
        }
        // The top folder holds everything, so being somewhere below it says nothing.
        let is_root = |folder: &Path| roots.iter().any(|root| root == folder);
        let near = self
            .homes
            .get(folder)
            .or_else(|| {
                folder
                    .ancestors()
                    .take_while(|folder| !is_root(folder))
                    .find_map(|folder| self.homes.get(folder))
            })
            .or_else(|| self.above.get(folder).filter(|_| !is_root(folder)));
        match near {
            Some(models) => (Usage::Nearby, list(models)),
            None => (Usage::Unused, Vec::new()),
        }
    }
}

/// Splits `model-00001-of-00003.gguf` into what all of its parts have in common.
fn shard(name: &str) -> Option<(&str, &str)> {
    let (start, end) = name.rsplit_once("-of-")?;
    let digits = |text: &str| !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit());
    let (start, number) = start.rsplit_once('-')?;
    let total = end.split_once('.').map_or(end, |(total, _)| total);
    (digits(number) && digits(total)).then_some((start, end))
}

fn unfinished(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    [".part", ".partial", ".incomplete", ".crdownload", ".aria2"]
        .iter()
        .any(|ending| name.ends_with(ending))
        || name.contains(".part-")
}

fn model_paths(model: &crate::config::ModelConfig) -> impl Iterator<Item = &str> {
    [
        Some(model.model_path.as_str()),
        model.mmproj_path.as_deref(),
        model.mtp_path.as_deref(),
        model.vae_path.as_deref(),
        model.text_encoder_path.as_deref(),
        model.tokenizer_path.as_deref(),
        model.llm_vision_path.as_deref(),
        model.embeddings_connectors_path.as_deref(),
        model.audio_vae_path.as_deref(),
    ]
    .into_iter()
    .flatten()
    .chain(model.lora.iter().map(|lora| lora.path.as_str()))
}

fn sort(entries: &mut [Entry]) {
    entries.sort_unstable_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.label.cmp(&b.label)));
}

/// Reads a file or folder. `removable` only says so far that all of it could be read, without links.
fn read_entry(
    path: &Path,
    skipped: &mut usize,
    counted: &mut HashSet<(u64, u64)>,
) -> Option<Entry> {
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
    let (mut linked, mut whole) = (false, true);
    let (bytes, children) = if metadata.is_dir() {
        let listing = fs::read_dir(path).inspect_err(|_| *skipped += 1).ok()?;
        let mut children = Vec::new();
        for entry in listing {
            match entry {
                Ok(entry) => match read_entry(&entry.path(), skipped, counted) {
                    Some(entry) => children.push(entry),
                    None => whole = false,
                },
                Err(_) => {
                    whole = false;
                    *skipped += 1;
                }
            }
        }
        sort(&mut children);
        (children.iter().map(|entry| entry.bytes).sum(), children)
    } else if metadata.is_file() {
        let shared = shared_file(path, &metadata);
        linked = shared.is_some();
        let bytes = if shared.is_some_and(|id| !counted.insert(id)) {
            0
        } else {
            allocated_bytes(path, &metadata)
        };
        (bytes, Vec::new())
    } else {
        return None;
    };
    Some(Entry {
        label: path
            .file_name()
            .unwrap_or(path.as_os_str())
            .to_string_lossy()
            .into_owned(),
        bytes,
        children,
        path: path.to_str().map(str::to_owned),
        usage: metadata.is_file().then_some(Usage::Unused),
        models: Vec::new(),
        linked,
        removable: whole,
    })
}

/// Says what each file is for, and which files and folders hold nothing that is needed.
fn judge(entry: &mut Entry, references: &References, roots: &[PathBuf], writable: bool) {
    let path = entry.path.as_deref().map(Path::new);
    if entry.usage.is_some() {
        let (usage, models) = path.map_or((Usage::Used, Vec::new()), |path| {
            references.usage(path, roots)
        });
        entry.usage = Some(usage);
        entry.models = models;
        entry.removable =
            entry.removable && writable && matches!(usage, Usage::Unfinished | Usage::Unused);
        return;
    }
    for child in &mut entry.children {
        judge(child, references, roots, writable);
    }
    entry.removable = entry.removable
        && writable
        && entry.children.iter().all(|child| child.removable)
        && path.is_some_and(|path| {
            !references.named.contains_key(path) && !roots.iter().any(|root| root.starts_with(path))
        });
}

/// The identity of a file that has more than one name.
#[cfg(unix)]
fn shared_file(_: &Path, metadata: &fs::Metadata) -> Option<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    (metadata.nlink() > 1).then(|| (metadata.dev(), metadata.ino()))
}

#[cfg(windows)]
fn shared_file(path: &Path, _: &fs::Metadata) -> Option<(u64, u64)> {
    use std::{mem::MaybeUninit, os::windows::io::AsRawHandle};
    use windows_sys::Win32::Storage::FileSystem::{
        BY_HANDLE_FILE_INFORMATION, GetFileInformationByHandle,
    };
    let file = fs::File::open(path).ok()?;
    let mut info = MaybeUninit::<BY_HANDLE_FILE_INFORMATION>::uninit();
    // The handle is open, and the buffer has the type the call fills.
    let ok = unsafe { GetFileInformationByHandle(file.as_raw_handle(), info.as_mut_ptr()) };
    if ok == 0 {
        return None;
    }
    // On success, Windows initialized the output struct.
    let info = unsafe { info.assume_init() };
    (info.nNumberOfLinks > 1).then(|| {
        let index = u64::from(info.nFileIndexHigh) << 32 | u64::from(info.nFileIndexLow);
        (u64::from(info.dwVolumeSerialNumber), index)
    })
}

#[cfg(not(any(unix, windows)))]
fn shared_file(_: &Path, _: &fs::Metadata) -> Option<(u64, u64)> {
    None
}

/// Containers often mount the model folder read-only.
#[cfg(unix)]
pub(crate) fn writable(folder: &Path) -> bool {
    use std::os::unix::ffi::OsStrExt;
    std::ffi::CString::new(folder.as_os_str().as_bytes())
        // The string is valid and ends in a zero byte for the length of the call.
        .is_ok_and(|path| unsafe { libc::access(path.as_ptr(), libc::W_OK) } == 0)
}

#[cfg(not(unix))]
pub(crate) fn writable(_: &Path) -> bool {
    true
}

#[cfg(unix)]
pub(crate) fn allocated_bytes(_: &Path, metadata: &fs::Metadata) -> u64 {
    use std::os::unix::fs::MetadataExt;
    const STAT_BLOCK_BYTES: u64 = 512;
    metadata.blocks().saturating_mul(STAT_BLOCK_BYTES)
}

#[cfg(windows)]
pub(crate) fn allocated_bytes(path: &Path, metadata: &fs::Metadata) -> u64 {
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
pub(crate) fn allocated_bytes(_: &Path, metadata: &fs::Metadata) -> u64 {
    metadata.len()
}

/// The model folders, each once and in order.
fn model_roots(managed_root: &Path, config: &ModelRegistry, skipped: &mut usize) -> Vec<PathBuf> {
    let mut roots: Vec<_> = config
        .server
        .model_storage_roots
        .iter()
        .chain(config.server.model_install_root.iter())
        .filter_map(|path| path.canonicalize().inspect_err(|_| *skipped += 1).ok())
        .chain(managed_root.canonicalize().ok())
        .collect();
    roots.sort_unstable();
    roots.dedup();
    roots
}

pub(crate) fn scan(
    managed_root: &Path,
    config: &ModelRegistry,
    catalog: Option<&serde_json::Value>,
) -> (Vec<Entry>, usize) {
    let mut skipped = 0;
    let roots = model_roots(managed_root, config, &mut skipped);
    let references = References::new(config, catalog, &roots);
    let mut counted = HashSet::new();
    let mut included: Vec<PathBuf> = Vec::new();
    let mut entries = Vec::new();
    for root in &roots {
        if included.iter().any(|parent| root.starts_with(parent)) {
            continue;
        }
        if let Some(mut entry) = read_entry(root, &mut skipped, &mut counted) {
            judge(&mut entry, &references, &roots, writable(root));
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
            included.push(root.clone());
        }
    }
    let mut seen = HashSet::new();
    for model in config.models.iter().filter(|model| model.is_local()) {
        let mut files: Vec<_> = model_paths(model)
            .filter_map(|path| Path::new(path).canonicalize().ok())
            .filter(|path| {
                !included.iter().any(|root| path.starts_with(root)) && seen.insert(path.clone())
            })
            .filter_map(|path| read_entry(&path, &mut skipped, &mut counted))
            .collect();
        // Outside the model folders, only what a model names is known.
        for file in &mut files {
            judge(file, &references, &roots, false);
        }
        if !files.is_empty() {
            sort(&mut files);
            entries.push(Entry {
                label: model.id.clone(),
                bytes: files.iter().map(|file| file.bytes).sum(),
                children: files,
                path: None,
                usage: None,
                models: Vec::new(),
                linked: false,
                removable: false,
            });
        }
    }
    sort(&mut entries);
    (entries, skipped)
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// It is gone, or no longer has the size that was shown.
    Changed,
    /// A model may need it, or this worker cannot delete it.
    Kept,
    Failed(String),
}

/// Deletes one file or folder that nothing needs, for good. It reads the disk again first, so
/// an old listing cannot delete a file that a model has started to use.
pub(crate) fn remove(
    managed_root: &Path,
    config: &ModelRegistry,
    catalog: Option<&serde_json::Value>,
    target: &str,
    bytes: u64,
) -> Result<(), Refusal> {
    fn find<'a>(entries: &'a [Entry], target: &str) -> Option<&'a Entry> {
        entries.iter().find_map(|entry| {
            if entry.path.as_deref() == Some(target) {
                Some(entry)
            } else {
                find(&entry.children, target)
            }
        })
    }
    let (entries, _) = scan(managed_root, config, catalog);
    let entry = find(&entries, target).ok_or(Refusal::Changed)?;
    if entry.bytes != bytes {
        return Err(Refusal::Changed);
    }
    if !entry.removable {
        return Err(Refusal::Kept);
    }
    let path = Path::new(target);
    let removed = if entry.usage.is_some() {
        fs::remove_file(path)
    } else {
        fs::remove_dir_all(path)
    };
    removed.map_err(|error| Refusal::Failed(error.to_string()))?;
    // Folders that held nothing else go too, up to the model folder.
    let roots = model_roots(managed_root, config, &mut 0);
    for folder in path.ancestors().skip(1) {
        if roots.iter().any(|root| root.starts_with(folder)) || fs::remove_dir(folder).is_err() {
            break;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Folder(PathBuf);
    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn write(root: &Path, name: &str) {
        let path = root.join(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, name).unwrap();
    }

    /// A model folder with one configured model per case.
    fn fixture(name: &str) -> (Folder, ModelRegistry, serde_json::Value) {
        let root = std::env::temp_dir().join(format!("rune-storage-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let root = root.canonicalize().unwrap();
        for name in [
            "acme/split/big-00001-of-00002.gguf",
            "acme/split/big-00002-of-00002.gguf",
            "acme/split/big-00001-of-00003.gguf",
            "acme/split/fetch.gguf.part",
            "acme/pair/encoder.onnx",
            "acme/pair/decoder.onnx",
            "acme/pair/parts/extra.bin",
            "acme/adapter/style.safetensors",
            "old/forgotten/weights.gguf",
            "old/forgotten/config.json",
        ] {
            write(&root, name);
        }
        let path = |name: &str| root.join(name).to_str().unwrap().to_owned();
        let model = |id: &str, file: &str, args: String| {
            serde_json::json!({ "id": id, "name": id, "description": format!("text {} image", root.ancestors().last().unwrap().display()), "modality": "Text",
                "capabilities": ["Chat"], "engine": { "supported": ["llama-server"] },
                "max_context_length": 4096, "sampling": {}, "extra": {},
                "local": { "path": path(file), "args": args } })
        };
        let catalog = serde_json::json!({ "schema_version": 3, "models": [
            model("split", "acme/split/big-00001-of-00002.gguf", String::new()),
            model("pair", "acme/pair/encoder.onnx",
                format!("--lora=\"{}\"", path("acme/adapter/style.safetensors"))),
        ] });
        let mut config = ModelRegistry::default();
        config.server.model_storage_roots = vec![root.clone()];
        (Folder(root), config, catalog)
    }

    fn files(entries: &[Entry], out: &mut HashMap<String, (Usage, bool)>) {
        for entry in entries {
            if let Some(usage) = entry.usage {
                out.insert(entry.label.clone(), (usage, entry.removable));
            }
            files(&entry.children, out);
        }
    }

    #[test]
    fn only_files_that_no_model_can_need_may_be_deleted() {
        let (folder, config, catalog) = fixture("usage");
        let (entries, skipped) = scan(&folder.0, &config, Some(&catalog));
        assert_eq!(skipped, 0);
        let mut found = HashMap::new();
        files(&entries, &mut found);
        for (name, expected) in [
            ("big-00001-of-00002.gguf", (Usage::Used, false)),
            ("big-00002-of-00002.gguf", (Usage::Used, false)),
            // Part of another set of files, but beside a model.
            ("big-00001-of-00003.gguf", (Usage::Nearby, false)),
            ("fetch.gguf.part", (Usage::Unfinished, true)),
            ("encoder.onnx", (Usage::Used, false)),
            ("decoder.onnx", (Usage::Nearby, false)),
            ("extra.bin", (Usage::Nearby, false)),
            // Named only in the engine arguments.
            ("style.safetensors", (Usage::Used, false)),
            ("weights.gguf", (Usage::Unused, true)),
            ("config.json", (Usage::Unused, true)),
        ] {
            assert_eq!(found[name], expected, "{name}");
        }
        let removable: Vec<_> = entries
            .iter()
            .filter(|entry| entry.removable)
            .map(|entry| entry.label.as_str())
            .collect();
        assert_eq!(removable, ["old/forgotten"]);
    }

    #[test]
    fn deleting_checks_the_disk_again_and_leaves_models_alone() {
        let (folder, config, catalog) = fixture("remove");
        let root = &folder.0;
        let path = |name: &str| root.join(name).to_str().unwrap().to_owned();
        let size = |target: &str| {
            fn total(path: &Path) -> u64 {
                let meta = fs::metadata(path).unwrap();
                if meta.is_file() {
                    return allocated_bytes(path, &meta);
                }
                fs::read_dir(path)
                    .unwrap()
                    .map(|entry| total(&entry.unwrap().path()))
                    .sum()
            }
            total(Path::new(target))
        };
        let delete = |target: &str, bytes| remove(root, &config, Some(&catalog), target, bytes);

        for kept in ["acme/pair/decoder.onnx", "acme/split", "acme/adapter"] {
            let kept = path(kept);
            assert_eq!(delete(&kept, size(&kept)), Err(Refusal::Kept), "{kept}");
            assert!(Path::new(&kept).exists());
        }
        let forgotten = path("old/forgotten");
        let bytes = size(&forgotten);
        assert_eq!(delete(&forgotten, bytes + 1), Err(Refusal::Changed));
        // Neither the model folder nor anything outside it is listed.
        for outside in [root.to_str().unwrap().to_owned(), path("..")] {
            assert_eq!(delete(&outside, 0), Err(Refusal::Changed));
        }
        // A model that starts to use it protects it, even before the catalog is loaded.
        let mut claimed = catalog.clone();
        claimed["models"][0]["local"]["path"] = path("old/forgotten/weights.gguf").into();
        assert_eq!(
            remove(root, &config, Some(&claimed), &forgotten, bytes),
            Err(Refusal::Kept)
        );
        assert_eq!(delete(&forgotten, bytes), Ok(()));
        // Its empty parent goes too, and the model folder stays.
        assert!(!root.join("old").exists());
        assert!(root.join("acme/pair/encoder.onnx").exists());
    }

    #[test]
    fn a_file_with_two_names_is_counted_once() {
        let (folder, config, catalog) = fixture("links");
        let root = &folder.0;
        fs::write(root.join("old/forgotten/weights.gguf"), vec![1; 100_000]).unwrap();
        let before: u64 = scan(root, &config, Some(&catalog))
            .0
            .iter()
            .map(|e| e.bytes)
            .sum();
        fs::create_dir_all(root.join("copy/two")).unwrap();
        fs::hard_link(
            root.join("old/forgotten/weights.gguf"),
            root.join("copy/two/same.gguf"),
        )
        .unwrap();
        let after: u64 = scan(root, &config, Some(&catalog))
            .0
            .iter()
            .map(|e| e.bytes)
            .sum();
        assert_eq!(before, after);
    }
}
