use crate::config::ModelRegistry;
use std::collections::HashSet;
use std::{
    fs,
    path::{Path, PathBuf},
};

#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct Entry {
    pub(crate) label: String,
    #[cfg(feature = "tui")]
    #[serde(skip)]
    pub(crate) path: PathBuf,
    pub(crate) bytes: u64,
    pub(crate) children: Vec<Entry>,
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
        #[cfg(feature = "tui")]
        path: path.to_path_buf(),
        bytes,
        children,
    })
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

pub(crate) fn scan(managed_root: PathBuf, config: &ModelRegistry) -> (Vec<Entry>, usize) {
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
                #[cfg(feature = "tui")]
                path: PathBuf::from(&model.model_path),
                bytes: files.iter().map(|file| file.bytes).sum(),
                children: files,
            });
        }
    }
    sort(&mut entries);
    (entries, skipped)
}
