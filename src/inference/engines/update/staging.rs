use super::{
    AppState, BackupKind, EngineKind, ProgressReporter, UpdateEvent, UpdateResult,
    cleanup_backup_for, download, publish,
};
use crate::inference::EngineUpdateGuard;
use std::{
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};

pub(super) fn reserve(
    state: &Arc<AppState>,
    kind: EngineKind,
    stop: &AtomicBool,
    events: &ProgressReporter,
    cancelled: &str,
) -> UpdateResult<EngineUpdateGuard> {
    events(UpdateEvent::Progress("Waiting for models to unload".into()));
    loop {
        if stop.load(Ordering::Relaxed) {
            return Err(cancelled.into());
        }
        if let Some(guard) = state.try_reserve_engine_update(kind) {
            return Ok(guard);
        }
        std::thread::sleep(Duration::from_millis(300));
    }
}

pub(super) fn report(events: &ProgressReporter, progress: download::DownloadProgress) {
    let status = if progress.extracting {
        format!("Extracting {}", progress.filename)
    } else if let Some(total) = progress.total {
        format!(
            "Downloading {} · {} / {}",
            progress.filename,
            download::format_bytes(progress.downloaded),
            download::format_bytes(total)
        )
    } else {
        format!(
            "Downloading {} · {}",
            progress.filename,
            download::format_bytes(progress.downloaded)
        )
    };
    events(UpdateEvent::Progress(status));
    events(UpdateEvent::Download(progress));
}

pub(super) fn download_package(
    client: &reqwest::blocking::Client,
    stage: &Path,
    name: &str,
    url: &str,
    digest: &str,
    size: Option<u64>,
    prefix: &str,
    events: &ProgressReporter,
) -> UpdateResult<()> {
    let events = events.clone();
    download::with_progress(
        move |progress| {
            let complete = !progress.extracting && progress.total == Some(progress.downloaded);
            report(&events, progress);
            if complete {
                events(UpdateEvent::Progress("Verifying checksum".into()));
            }
        },
        || download::download_and_extract_sized(client, url, stage, name, prefix, digest, size),
    )
    .map_err(|e| e.to_string())
}

pub(super) fn cleanup(bin: &Path, stage: &Path) {
    // Never follow a substituted staging link to another managed engine.
    if stage.parent() == Some(bin)
        && std::fs::symlink_metadata(stage).is_ok_and(|meta| meta.is_dir() && !meta.is_symlink())
    {
        let _ = std::fs::remove_dir_all(stage);
    }
}

pub(super) fn with_update_stage(
    bin: &Path,
    label: &str,
    work: impl FnOnce(&Path, &Path) -> UpdateResult<String>,
) -> UpdateResult<String> {
    let id = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|e| e.to_string())?
        .as_nanos();
    let stage = bin.join(format!(".{label}-update-{}-{id}", std::process::id()));
    let backup = bin.join(format!(".{label}-backup-{}-{id}", std::process::id()));
    std::fs::create_dir(&stage).map_err(|e| e.to_string())?;
    let result = work(&stage, &backup);
    cleanup(bin, &stage);
    result
}

pub(super) fn update_archive(
    bin: &Path,
    current: &Path,
    kind: BackupKind,
    stop: &AtomicBool,
    events: &ProgressReporter,
    expected_tag: &str,
    prepare: impl FnOnce(&Path) -> UpdateResult<()>,
) -> UpdateResult<String> {
    let label = match kind {
        BackupKind::Audio => "audio",
        BackupKind::Whisper => "whisper",
        BackupKind::Crispasr => "crispasr",
    };
    with_update_stage(bin, label, |stage, backup| {
        if stop.load(Ordering::Relaxed) {
            return Err("Update cancelled".into());
        }
        prepare(stage)?;
        if stop.load(Ordering::Relaxed) {
            return Err("Update cancelled".into());
        }
        events(UpdateEvent::Progress("Installing verified engine".into()));
        publish(current, stage, backup)?;
        match cleanup_backup_for(backup, current, kind) {
            Ok(true) => Ok(format!(
                "Updated to {expected_tag}; old engine files removed"
            )),
            Ok(false) => Ok(format!(
                "Updated to {expected_tag}; extra files preserved in {}",
                backup.display()
            )),
            Err(error) => Ok(format!(
                "Updated to {expected_tag}; cleanup failed: {error}. Backup: {}",
                backup.display()
            )),
        }
    })
}
