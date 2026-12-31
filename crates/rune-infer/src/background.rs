//! Pausing the desktop app's worker, and taking over from a command-line worker of an earlier
//! release that starts at sign-in.

use crate::home::Workspace;
#[cfg(any(target_os = "linux", target_os = "macos"))]
use anyhow::Context;
use anyhow::Result;
#[cfg(windows)]
use anyhow::ensure;
#[cfg(any(target_os = "linux", target_os = "macos"))]
use std::path::PathBuf;
use std::{
    fs::{File, OpenOptions},
    path::Path,
    time::Duration,
};

const PAUSE_FILE: &str = "worker-paused";
/// How often an earlier worker running in the background looks for the pause.
const PAUSE_POLL: Duration = Duration::from_secs(3);

pub(crate) fn paused(root: &Path) -> Result<bool> {
    // The second name was written by releases that had the invitation pool.
    Ok(root.join(PAUSE_FILE).try_exists()? || root.join("pool-paused").try_exists()?)
}

pub(crate) fn pause(root: &Path) -> Result<()> {
    match secret_file(&root.join(PAUSE_FILE)) {
        Ok(_) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => Ok(()),
        Err(error) => Err(error.into()),
    }
}

pub(crate) fn clear_pause(root: &Path) -> Result<()> {
    for flag in [PAUSE_FILE, "pool-paused"] {
        match std::fs::remove_file(root.join(flag)) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
    }
    Ok(())
}

/// Takes over from a command-line worker that starts at sign-in with this same home folder, which
/// would otherwise hold the port. Returns whether there was one.
pub(crate) fn retire_sign_in(workspace: &Workspace) -> Result<bool> {
    if !unregister_platform(&workspace.server_path)? {
        return Ok(false);
    }
    let root = &workspace.root;
    if !paused(root)? {
        pause(root)?;
        std::thread::sleep(PAUSE_POLL + Duration::from_secs(2));
        clear_pause(root)?;
    }
    Ok(true)
}

#[cfg(windows)]
fn unregister_platform(config: &Path) -> Result<bool> {
    use windows_sys::Win32::{
        Foundation::{ERROR_FILE_NOT_FOUND, ERROR_SUCCESS},
        System::Registry::{HKEY_CURRENT_USER, RRF_RT_REG_SZ, RegDeleteKeyValueW, RegGetValueW},
    };

    let key: Vec<u16> = "Software\\Microsoft\\Windows\\CurrentVersion\\Run\0"
        .encode_utf16()
        .collect();
    let name: Vec<u16> = "RuneInferWorker\0".encode_utf16().collect();
    let mut current = [0_u16; 261];
    let mut bytes = std::mem::size_of_val(&current) as u32;
    // Both keys and buffers are NUL-terminated UTF-16 and live across the Win32 calls.
    let code = unsafe {
        RegGetValueW(
            HKEY_CURRENT_USER,
            key.as_ptr(),
            name.as_ptr(),
            RRF_RT_REG_SZ,
            std::ptr::null_mut(),
            current.as_mut_ptr().cast(),
            &mut bytes,
        )
    };
    if code == ERROR_FILE_NOT_FOUND {
        return Ok(false);
    }
    ensure!(
        code == ERROR_SUCCESS,
        "Could not inspect the old worker's sign-in entry (Windows error {code})"
    );
    let command = String::from_utf16_lossy(&current[..bytes as usize / 2]);
    if !starts_with_config(&command, config) {
        return Ok(false);
    }
    let code = unsafe { RegDeleteKeyValueW(HKEY_CURRENT_USER, key.as_ptr(), name.as_ptr()) };
    ensure!(
        code == ERROR_SUCCESS,
        "Could not remove the old worker's sign-in entry (Windows error {code})"
    );
    Ok(true)
}

#[cfg(target_os = "linux")]
fn unregister_platform(config: &Path) -> Result<bool> {
    remove_startup(&linux_startup_path()?, &config.to_string_lossy())
}

#[cfg(target_os = "macos")]
fn unregister_platform(config: &Path) -> Result<bool> {
    let path = unix_home()?.join("Library/LaunchAgents/dev.rune.infer.worker.plist");
    remove_startup(
        &path,
        &format!("<string>{}</string>", config.to_string_lossy()),
    )
}

#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
fn unregister_platform(_: &Path) -> Result<bool> {
    Ok(false)
}

#[cfg(any(windows, test))]
fn starts_with_config(command: &str, config: &Path) -> bool {
    command
        .trim_end_matches('\0')
        .to_lowercase()
        .contains(&format!("--config \"{}\"", config.to_string_lossy()).to_lowercase())
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn remove_startup(path: &Path, config: &str) -> Result<bool> {
    match std::fs::read_to_string(path) {
        Ok(content) if content.contains(config) => {
            std::fs::remove_file(path)?;
            Ok(true)
        }
        Ok(_) => Ok(false),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error.into()),
    }
}

fn secret_file(path: &Path) -> std::io::Result<File> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options.open(path)
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn unix_home() -> Result<PathBuf> {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .filter(|home| home.is_absolute())
        .context("Could not resolve the home directory for sign-in")
}

#[cfg(target_os = "linux")]
fn linux_startup_path() -> Result<PathBuf> {
    let directory = match std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
    {
        Some(directory) => directory,
        None => unix_home()?.join(".config"),
    };
    Ok(directory.join("autostart/rune-infer-worker.desktop"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_entry_for_the_same_settings_is_retired() {
        let config = Path::new(r"C:\Users\a b\.rune\infer\config\server.json");
        let entry = format!(
            "\"C:\\rune-infer-worker.exe\" worker-start --sign-in --config \"{}\"\0",
            config.display()
        );
        assert!(starts_with_config(&entry, config));
        assert!(!starts_with_config(
            &entry,
            Path::new(r"D:\other\server.json")
        ));
    }

    #[test]
    fn a_pause_is_remembered_until_cleared() {
        let root = std::env::temp_dir().join(crate::setup::generate_api_key());
        std::fs::create_dir_all(&root).unwrap();
        assert!(!paused(&root).unwrap());
        pause(&root).unwrap();
        pause(&root).unwrap();
        assert!(paused(&root).unwrap());
        clear_pause(&root).unwrap();
        assert!(!paused(&root).unwrap());
        std::fs::remove_dir_all(root).unwrap();
    }
}
