//! Running the worker without a terminal: connecting it to a master, starting it in the
//! background and at user sign-in, and pausing it.

use crate::home::Workspace;
use anyhow::{Context, Result, ensure};
#[cfg(any(target_os = "linux", target_os = "macos"))]
use std::path::PathBuf;
use std::{
    fs::{File, OpenOptions},
    path::Path,
    process::{Command, Stdio},
    time::Duration,
};

const PAUSE_FILE: &str = "worker-paused";
const LOG_FILE: &str = "worker.log";
const PAUSE_POLL: Duration = Duration::from_secs(3);

#[doc(hidden)]
pub fn paused(root: &Path) -> Result<bool> {
    // The second name was written by releases that had the invitation pool.
    Ok(root.join(PAUSE_FILE).try_exists()? || root.join("pool-paused").try_exists()?)
}

#[doc(hidden)]
pub async fn until_paused(root: &Path) {
    while !paused(root).unwrap_or(false) {
        tokio::time::sleep(PAUSE_POLL).await;
    }
}

/// Saves the master to connect to, and the key it takes workers with.
#[doc(hidden)]
pub fn setup_worker(workspace: &Workspace, master: Option<&str>, at_sign_in: bool) -> Result<()> {
    let set = |name: &str| std::env::var(name).ok().filter(|v| !v.trim().is_empty());
    let master = master
        .map(str::to_owned)
        .or_else(|| set("RUNE_MASTER_URL"))
        .context("Give the master's address with --master")?;
    let master = crate::routing::endpoint(&master)?;
    let key = set(crate::routing::REGISTRATION_KEY)
        .context("Set RUNE_REGISTRATION_KEY to the master's registration key")?;
    crate::setup::merge_env_file(
        &workspace.env_file(),
        &[
            ("RUNE_MASTER_URL".to_string(), master.to_string()),
            (crate::routing::REGISTRATION_KEY.to_string(), key),
        ],
    )?;
    println!("The worker will connect to {master}");
    if at_sign_in {
        register(workspace)?;
    }
    Ok(())
}

#[doc(hidden)]
pub fn stop_worker(root: &Path) -> Result<()> {
    match secret_file(&root.join(PAUSE_FILE)) {
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
        Err(error) => return Err(error.into()),
    }
    println!("Worker paused. It is stopping.");
    Ok(())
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

#[doc(hidden)]
pub fn start_worker(workspace: &Workspace, sign_in: bool) -> Result<()> {
    let root = &workspace.root;
    ensure!(
        workspace.config_exists(),
        "Run 'rune-infer-worker setup' first"
    );
    if paused(root)? {
        if sign_in {
            return Ok(());
        }
        clear_pause(root)?;
    }
    let log_path = root.join(LOG_FILE);
    let log = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)?;
    let mut command = Command::new(std::env::current_exe()?);
    command
        .arg("worker-run")
        .arg("--config")
        .arg(&workspace.server_path)
        .current_dir(root)
        .stdin(Stdio::null())
        .stdout(log.try_clone()?)
        .stderr(log)
        .env(
            crate::ENGINES_DIR_ENV,
            crate::engine_inventory::bin_dir(root),
        );
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        use windows_sys::Win32::System::Threading::CREATE_NO_WINDOW;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        // Detach from the caller's terminal and process group before exec.
        unsafe {
            command.pre_exec(|| {
                if libc::setsid() == -1 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
    }
    command.spawn().context("Could not start the worker")?;
    println!(
        "Started the worker in the background. Log: {}",
        log_path.display()
    );
    Ok(())
}

fn register(workspace: &Workspace) -> Result<()> {
    register_platform(
        &std::env::current_exe()?,
        &workspace.server_path,
        &workspace.root,
    )?;
    println!("The worker is enabled at user sign-in.");
    Ok(())
}

#[cfg(windows)]
fn register_platform(exe: &Path, config: &Path, _: &Path) -> Result<()> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::{
        Foundation::{ERROR_FILE_NOT_FOUND, ERROR_SUCCESS},
        System::Registry::{
            HKEY_CURRENT_USER, REG_SZ, RRF_RT_REG_SZ, RegGetValueW, RegSetKeyValueW,
        },
    };

    let key: Vec<u16> = "Software\\Microsoft\\Windows\\CurrentVersion\\Run\0"
        .encode_utf16()
        .collect();
    let name: Vec<u16> = "RuneInferWorker\0".encode_utf16().collect();
    let mut command = vec![b'"' as u16];
    command.extend(exe.as_os_str().encode_wide());
    command.extend("\" worker-start --sign-in --config \"".encode_utf16());
    command.extend(config.as_os_str().encode_wide());
    command.extend("\"\0".encode_utf16());
    // Windows limits Run commands to 260 characters.
    ensure!(
        command.len() <= 261,
        "The worker executable and config paths exceed the Windows Run command limit"
    );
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
    if code == ERROR_SUCCESS {
        ensure!(
            current.get(..bytes as usize / 2) == Some(command.as_slice()),
            "A different Rune Infer worker is already registered at sign-in"
        );
        return Ok(());
    }
    ensure!(
        code == ERROR_FILE_NOT_FOUND,
        "Could not inspect the current user's worker sign-in entry (Windows error {code})"
    );
    let code = unsafe {
        RegSetKeyValueW(
            HKEY_CURRENT_USER,
            key.as_ptr(),
            name.as_ptr(),
            REG_SZ,
            command.as_ptr().cast(),
            std::mem::size_of_val(command.as_slice()) as u32,
        )
    };
    ensure!(
        code == ERROR_SUCCESS,
        "Could not register the current user's worker sign-in entry (Windows error {code})"
    );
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
        stop_worker(root)?;
        // A worker already in the background looks for the pause this often.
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

#[cfg(any(target_os = "linux", target_os = "macos", test))]
fn write_startup(path: &Path, content: &str) -> Result<()> {
    use std::io::Write;
    std::fs::create_dir_all(path.parent().context("Startup entry needs a directory")?)?;
    match secret_file(path) {
        Ok(mut file) => {
            file.write_all(content.as_bytes())?;
            file.sync_all()?;
        }
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
            ensure!(
                std::fs::read(path)? == content.as_bytes(),
                "A different file already exists at {}",
                path.display()
            );
        }
        Err(error) => return Err(error.into()),
    }
    Ok(())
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

#[cfg(target_os = "linux")]
fn register_platform(exe: &Path, config: &Path, _: &Path) -> Result<()> {
    write_startup(&linux_startup_path()?, &desktop_entry(exe, config)?)
}

#[cfg(any(target_os = "linux", test))]
fn desktop_entry(exe: &Path, config: &Path) -> Result<String> {
    fn argument(path: &Path) -> Result<String> {
        let raw = path
            .to_str()
            .context("Desktop autostart paths must be valid UTF-8")?;
        let mut value = String::from("\"");
        for ch in raw.chars() {
            match ch {
                '\n' | '\r' => anyhow::bail!("Desktop autostart paths cannot contain line breaks"),
                '\\' => value.push_str("\\\\\\\\"),
                '"' | '$' | '\x60' => {
                    value.push_str("\\\\");
                    value.push(ch);
                }
                '%' => value.push_str("%%"),
                _ => value.push(ch),
            }
        }
        value.push('"');
        Ok(value)
    }
    Ok(format!(
        "[Desktop Entry]\nType=Application\nName=Rune Infer Worker\nTerminal=false\nExec={} worker-start --sign-in --config {}\n",
        argument(exe)?,
        argument(config)?
    ))
}

#[cfg(target_os = "macos")]
fn register_platform(exe: &Path, config: &Path, root: &Path) -> Result<()> {
    let path = unix_home()?.join("Library/LaunchAgents/dev.rune.infer.worker.plist");
    write_startup(&path, &launch_agent(exe, config, root)?)
}

#[cfg(any(target_os = "macos", test))]
fn launch_agent(exe: &Path, config: &Path, root: &Path) -> Result<String> {
    fn xml(path: &Path) -> Result<String> {
        let raw = path
            .to_str()
            .context("LaunchAgent paths must be valid UTF-8")?;
        let mut escaped = String::new();
        for ch in raw.chars() {
            match ch {
                '&' => escaped.push_str("&amp;"),
                '<' => escaped.push_str("&lt;"),
                '>' => escaped.push_str("&gt;"),
                '\r' => escaped.push_str("&#13;"),
                _ => escaped.push(ch),
            }
        }
        Ok(escaped)
    }
    let exe = xml(exe)?;
    let config = xml(config)?;
    let log = xml(&root.join(LOG_FILE))?;
    Ok(format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
         <!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n\
         <plist version=\"1.0\"><dict>\n\
         <key>Label</key><string>dev.rune.infer.worker</string>\n\
         <key>RunAtLoad</key><true/>\n\
         <key>ProgramArguments</key><array><string>{exe}</string><string>worker-run</string><string>--config</string><string>{config}</string></array>\n\
         <key>StandardOutPath</key><string>{log}</string>\n\
         <key>StandardErrorPath</key><string>{log}</string>\n\
         </dict></plist>\n"
    ))
}

#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
fn register_platform(_: &Path, _: &Path, _: &Path) -> Result<()> {
    anyhow::bail!("Automatic worker sign-in is unavailable on this platform")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn desktop_entries_handle_spaces_and_launch_agents_escape_xml() {
        let exe = Path::new("/home/a & b/.rune/rune-infer-worker");
        let cfg = Path::new("/home/a & b/.rune/infer/config/server.json");
        let entry = desktop_entry(exe, cfg).unwrap();
        assert!(entry.contains(&format!(
            "Exec=\"{}\" worker-start --sign-in --config \"{}\"",
            exe.display(),
            cfg.display()
        )));
        let agent = launch_agent(exe, cfg, Path::new("/home/a & b")).unwrap();
        assert!(agent.contains("<string>/home/a &amp; b/.rune/rune-infer-worker</string>"));
        let log = Path::new("/home/a & b").join(LOG_FILE);
        assert!(agent.contains(&format!(
            "<string>{}</string>",
            log.to_str().unwrap().replace('&', "&amp;")
        )));
    }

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
    fn registration_keeps_existing_entries_and_explicit_stop_survives() {
        let root = std::env::temp_dir().join(crate::setup::generate_api_key());
        let entry = root.join("rune-infer-worker.desktop");
        write_startup(&entry, "owned").unwrap();
        write_startup(&entry, "owned").unwrap();
        assert!(write_startup(&entry, "different").is_err());
        assert_eq!(std::fs::read_to_string(&entry).unwrap(), "owned");
        assert!(!paused(&root).unwrap());
        stop_worker(&root).unwrap();
        stop_worker(&root).unwrap();
        assert!(paused(&root).unwrap());
        std::fs::remove_dir_all(root).unwrap();
    }
}
