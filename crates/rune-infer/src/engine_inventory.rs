use crate::inference::engines::audio::unsloth as audio_unsloth;
use crate::inference::engines::llama_server::install::{
    UNSLOTH_DIRECTORY, UNSLOTH_NAME, UPSTREAM_DIRECTORY, is_legacy_unsloth, managed_binary,
    standard_directory,
};
use crate::inference::engines::sd_server::unsloth as sd_unsloth;
use crate::inference::engines::speech;
use crate::inference::engines::trellis;
use crate::inference::engines::whisper::unsloth as whisper_unsloth;
use crate::inference::engines::woof;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime};

const ENGINE_NAMES: [(&str, &str); 5] = [
    ("llama-server", "llama-cpp"),
    (UNSLOTH_NAME, "llama-cpp-unsloth"),
    ("llama-server-prism", "llama-cpp-prism"),
    ("sd-server", "sd-cpp"),
    (sd_unsloth::NAME, "sd-cpp-unsloth"),
];

pub(crate) fn display_name(id: &str) -> &str {
    ENGINE_NAMES
        .iter()
        .find_map(|&(legacy, name)| (legacy == id).then_some(name))
        .unwrap_or(id)
}

pub(crate) fn engine_id(name: &str) -> &str {
    ENGINE_NAMES
        .iter()
        .find_map(|&(legacy, display)| (display == name).then_some(legacy))
        .unwrap_or(name)
}

pub const ENGINES_DIR_ENV: &str = "RUNE_ENGINES_DIR";

static ENGINES_DIR: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();

pub fn set_engines_dir(path: &std::path::Path) -> std::io::Result<()> {
    let path = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    let _ = ENGINES_DIR.set(path);
    Ok(())
}

static DEFAULT_ENGINES_DIR: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();

pub fn set_default_engines_dir(workspace_root: &std::path::Path) {
    let _ = DEFAULT_ENGINES_DIR.set(workspace_root.join("bin"));
}

static SAVED_ENGINES_DIR: std::sync::RwLock<Option<PathBuf>> = std::sync::RwLock::new(None);

/// The folder `server.json` names. A relative one is ignored.
pub(crate) fn set_saved_engines_dir(path: Option<&std::path::Path>) {
    let mut saved = SAVED_ENGINES_DIR
        .write()
        .unwrap_or_else(|poison| poison.into_inner());
    *saved = path.filter(|path| path.is_absolute()).map(PathBuf::from);
}

fn started_engines_dir() -> Option<PathBuf> {
    ENGINES_DIR.get().cloned().or_else(|| {
        std::env::var_os(ENGINES_DIR_ENV)
            .filter(|value| !value.is_empty())
            .map(PathBuf::from)
            .filter(|path| path.is_absolute())
    })
}

pub(crate) fn engines_dir_fixed() -> bool {
    started_engines_dir().is_some()
}

pub(crate) fn bin_dir(root: &std::path::Path) -> PathBuf {
    started_engines_dir()
        .or_else(|| {
            SAVED_ENGINES_DIR
                .read()
                .unwrap_or_else(|poison| poison.into_inner())
                .clone()
        })
        .or_else(|| DEFAULT_ENGINES_DIR.get().cloned())
        .unwrap_or_else(|| root.join("bin"))
}

pub(crate) fn managed_root() -> Result<PathBuf, String> {
    if let Some(root) = crate::embedding::root() {
        return Ok(root.to_path_buf());
    }
    if std::env::var_os(crate::home::HOME_ENV)
        .filter(|value| !value.is_empty())
        .is_some_and(|value| !std::path::Path::new(&value).is_absolute())
    {
        return Err("RUNE_HOME must be an absolute path".into());
    }
    crate::home::rune_home().map_err(|_| "Cannot resolve Infer's managed home".into())
}

fn override_vars(name: &str) -> &'static [&'static str] {
    match name {
        "llama-server" => &["LLAMA_SERVER_PATH"],
        "llama-server-prism" => &["LLAMA_PRISM_PATH"],
        "audio-cpp" => &["AUDIOCPP_PATH", "AUDIO8_PATH"],
        "sd-server" => &["SD_SERVER_PATH"],
        "crispasr" => &["CRISPASR_PATH"],
        "nemo-speech" => &["NEMO_SPEECH_PATH"],
        "whisper-cpp" => &["WHISPER_CPP_PATH"],
        woof::NAME => &[woof::PATH_VAR],
        "litert" => &["LITERT_LIBRARY_PATH"],
        "onnx" => &["ONNX_RUNTIME_LIBRARY_PATH"],
        _ => &[],
    }
}

pub(crate) const WINDOWS_X64: bool = cfg!(all(windows, target_arch = "x86_64"));
/// Where a reviewed package can replace an installed engine.
const UPDATE_PLATFORM: bool = cfg!(all(
    any(windows, target_os = "linux"),
    target_arch = "x86_64"
));
pub(crate) const INSTALL_PLATFORM: bool = cfg!(any(
    windows,
    target_os = "linux",
    target_os = "android",
    target_os = "macos"
));

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum EngineAction {
    Install,
    Update,
    Unavailable(String),
}

/// The inventory and management endpoints must agree before starting a job.
/// Release identity and downgrade checks still run after fetching metadata.
pub(crate) fn available_action(row: &EngineRow) -> EngineAction {
    use crate::inference::engines::{basalt, linux_cpu, registry};
    use EngineAction::{Install, Unavailable, Update};
    if !INSTALL_PLATFORM || install_engine_kind(row.name).is_none() {
        return Unavailable("No managed installer on this platform".into());
    }
    if (row.installed && !row.managed)
        || override_vars(row.name)
            .iter()
            .any(|key| std::env::var_os(key).is_some())
    {
        let inside = row.name == "llama-server"
            && row.path.parent().is_some_and(|directory| {
                directory
                    .file_name()
                    .is_some_and(|name| name == UNSLOTH_DIRECTORY)
            });
        return Unavailable(
            if inside {
                "Uses the Unsloth build in this list; update that one"
            } else {
                "Set up outside Rune Infer"
            }
            .into(),
        );
    }
    if matches!(row.name, "litert" | "onnx") {
        if linux_cpu::SUPPORTED {
            if let Err(error) = linux_cpu::package(row.name) {
                return Unavailable(error);
            }
        }
        return runtime_action(row, WINDOWS_X64, linux_cpu::SUPPORTED);
    }
    if row.name == woof::NAME {
        return Unavailable(woof::MANUAL_SETUP.into());
    }
    if row.name == "keyhole" {
        let Some(pin) = registry::keyhole_package() else {
            return Unavailable("Keyhole requires Windows or Linux x64".into());
        };
        if row.installed && row.version == pin.version {
            return Unavailable("Already up to date; no download needed".into());
        }
        if row.installed {
            return Update;
        }
    }
    if row.name == basalt::NAME && !basalt::supported_host() {
        return Unavailable(
            "Basalt requires Windows or Linux x64, NVIDIA Blackwell and CUDA 13".into(),
        );
    }
    if row.installed {
        return if UPDATE_PLATFORM && supports_update(row.name) && update_package(row.name) {
            Update
        } else {
            Unavailable("Automatic update unavailable for this engine or platform".into())
        };
    }
    let supported = match row.name {
        UNSLOTH_NAME => UPDATE_PLATFORM,
        speech::NAME => registry::speech_package().is_some(),
        trellis::NAME => registry::trellis_windows().is_some(),
        audio_unsloth::NAME => audio_unsloth::supported_host(),
        sd_unsloth::NAME => sd_unsloth::supported_host(),
        whisper_unsloth::NAME => registry::preferred_whisper().is_some(),
        _ => true,
    };
    if supported {
        Install
    } else {
        Unavailable(
            match row.name {
                speech::NAME => "Only for Windows and Linux on x64",
                audio_unsloth::NAME | sd_unsloth::NAME => {
                    "Needs Windows x64 with a recent NVIDIA GPU and driver"
                }
                _ => "Only for Windows on x64",
            }
            .into(),
        )
    }
}

fn runtime_action(row: &EngineRow, windows_x64: bool, linux_cpu: bool) -> EngineAction {
    use crate::inference::engines::{litert, onnx};
    use EngineAction::{Install, Unavailable};
    if !row.managed || !(windows_x64 || linux_cpu) {
        return Unavailable("Requires a managed Windows x64 or GNU Linux x64/ARM64 runtime".into());
    }
    if !row.installed {
        return Install;
    }
    // Only verified Windows CPU bundles can add GPU sidecars in place.
    if windows_x64
        && row.version
            == match row.name {
                "onnx" => onnx::runtime::version_label(false),
                "litert" => litert::version_label(false),
                _ => return Unavailable("Unknown runtime".into()),
            }
    {
        return Install;
    }
    Unavailable("Existing pinned runtime is preserved".into())
}

/// Whether the engine's package for this platform is in the registry.
fn update_package(name: &str) -> bool {
    use crate::inference::engines::registry;
    match name {
        "whisper-cpp" => WINDOWS_X64,
        speech::NAME => registry::speech_package().is_some(),
        trellis::NAME => registry::trellis_windows().is_some(),
        _ => true,
    }
}

pub(crate) fn supports_update(name: &str) -> bool {
    matches!(
        name,
        "llama-server"
            | UNSLOTH_NAME
            | "llama-server-prism"
            | "nemo-speech"
            | "audio-cpp"
            | "crispasr"
            | "sd-server"
            | "needle"
            | "whisper-cpp"
            | "keyhole"
            | "basalt"
            | speech::NAME
            | trellis::NAME
    )
}

#[derive(Clone, Debug, Default)]
pub(crate) struct EngineRow {
    pub(crate) name: &'static str,
    pub(crate) path: PathBuf,
    pub(crate) managed: bool,
    pub(crate) installed: bool,
    pub(crate) version: String,
    pub(crate) latest: String,
    pub(crate) build_tag: Option<String>,
    pub(crate) registry_versions: Option<std::collections::BTreeMap<u64, u64>>,
    pub(crate) registry_revisions: Option<std::collections::BTreeMap<String, u64>>,
    pub(crate) published_at: Option<String>,
    pub(crate) gpu_upgrade: bool,
    pub(crate) check_detail: Option<String>,
}

pub(crate) fn discover_engines(root: &std::path::Path) -> Vec<EngineRow> {
    discover(root, true)
}

/// Engine kinds present on disk. It starts no engine, so it is quick enough for every page load.
pub(crate) fn installed_engine_kinds(root: &std::path::Path) -> Vec<crate::config::EngineKind> {
    discover(root, false)
        .into_iter()
        .filter(|row| row.installed)
        .filter_map(|row| install_engine_kind(row.name))
        .collect()
}

fn discover(root: &std::path::Path, probe_versions: bool) -> Vec<EngineRow> {
    let suffix = if cfg!(windows) { ".exe" } else { "" };
    let bin = bin_dir(root);
    let upstream = bin.join(UPSTREAM_DIRECTORY);
    let legacy_unsloth = is_legacy_unsloth(&upstream);
    let litert_directory = crate::inference::engines::litert::directory_name();
    let onnx_directory = crate::inference::engines::onnx::runtime::directory_name();
    let available = crate::inference::engines::registry::inventory_versions();
    let definitions = [
        (
            "llama-server",
            standard_directory(&bin),
            "llama-server",
            true,
        ),
        (UNSLOTH_NAME, UNSLOTH_DIRECTORY, "llama-server", true),
        ("llama-server-prism", "llama-prism", "llama-server", true),
        ("audio-cpp", "audiocpp", "audiocpp_cli", true),
        (
            audio_unsloth::NAME,
            audio_unsloth::NAME,
            audio_unsloth::EXECUTABLE,
            false,
        ),
        ("sd-server", "sd-server", "sd-server", true),
        (sd_unsloth::NAME, sd_unsloth::NAME, "sd-server", false),
        ("crispasr", "crispasr", "crispasr", true),
        ("nemo-speech", "nemo-speech", "nemo-speech", true),
        ("keyhole", "keyhole", "keyhole-engine", false),
        ("needle", "needle", "needle", false),
        ("basalt", "basalt", "basalt", true),
        (woof::NAME, woof::NAME, woof::EXECUTABLE, true),
        (speech::NAME, speech::NAME, speech::EXECUTABLE, true),
        (trellis::NAME, trellis::NAME, trellis::EXECUTABLE, false),
        ("whisper-cpp", "whisper-cpp", "whisper-cli", true),
        (
            whisper_unsloth::NAME,
            whisper_unsloth::DIRECTORY,
            "whisper-server",
            false,
        ),
        ("litert", litert_directory.as_str(), "libLiteRt", false),
        ("onnx", onnx_directory.as_str(), "onnxruntime", false),
    ];
    definitions
        .into_iter()
        .map(|(name, directory, executable, version_supported)| {
            let library = match name {
                "onnx" => crate::inference::engines::onnx::runtime::library_name(),
                "litert" => crate::inference::engines::litert::library_name(),
                _ => Ok(executable),
            };
            let filename = match library {
                Err(error) => return EngineRow {
                    name, version: "Unavailable".into(), latest: "Invalid registry".into(),
                    check_detail: Some(error), ..Default::default()
                },
                Ok(file) if matches!(name, "onnx" | "litert") => file.to_owned(),
                Ok(file) => format!("{file}{suffix}"),
            };
            let custom = override_vars(name)
                .iter()
                .find_map(std::env::var_os)
                .map(PathBuf::from);
            let base = bin.join(directory);
            let managed = managed_binary(&base, &filename);
            let root_binary = bin.join(&filename);
            let root_binary = root_binary.is_file().then_some(root_binary);
            let candidate = if let Some(path) = custom {
                path.is_absolute().then_some((path, false))
            } else if name == UNSLOTH_NAME {
                managed.map(|path| (path, true)).or_else(|| {
                    if legacy_unsloth {
                        managed_binary(&upstream, &filename).map(|path| (path, false))
                    } else {
                        None
                    }
                })
            } else if name == "llama-server" {
                root_binary.map(|p| (p, false))
                    .or_else(|| managed.map(|p| (p, true)))
            } else if matches!(name, "llama-server-prism" | whisper_unsloth::NAME | sd_unsloth::NAME | audio_unsloth::NAME) {
                managed.map(|p| (p, true))
            } else {
                managed.map(|p| (p, true)).or_else(|| {
                    if matches!(name, "needle" | "litert" | "onnx") {
                        None
                    } else {
                        root_binary.map(|p| (p, false))
                    }
                })
            };
            let (path, managed, installed) = match candidate {
                Some((path, managed)) => {
                    let installed = path.is_file();
                    (path, managed, installed)
                }
                None => (base.join(&filename), matches!(name, "litert" | "onnx"), false),
            };
            let version = (probe_versions && installed && (version_supported || managed || matches!(name, "keyhole" | "onnx" | "litert" | audio_unsloth::NAME | sd_unsloth::NAME | whisper_unsloth::NAME)))
                .then(|| installed_version(name, &path, managed))
                .flatten()
            .unwrap_or_else(|| {
                if installed {
                    "Unknown".into()
                } else {
                    "Not installed".into()
                }
            });
            let (latest, published_at) = if name == "onnx" {
                (format!("{} · pinned", crate::inference::engines::onnx::runtime::version()), None)
            } else if name == "litert" {
                (format!("{} · pinned", crate::inference::engines::litert::version()), None)
            } else if installed && !managed {
                ("External".into(), None)
            } else {
                available.get(name).cloned().unwrap_or_else(|| ("Not checked".into(), None))
            };
            EngineRow {
                name,
                path,
                managed,
                installed,
                version,
                latest,
                build_tag: None,
                registry_versions: None,
registry_revisions: None,
                published_at,
                gpu_upgrade: false,
                check_detail: match name {
                    "litert" | "onnx" if crate::inference::engines::linux_cpu::SUPPORTED => Some("Pinned Linux CPU runtime".into()),
                    "litert" => Some("Pinned Windows x64 CPU + WebGPU/DXC runtime · GPU requires a parity-verified model export".into()),
                    "onnx" => Some("Pinned Windows x64 ONNX Runtime + CUDA 12/cuDNN · approximately 1.7 GB download".into()),
                    _ => None,
                },
            }
        })
        .collect()
}

/// The release an installed engine says it is.
pub(crate) fn installed_version(name: &str, path: &Path, managed: bool) -> Option<String> {
    use crate::inference::engines::{litert, llama_server, needle, onnx, registry, sd_server};
    match name {
        "keyhole" => llama_server::keyhole::installed_version(path),
        "onnx" => onnx::runtime::runtime_version(path),
        "litert" => litert::runtime_version(path),
        "needle" if managed => needle::installed_revision(path),
        trellis::NAME if managed => trellis::installed_version(path),
        "needle" | trellis::NAME => None,
        audio_unsloth::NAME => registry::preferred_audio()
            .filter(|_| audio_unsloth::verified_binary(path))
            .map(|pin| pin.version.clone()),
        sd_unsloth::NAME => inventory_version(path)
            .and_then(|version| sd_unsloth::reported_tag(&version).map(str::to_owned)),
        whisper_unsloth::NAME => whisper_unsloth::installed_version(path),
        "sd-server" => {
            inventory_version(path).and_then(|version| sd_server::reported_version(&version))
        }
        speech::NAME => inventory_version(path)
            .and_then(|version| speech::reported_version(&version).map(str::to_owned)),
        _ => inventory_version(path),
    }
}

pub(crate) fn probe_engine_version(path: &std::path::Path) -> Option<String> {
    let (stdout, stderr) = probe_engine_command(path, &["--version"])?;
    parse_engine_version(&stdout, &stderr)
}

struct EngineProbe<T> {
    modified: SystemTime,
    size: u64,
    checked: Instant,
    value: Option<T>,
}

// Discovery can reuse a recent observation. Installation and update still probe the binary directly.
fn inventory_version(path: &Path) -> Option<String> {
    static CACHE: ProbeCache<String> = OnceLock::new();
    cached_probe(&CACHE, path, probe_engine_version)
}

type ProbeCache<T> = OnceLock<Mutex<HashMap<PathBuf, EngineProbe<T>>>>;

pub(crate) fn supports_dgl(path: &Path) -> bool {
    static CACHE: ProbeCache<()> = OnceLock::new();
    // Parse the mode without loading weights or printing the full help into a pipe.
    cached_probe(&CACHE, path, |cli| {
        probe_engine_command(cli, &["-M", "dgl", "--list-devices"]).map(|_| ())
    })
    .is_some()
}

fn cached_probe<T: Clone>(
    cache: &ProbeCache<T>,
    path: &Path,
    probe: impl FnOnce(&Path) -> Option<T>,
) -> Option<T> {
    let cache = cache.get_or_init(|| Mutex::new(HashMap::new()));
    let file = std::fs::metadata(path).ok()?;
    let modified = file.modified().ok()?;
    let size = file.len();
    if let Ok(entries) = cache.lock()
        && let Some(probe) = entries.get(path)
        && probe.modified == modified
        && probe.size == size
        && probe.checked.elapsed() < Duration::from_secs(120)
    {
        return probe.value.clone();
    }
    let value = probe(path);
    if let Ok(mut entries) = cache.lock() {
        entries.retain(|_, probe| probe.checked.elapsed() < Duration::from_secs(120));
        entries.insert(
            path.to_owned(),
            EngineProbe {
                modified,
                size,
                checked: Instant::now(),
                value: value.clone(),
            },
        );
    }
    value
}

pub(crate) fn probe_engine_command(
    path: &std::path::Path,
    arguments: &[&str],
) -> Option<(String, String)> {
    use std::process::{Command, Stdio};
    let mut command = Command::new(path);
    command
        .args(arguments)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000);
    }
    let mut child = command.spawn().ok()?;
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) if status.success() => {
                use std::io::Read;
                let mut stdout = String::new();
                let mut stderr = String::new();
                child
                    .stdout
                    .take()?
                    .take(4096)
                    .read_to_string(&mut stdout)
                    .ok()?;
                child
                    .stderr
                    .take()?
                    .take(4096)
                    .read_to_string(&mut stderr)
                    .ok()?;
                return Some((stdout, stderr));
            }
            Ok(Some(_)) | Err(_) => return None,
            Ok(None) if start.elapsed() >= Duration::from_secs(3) => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(40)),
        }
    }
}

pub(crate) fn parse_engine_version(stdout: &str, stderr: &str) -> Option<String> {
    let lines: Vec<_> = stdout
        .lines()
        .chain(stderr.lines())
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();
    lines
        .iter()
        .find_map(|line| {
            let (key, value) = line.split_once(':')?;
            if key.trim().eq_ignore_ascii_case("version") && !value.trim().is_empty() {
                Some(value.trim().to_owned())
            } else {
                None
            }
        })
        .or_else(|| lines.first().map(|line| (*line).to_owned()))
}

pub(crate) fn install_engine_kind(name: &str) -> Option<crate::config::EngineKind> {
    use crate::config::EngineKind;
    model_engine_kind(name).filter(|kind| !matches!(kind, EngineKind::Encoder | EngineKind::Gnm))
}

fn model_engine_kind(name: &str) -> Option<crate::config::EngineKind> {
    use crate::config::EngineKind;
    Some(match name {
        "encoder" => EngineKind::Encoder,
        "gnm" => EngineKind::Gnm,
        "llama-server" | UNSLOTH_NAME => EngineKind::LlamaServer,
        "llama-server-prism" => EngineKind::LlamaServerPrism,
        "audio-cpp" | audio_unsloth::NAME => EngineKind::AudioCpp,
        "sd-server" | sd_unsloth::NAME => EngineKind::SdServer,
        "crispasr" => EngineKind::Crispasr,
        "nemo-speech" => EngineKind::NemoSpeech,
        "sherpa-onnx" => EngineKind::SherpaOnnx,
        "keyhole" => EngineKind::Keyhole,
        "needle" => EngineKind::Needle,
        woof::NAME => EngineKind::Woof,
        "basalt" => EngineKind::Basalt,
        speech::NAME => EngineKind::SpeechCpp,
        trellis::NAME => EngineKind::TrellisCpp,
        "whisper-cpp" | whisper_unsloth::NAME => EngineKind::WhisperCpp,
        "litert" => EngineKind::Litert,
        "onnx" => EngineKind::Onnx,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capability_probe_rechecks_replaced_binary_and_caches_failures() {
        let cache = ProbeCache::new();
        let path = std::env::temp_dir().join(format!("rune-infer-probe-{}", std::process::id()));
        std::fs::write(&path, b"old").unwrap();
        assert_eq!(cached_probe(&cache, &path, |_| None), None);
        assert_eq!(cached_probe(&cache, &path, |_| panic!("cached")), None);
        std::fs::write(&path, b"updated").unwrap();
        assert_eq!(cached_probe(&cache, &path, |_| Some(())), Some(()));
        std::fs::remove_file(&path).unwrap();
        assert_eq!(cached_probe(&cache, &path, |_| panic!("missing")), None);
    }

    #[test]
    fn runtime_installation_distinguishes_missing_cpu_and_complete_bundles() {
        use crate::inference::engines::{litert, onnx};
        for (name, cpu, gpu) in [
            (
                "litert",
                litert::version_label(false),
                litert::version_label(true),
            ),
            (
                "onnx",
                onnx::runtime::version_label(false),
                onnx::runtime::version_label(true),
            ),
        ] {
            let mut row = EngineRow {
                name,
                managed: true,
                ..Default::default()
            };
            let install = |row: &EngineRow, win, linux| {
                runtime_action(row, win, linux) == EngineAction::Install
            };
            assert!(install(&row, true, false));
            assert!(install(&row, false, true));
            assert!(!install(&row, false, false));
            row.installed = true;
            row.version = cpu;
            assert!(install(&row, true, false));
            assert!(!install(&row, false, true));
            row.managed = false;
            assert!(!install(&row, true, false));
            row.managed = true;
            for version in [gpu, "Unknown".into()] {
                row.version = version;
                assert!(!install(&row, true, false));
                assert!(!install(&row, false, true));
            }
        }
    }

    #[test]
    fn managed_actions_protect_external_pinned_and_builtin_engines() {
        for name in ["encoder", "gnm", "unknown"] {
            assert!(matches!(
                available_action(&EngineRow {
                    name,
                    ..Default::default()
                }),
                EngineAction::Unavailable(_)
            ));
        }
        let mut row = EngineRow {
            name: UNSLOTH_NAME,
            installed: true,
            ..Default::default()
        };
        assert!(matches!(
            available_action(&row),
            EngineAction::Unavailable(_)
        ));
        row.managed = true;
        assert_eq!(
            available_action(&row) == EngineAction::Update,
            UPDATE_PLATFORM
        );
        row.name = speech::NAME;
        assert_eq!(
            available_action(&row) == EngineAction::Update,
            crate::inference::engines::registry::speech_package().is_some()
        );
        row.name = woof::NAME;
        assert!(matches!(
            available_action(&row),
            EngineAction::Unavailable(_)
        ));
    }

    #[test]
    fn detects_managed_engine_under_the_supplied_root() {
        let root = std::env::temp_dir().join(format!(
            "rune-infer-inventory-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let folder = root.join("bin").join("needle");
        std::fs::create_dir_all(&folder).unwrap();
        let file = folder.join(if cfg!(windows) {
            "needle.exe"
        } else {
            "needle"
        });
        std::fs::write(&file, b"fixture").unwrap();
        // The quick check must agree with the full inventory about what is installed.
        let mut quick = installed_engine_kinds(&root);
        let mut full: Vec<_> = discover_engines(&root)
            .into_iter()
            .filter(|row| row.installed)
            .filter_map(|row| install_engine_kind(row.name))
            .collect();
        quick.sort_by_key(ToString::to_string);
        full.sort_by_key(ToString::to_string);
        assert_eq!(quick, full);
        assert!(quick.contains(&crate::config::EngineKind::Needle));
        let engines = discover_engines(&root);
        let needle = engines
            .iter()
            .find(|engine| engine.name == "needle")
            .unwrap();
        assert!(needle.installed && needle.managed);
        assert_eq!(needle.path, file);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn llama_inventory_keeps_standard_unsloth_and_prism_separate() {
        let root =
            std::env::temp_dir().join(format!("rune-infer-llama-inventory-{}", std::process::id()));
        let bin = root.join("bin");
        let filename = if cfg!(windows) {
            "llama-server.exe"
        } else {
            "llama-server"
        };
        let standard = bin.join(filename);
        let unsloth = bin.join(UNSLOTH_DIRECTORY).join(filename);
        std::fs::create_dir_all(unsloth.parent().unwrap()).unwrap();
        for binary in [&standard, &unsloth] {
            std::fs::write(binary, b"fixture").unwrap();
        }

        let engines = discover_engines(&root);
        let row = |name| engines.iter().find(|engine| engine.name == name).unwrap();
        assert_eq!(row("llama-server").path, standard);
        assert_eq!(row(UNSLOTH_NAME).path, unsloth);
        assert!(!row("llama-server-prism").installed);
        assert_eq!(
            row("llama-server-prism").path,
            bin.join("llama-prism").join(filename)
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn diffusion_inventory_keeps_standard_and_unsloth_separate() {
        let root =
            std::env::temp_dir().join(format!("rune-infer-sd-inventory-{}", std::process::id()));
        let bin = root.join("bin");
        let filename = if cfg!(windows) {
            "sd-server.exe"
        } else {
            "sd-server"
        };
        std::fs::create_dir_all(&bin).unwrap();
        let standard = bin.join(filename);
        std::fs::write(&standard, b"fixture").unwrap();

        let engines = discover_engines(&root);
        let row = |name| engines.iter().find(|engine| engine.name == name).unwrap();
        assert!(row("sd-server").installed);
        assert_eq!(row("sd-server").path, standard);
        assert!(!row(sd_unsloth::NAME).installed);
        assert_eq!(
            row(sd_unsloth::NAME).path,
            bin.join(sd_unsloth::NAME).join(filename)
        );
        assert_eq!(
            install_engine_kind(sd_unsloth::NAME),
            install_engine_kind("sd-server")
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn every_engine_shows_a_real_version_on_every_platform() {
        let root = std::env::temp_dir().join(format!("rune-infer-versions-{}", std::process::id()));
        for mut row in discover_engines(&root) {
            for latest in [row.latest.clone(), "Not checked".into(), "External".into()] {
                row.latest = latest;
                let shown = row.displayed_available_version();
                assert!(
                    shown.starts_with(|c: char| c.is_ascii_digit()),
                    "{}: {shown}",
                    row.name
                );
            }
        }
        for (name, version, shown) in [
            (
                "llama-server",
                "1.1.1-dev (build 13171, commit 7e35f9827)",
                "26.12.19",
            ),
            (
                "llama-server",
                "1.1.1-dev (build 99999, commit 7e35f9827)",
                "b99999",
            ),
            (
                "audio-cpp",
                "audio.cpp 0.9.8-mr3-acemusic",
                "0.9.8-mr3-acemusic",
            ),
            (
                "sd-server",
                "commit 1cffa3d4afc28f901afb3abe102635da45ec7a6d",
                "1cffa3d",
            ),
        ] {
            let row = EngineRow {
                name,
                installed: true,
                version: version.into(),
                latest: "External".into(),
                ..Default::default()
            };
            assert_eq!(row.displayed_installed_version(), shown, "{name}");
        }
    }
}
