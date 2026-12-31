use serde::Deserialize;
use std::{collections::BTreeMap, error::Error, io::Read};

pub const ENGINE_REGISTRY_ENV: &str = "RUNE_ENGINE_REGISTRY";

static LOCAL_REGISTRY: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();

pub fn set_engine_registry(path: &std::path::Path) -> std::io::Result<()> {
    let path = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    let _ = LOCAL_REGISTRY.set(path);
    Ok(())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Registry {
    schema_version: u32,
    engines: Vec<Engine>,
    #[serde(default)]
    extensions: EngineExtensions,
}
#[derive(Default, Deserialize)]
struct EngineExtensions {
    keyhole_linux_x64: Option<KeyholePackage>,
    keyhole_windows_x64: Option<KeyholePackage>,
    speech_linux_x64: Option<PinnedPackage>,
    speech_windows_x64: Option<PinnedPackage>,
    trellis_windows_x64: Option<PinnedPackage>,
    basalt_linux_x64: Option<BasaltPackage>,
    basalt_windows_x64: Option<BasaltPackage>,
    llama_linux_x64: Option<PreferredLlama>,
    llama_windows_x64: Option<PreferredLlama>,
    whisper_windows_x64: Option<PreferredWhisper>,
    sd_windows_x64: Option<PreferredSd>,
    audio_windows_x64: Option<PreferredAudio>,
    #[serde(default)]
    release_dates: ReleaseDates,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PinnedPackage {
    pub version: String,
    pub published_at: String,
    pub package: File,
}

pub(crate) fn speech_package() -> Option<&'static PinnedPackage> {
    static PIN: std::sync::LazyLock<Option<PinnedPackage>> = std::sync::LazyLock::new(|| {
        let extensions = serde_json::from_str::<Registry>(crate::registry_document::ENGINES)
            .expect("invalid bundled engine registry")
            .extensions;
        match (std::env::consts::OS, std::env::consts::ARCH) {
            ("linux", "x86_64") => extensions.speech_linux_x64,
            ("windows", "x86_64") => extensions.speech_windows_x64,
            _ => None,
        }
    });
    PIN.as_ref()
}

pub(crate) fn trellis_windows() -> Option<&'static PinnedPackage> {
    static PIN: std::sync::LazyLock<Option<PinnedPackage>> = std::sync::LazyLock::new(|| {
        serde_json::from_str::<Registry>(crate::registry_document::ENGINES)
            .expect("invalid bundled engine registry")
            .extensions
            .trellis_windows_x64
    });
    if cfg!(all(windows, target_arch = "x86_64")) {
        PIN.as_ref()
    } else {
        None
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct BasaltPackage {
    pub tag: String,
    pub published_at: String,
    pub cuda_toolkit: (u32, u32),
    pub compute_capability: String,
    pub initial_context_length: u32,
    pub package: File,
}

#[derive(Deserialize)]
pub(crate) struct KeyholePackage {
    pub version: String,
    pub published_at: String,
    pub binary_sha256: String,
    pub warm_sha256: String,
    pub package: File,
}
pub(crate) fn keyhole_package() -> Option<&'static KeyholePackage> {
    static PIN: std::sync::LazyLock<Option<KeyholePackage>> = std::sync::LazyLock::new(|| {
        let extensions = serde_json::from_str::<Registry>(crate::registry_document::ENGINES)
            .expect("invalid bundled engine registry")
            .extensions;
        match (std::env::consts::OS, std::env::consts::ARCH) {
            ("linux", "x86_64") => extensions.keyhole_linux_x64,
            ("windows", "x86_64") => extensions.keyhole_windows_x64,
            _ => None,
        }
    });
    PIN.as_ref()
}
pub(crate) fn basalt_package() -> Option<&'static BasaltPackage> {
    static PIN: std::sync::LazyLock<Option<BasaltPackage>> = std::sync::LazyLock::new(|| {
        let extensions = serde_json::from_str::<Registry>(crate::registry_document::ENGINES)
            .expect("invalid bundled engine registry")
            .extensions;
        match (std::env::consts::OS, std::env::consts::ARCH) {
            ("linux", "x86_64") => extensions.basalt_linux_x64,
            ("windows", "x86_64") => extensions.basalt_windows_x64,
            _ => None,
        }
    });
    PIN.as_ref()
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PreferredWhisper {
    pub(crate) tag: String,
    pub(crate) version: String,
    pub(crate) llama_tag: String,
    runtime: Option<PreferredLlama>,
    pub(crate) package: File,
}

impl PreferredWhisper {
    pub(crate) fn runtime_release(&self) -> Result<Option<serde_json::Value>, Box<dyn Error>> {
        let Some(runtime) = &self.runtime else {
            return Ok(None);
        };
        if runtime.tag != self.llama_tag {
            return Err("Whisper requires a matching GGML runtime".into());
        }
        let driver = super::download::detect_host_cuda_version();
        let caps = if driver.is_some() {
            cuda_compute_capabilities()
        } else {
            Vec::new()
        };
        let package = preferred_llama_package(runtime, driver, &caps).unwrap_or(&runtime.cpu);
        preferred_llama_release(runtime, package).map(Some)
    }
}

pub(crate) fn preferred_whisper() -> Option<&'static PreferredWhisper> {
    static PIN: std::sync::LazyLock<Option<PreferredWhisper>> = std::sync::LazyLock::new(|| {
        if !cfg!(all(windows, target_arch = "x86_64")) {
            return None;
        }
        serde_json::from_str::<Registry>(crate::registry_document::ENGINES)
            .expect("invalid bundled engine registry")
            .extensions
            .whisper_windows_x64
    });
    PIN.as_ref()
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PreferredSd {
    pub(crate) tag: String,
    pub(crate) commit: String,
    pub(crate) published_at: String,
    pub(crate) cuda_toolkit: (u32, u32),
    pub(crate) compute_capabilities: Vec<String>,
    #[serde(alias = "verified_models")]
    pub(crate) preferred_models: Vec<String>,
    pub(crate) package: File,
}

pub(crate) fn preferred_sd() -> Option<&'static PreferredSd> {
    static PIN: std::sync::LazyLock<Option<PreferredSd>> = std::sync::LazyLock::new(|| {
        if !cfg!(all(windows, target_arch = "x86_64")) {
            return None;
        }
        serde_json::from_str::<Registry>(crate::registry_document::ENGINES)
            .expect("invalid bundled engine registry")
            .extensions
            .sd_windows_x64
    });
    PIN.as_ref()
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PreferredAudio {
    pub(crate) tag: String,
    pub(crate) version: String,
    pub(crate) commit: String,
    pub(crate) published_at: String,
    pub(crate) cuda_toolkit: (u32, u32),
    pub(crate) compute_capabilities: Vec<String>,
    pub(crate) speech_models: BTreeMap<String, AudioSpeechProfile>,
    pub(crate) package: File,
    pub(crate) cuda_runtime: File,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct AudioSpeechProfile {
    pub(crate) family: String,
    #[serde(default)]
    pub(crate) verified_cpu: bool,
    pub(crate) cli_args: Vec<String>,
    pub(crate) server_options: serde_json::Map<String, serde_json::Value>,
}

pub(crate) fn preferred_audio() -> Option<&'static PreferredAudio> {
    static PIN: std::sync::LazyLock<Option<PreferredAudio>> = std::sync::LazyLock::new(|| {
        if !cfg!(all(windows, target_arch = "x86_64")) {
            return None;
        }
        serde_json::from_str::<Registry>(crate::registry_document::ENGINES)
            .expect("invalid bundled engine registry")
            .extensions
            .audio_windows_x64
    });
    PIN.as_ref()
}

type ReleaseDates = BTreeMap<String, BTreeMap<String, String>>;

pub(crate) fn bundled_release_dates(engine: &str) -> Option<&'static BTreeMap<String, String>> {
    static DATES: std::sync::OnceLock<ReleaseDates> = std::sync::OnceLock::new();
    DATES
        .get_or_init(|| {
            serde_json::from_str::<Registry>(crate::registry_document::ENGINES)
                .map(|registry| registry.extensions.release_dates)
                .unwrap_or_default()
        })
        .get(engine)
}

/// The newest reviewed release of an engine, also when this computer has no package for it.
pub(crate) fn known_release(name: &str) -> Option<&'static (String, Option<String>)> {
    static KNOWN: std::sync::OnceLock<BTreeMap<String, (String, Option<String>)>> =
        std::sync::OnceLock::new();
    KNOWN
        .get_or_init(|| {
            let read = || serde_json::from_str::<Registry>(crate::registry_document::ENGINES);
            let Ok(registry) = read() else {
                return BTreeMap::new();
            };
            let mut known: BTreeMap<_, _> = registry
                .extensions
                .release_dates
                .iter()
                .filter_map(|(id, tags)| {
                    let (tag, date) = tags.iter().max_by_key(|(_, date)| date.as_str())?;
                    Some((id.clone(), (tag.clone(), Some(date.clone()))))
                })
                .collect();
            known.extend(registry.engines.iter().map(|entry| {
                let date = registry.extensions.release_dates.get(&entry.id);
                let date = date.and_then(|tags| tags.get(&entry.latest)).cloned();
                (entry.id.clone(), (entry.latest.clone(), date))
            }));
            let pins = registry.extensions;
            let mut pin = |id: &str, tag: String, date: Option<String>| {
                known.insert(id.to_owned(), (tag, date));
            };
            if let Some(p) = pins.keyhole_linux_x64.or(pins.keyhole_windows_x64) {
                pin("keyhole", p.version, Some(p.published_at));
            }
            if let Some(p) = pins.speech_linux_x64.or(pins.speech_windows_x64) {
                pin(super::speech::NAME, p.version, Some(p.published_at));
            }
            if let Some(p) = pins.trellis_windows_x64 {
                pin(super::trellis::NAME, p.version, Some(p.published_at));
            }
            if let Some(p) = pins.basalt_linux_x64.or(pins.basalt_windows_x64) {
                pin("basalt", p.tag, Some(p.published_at));
            }
            if let Some(p) = pins.audio_windows_x64 {
                pin(super::audio::unsloth::NAME, p.version, Some(p.published_at));
            }
            if let Some(p) = pins.sd_windows_x64 {
                pin(super::sd_server::unsloth::NAME, p.tag, Some(p.published_at));
            }
            if let Some(p) = pins.whisper_windows_x64 {
                pin(super::whisper::unsloth::NAME, p.version, None);
            }
            known
        })
        .get(name)
}

pub(crate) fn inventory_versions() -> BTreeMap<String, (String, Option<String>)> {
    let read = |body: &[u8]| {
        serde_json::from_slice::<Registry>(body)
            .ok()
            .filter(|registry| crate::registry_document::supports_version(registry.schema_version))
    };
    let mut versions = read(crate::registry_document::ENGINES.as_bytes())
        .map(inventory_versions_from)
        .unwrap_or_default();
    if crate::embedding::root().is_none()
        && let Some(path) = local_registry_path()
        && let Ok(body) = read_local_document(&path)
        && let Some(registry) = read(&body)
    {
        versions.extend(
            inventory_versions_from(registry)
                .into_iter()
                .filter(|(name, _)| {
                    matches!(
                        name.as_str(),
                        "llama-server"
                            | super::llama_server::install::UNSLOTH_NAME
                            | "llama-server-prism"
                            | "nemo-speech"
                            | "audio-cpp"
                            | "crispasr"
                            | "sd-server"
                    )
                }),
        );
    }
    versions
}

fn inventory_versions_from(registry: Registry) -> BTreeMap<String, (String, Option<String>)> {
    let dates = &registry.extensions.release_dates;
    let mut versions = BTreeMap::new();
    let mut insert = |id: &str, tag: &str, date: Option<&str>| {
        versions.insert(
            id.to_owned(),
            (
                tag.to_owned(),
                dates
                    .get(id)
                    .and_then(|tags| tags.get(tag))
                    .cloned()
                    .or_else(|| date.map(str::to_owned)),
            ),
        );
    };
    for entry in &registry.engines {
        if entry.kind == "managed"
            && entry.versions.get(&entry.latest).is_some_and(|release| {
                release.artifacts.iter().any(|artifact| {
                    artifact.platform.os == std::env::consts::OS
                        && artifact.platform.arch == std::env::consts::ARCH
                })
            })
        {
            insert(&entry.id, &entry.latest, None);
        }
    }
    if cfg!(all(windows, target_arch = "x86_64")) {
        use super::{
            audio, llama_server::install::UNSLOTH_NAME, sd_server, speech, trellis, whisper,
        };
        let extensions = &registry.extensions;
        if let Some(pin) = &extensions.llama_windows_x64 {
            insert(UNSLOTH_NAME, &pin.tag, None);
        }
        for (name, pin) in [
            (speech::NAME, &extensions.speech_windows_x64),
            (trellis::NAME, &extensions.trellis_windows_x64),
        ] {
            if let Some(pin) = pin {
                insert(name, &pin.version, Some(&pin.published_at));
            }
        }
        if let Some(pin) = &extensions.basalt_windows_x64 {
            insert("basalt", &pin.tag, Some(&pin.published_at));
        }
        if let Some(pin) = &extensions.audio_windows_x64 {
            insert(audio::unsloth::NAME, &pin.version, Some(&pin.published_at));
        }
        if let Some(pin) = &extensions.sd_windows_x64 {
            insert(sd_server::unsloth::NAME, &pin.tag, Some(&pin.published_at));
        }
        if let Some(pin) = &extensions.whisper_windows_x64 {
            insert(whisper::unsloth::NAME, &pin.version, None);
        }
    }
    if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        if let Some(pin) = &registry.extensions.llama_linux_x64 {
            insert(super::llama_server::install::UNSLOTH_NAME, &pin.tag, None);
        }
        if let Some(pin) = &registry.extensions.speech_linux_x64 {
            insert(super::speech::NAME, &pin.version, Some(&pin.published_at));
        }
        if let Some(pin) = &registry.extensions.basalt_linux_x64 {
            insert("basalt", &pin.tag, Some(&pin.published_at));
        }
    }
    versions
}

impl EngineExtensions {
    fn add_publication_date(&self, engine: &str, release: &mut serde_json::Value) {
        if let Some(date) = release["tag_name"]
            .as_str()
            .and_then(|tag| self.release_dates.get(engine)?.get(tag))
        {
            release["published_at"] = date.as_str().into();
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PreferredLlama {
    tag: String,
    build: u64,
    commit: String,
    release_number: u64,
    #[serde(default)]
    previous_builds: BTreeMap<u64, u64>,
    cpu: File,
    cuda: Option<PreferredLlamaCuda>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PreferredLlamaCuda {
    toolkit: (u32, u32),
    compute_capabilities: Vec<String>,
    package: File,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Engine {
    id: String,
    name: String,
    kind: String,
    latest: String,
    versions: BTreeMap<String, Version>,
    #[serde(default)]
    comparison_url: Option<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Version {
    release_number: u64,
    artifacts: Vec<Artifact>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Artifact {
    platform: Platform,
    files: Vec<File>,
    executable: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Platform {
    os: String,
    arch: String,
    accelerator: String,
    #[serde(default)]
    cuda_version: Option<String>,
}
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct File {
    pub(crate) id: String,
    pub(crate) url: String,
    pub(crate) sha256: String,
    pub(crate) size_bytes: u64,
    pub(crate) format: String,
}

pub(crate) struct NeedleRuntime {
    pub(crate) version: String,
    pub(crate) revision: String,
    pub(crate) file: File,
}

pub(crate) fn needle_runtime() -> Result<NeedleRuntime, Box<dyn Error>> {
    parse_needle(
        crate::registry_document::ENGINES.as_bytes(),
        std::env::consts::OS,
        std::env::consts::ARCH,
    )
}

fn parse_needle(body: &[u8], os: &str, arch: &str) -> Result<NeedleRuntime, Box<dyn Error>> {
    let registry: Registry = serde_json::from_slice(body)?;
    if !crate::registry_document::supports_version(registry.schema_version) {
        return Err("Unsupported engine registry schema".into());
    }
    let mut entries = registry
        .engines
        .iter()
        .filter(|engine| engine.id == "needle");
    let engine = entries
        .next()
        .ok_or("Needle runtime missing from engine registry")?;
    if entries.next().is_some() || engine.kind != "managed" || engine.name.trim().is_empty() {
        return Err("Invalid Needle runtime registry entry".into());
    }
    let version = &engine.latest;
    if version.is_empty() || !version.bytes().all(|b| b.is_ascii_digit() || b == b'.') {
        return Err("Invalid Needle runtime version".into());
    }
    let selected = engine
        .versions
        .get(version)
        .ok_or("Needle runtime version missing")?;
    let mut numbers = std::collections::HashSet::new();
    if engine.versions.values().any(|item| {
        item.release_number == 0
            || !numbers.insert(item.release_number)
            || item.release_number > selected.release_number
    }) {
        return Err("Invalid Needle runtime release order".into());
    }
    let platform = crate::inference::engines::needle::platform_directory(os, arch)?;
    let mut candidates = selected.artifacts.iter().filter(|item| {
        item.platform.os == os
            && item.platform.arch == arch
            && item.platform.accelerator == "cpu"
            && item.platform.cuda_version.is_none()
    });
    let artifact = candidates
        .next()
        .ok_or("Needle runtime is unavailable for this platform")?;
    if candidates.next().is_some() || artifact.files.len() != 1 {
        return Err("Invalid Needle runtime platform bundle".into());
    }
    let expected_executable = if os == "windows" {
        "cactus.exe"
    } else {
        "cactus"
    };
    let file = &artifact.files[0];
    let url = reqwest::Url::parse(&file.url)?;
    let segments: Vec<_> = url
        .path_segments()
        .ok_or("Invalid Needle runtime URL")?
        .collect();
    if artifact.executable != expected_executable
        || file.id != "engine"
        || file.format != "binary"
        || file.size_bytes == 0
        || file.sha256.len() != 64
        || !file.sha256.bytes().all(|b| b.is_ascii_hexdigit())
        || url.scheme() != "https"
        || url.host_str() != Some("huggingface.co")
        || url.port().is_some()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
        || segments.len() != 8
        || segments[0..3] != ["Cactus-Compute", "cactus", "resolve"]
        || segments[3].len() != 40
        || !segments[3].bytes().all(|b| b.is_ascii_hexdigit())
        || segments[4] != "releases"
        || segments[5] != version
        || segments[6] != platform
        || segments[7] != expected_executable
    {
        return Err("Invalid Needle runtime artifact".into());
    }
    Ok(NeedleRuntime {
        version: version.clone(),
        revision: segments[3].into(),
        file: file.clone(),
    })
}

pub(crate) fn llama_distribution_release(
    client: &reqwest::blocking::Client,
    name: &str,
) -> Result<serde_json::Value, Box<dyn Error>> {
    match name {
        super::llama_server::install::UNSLOTH_NAME => unsloth_release(client)?
            .ok_or_else(|| "No compatible pinned llama-cpp-unsloth package is available".into()),
        "llama-server" => llama_release(client),
        "llama-server-prism" => prism_release(client),
        _ => Err("Unsupported llama.cpp distribution".into()),
    }
}

pub(crate) fn llama_release(
    client: &reqwest::blocking::Client,
) -> Result<serde_json::Value, Box<dyn Error>> {
    llama_release_for_host(client, crate::embedding::root().is_some())
}

fn llama_release_for_host(
    client: &reqwest::blocking::Client,
    embedded: bool,
) -> Result<serde_json::Value, Box<dyn Error>> {
    if embedded {
        return parse_llama(crate::registry_document::ENGINES.as_bytes());
    }
    parse_llama(&newest_document(client, "llama-server")?)
}

pub(crate) fn unsloth_release(
    client: &reqwest::blocking::Client,
) -> Result<Option<serde_json::Value>, Box<dyn Error>> {
    if !PREFERS_UNSLOTH_LLAMA {
        return Ok(None);
    }
    if crate::embedding::root().is_none()
        && (LOCAL_REGISTRY.get().is_some() || std::env::var_os(ENGINE_REGISTRY_ENV).is_some())
    {
        return prefer_local_llama(&fetch_document(client)?);
    }
    prefer_local_llama(crate::registry_document::ENGINES.as_bytes())
}

const PREFERS_UNSLOTH_LLAMA: bool = cfg!(all(
    any(windows, target_os = "linux"),
    target_arch = "x86_64"
));

/// Unsloth's Linux package expects the CUDA 13 libraries on the library path. Without them it
/// would start and quietly run on the CPU.
fn cuda_libraries_found() -> bool {
    if !cfg!(target_os = "linux") {
        return true;
    }
    let paths = std::env::var_os("LD_LIBRARY_PATH").unwrap_or_default();
    let mut folders: Vec<_> = std::env::split_paths(&paths).collect();
    folders.extend(
        [
            "/usr/lib/x86_64-linux-gnu",
            "/usr/lib64",
            "/usr/local/cuda/lib64",
        ]
        .map(Into::into),
    );
    ["libcudart.so.13", "libcublas.so.13", "libcublasLt.so.13"]
        .iter()
        .all(|library| folders.iter().any(|folder| folder.join(library).is_file()))
}

fn prefer_local_llama(body: &[u8]) -> Result<Option<serde_json::Value>, Box<dyn Error>> {
    if !PREFERS_UNSLOTH_LLAMA {
        return Ok(None);
    }
    let registry: Registry = serde_json::from_slice(body)?;
    let pin = if cfg!(windows) {
        &registry.extensions.llama_windows_x64
    } else {
        &registry.extensions.llama_linux_x64
    };
    let Some(preferred) = pin else {
        return Ok(None);
    };
    if registry.schema_version != 2 {
        return Err("Unsloth preference requires engine registry v2".into());
    }
    let cuda = super::download::detect_host_cuda_version();
    let capabilities = if cuda.is_some() && preferred.cuda.is_some() {
        cuda_compute_capabilities()
    } else {
        Vec::new()
    };
    let Some(package) = preferred_llama_package(preferred, cuda, &capabilities) else {
        return Ok(None);
    };
    if cuda.is_some() && !cuda_libraries_found() {
        tracing::warn!("The Unsloth GPU package needs the CUDA 13 libraries on LD_LIBRARY_PATH");
        return Ok(None);
    }
    let mut release = preferred_llama_release(preferred, package)?;
    registry
        .extensions
        .add_publication_date(super::llama_server::install::UNSLOTH_NAME, &mut release);
    Ok(Some(release))
}

pub(super) fn cuda_compute_capabilities() -> Vec<String> {
    crate::embedding::system_command("nvidia-smi")
        .ok()
        .and_then(|mut command| {
            crate::embedding::no_window(&mut command)
                .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
                .output()
                .ok()
        })
        .filter(|output| output.status.success())
        .map(|output| {
            String::from_utf8_lossy(&output.stdout)
                .lines()
                .map(|line| line.trim().to_owned())
                .collect()
        })
        .unwrap_or_default()
}

fn preferred_llama_package<'a>(
    preferred: &'a PreferredLlama,
    driver: Option<(u32, u32)>,
    capabilities: &[String],
) -> Option<&'a File> {
    match driver {
        None => Some(&preferred.cpu),
        Some(driver) => preferred
            .cuda
            .as_ref()
            .filter(|cuda| {
                driver.0 == cuda.toolkit.0
                    && driver >= cuda.toolkit
                    && !capabilities.is_empty()
                    && capabilities
                        .iter()
                        .all(|cap| cuda.compute_capabilities.contains(cap))
            })
            .map(|cuda| &cuda.package),
    }
}

fn preferred_llama_release(
    preferred: &PreferredLlama,
    package: &File,
) -> Result<serde_json::Value, Box<dyn Error>> {
    let build_tag = format!("b{}", preferred.build);
    let prefix = format!(
        "https://github.com/unslothai/llama.cpp/releases/download/{}/",
        preferred.tag
    );
    let url = reqwest::Url::parse(&package.url)?;
    let name = package
        .url
        .strip_prefix(&prefix)
        .ok_or("Unexpected Unsloth archive source")?;
    if !preferred.tag.starts_with(&format!("{build_tag}-mix-"))
        || preferred.commit.len() != 40
        || !preferred
            .commit
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit())
        || package.id != "engine"
        || package.size_bytes == 0
        || package.sha256.len() != 64
        || !package.sha256.bytes().all(|byte| byte.is_ascii_hexdigit())
        || ![("windows", "zip"), ("linux", "tar.gz")]
            .iter()
            .any(|(os, format)| {
                package.format == *format
                    && name.starts_with(&format!("app-{}-{os}-x64-", preferred.tag))
                    && name.ends_with(&format!(".{format}"))
            })
        || !name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b".-_".contains(&byte))
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err("Invalid pinned Unsloth engine package".into());
    }
    let mut versions = preferred.previous_builds.clone();
    let numbers: std::collections::BTreeSet<_> = versions.values().copied().collect();
    if preferred.release_number == 0
        || numbers.len() != versions.len()
        || numbers.contains(&0)
        || numbers
            .iter()
            .any(|number| *number >= preferred.release_number)
        || versions
            .insert(preferred.build, preferred.release_number)
            .is_some()
    {
        return Err("Invalid Unsloth engine release order".into());
    }
    let release = serde_json::json!({
        "tag_name": preferred.tag,
        "draft": false,
        "prerelease": true,
        "rune_build_tag": build_tag,
        "rune_commit": preferred.commit,
        "rune_registry": true,
        "rune_registry_release": preferred.release_number,
        "rune_registry_versions": versions,
        "rune_preselected_asset": name,
        "assets": [{
            "name": name, "browser_download_url": package.url, "size": package.size_bytes,
            "digest": format!("sha256:{}", package.sha256)
        }]
    });
    Ok(release)
}

pub(crate) fn prism_release(
    client: &reqwest::blocking::Client,
) -> Result<serde_json::Value, Box<dyn Error>> {
    parse_llama_engine(
        &newest_document(client, "llama-server-prism")?,
        "llama-server-prism",
    )
}

fn local_registry_path() -> Option<std::path::PathBuf> {
    LOCAL_REGISTRY
        .get()
        .cloned()
        .or_else(|| std::env::var_os(ENGINE_REGISTRY_ENV).map(std::path::PathBuf::from))
}

fn read_local_document(path: &std::path::Path) -> Result<Vec<u8>, Box<dyn Error>> {
    let max_bytes = crate::config::defaults().registry.max_bytes;
    let mut body = Vec::new();
    std::fs::File::open(path)
        .map_err(|e| format!("Cannot open engine registry {}: {e}", path.display()))?
        .take(max_bytes + 1)
        .read_to_end(&mut body)?;
    if body.len() as u64 > max_bytes {
        return Err("Engine registry exceeds size limit".into());
    }
    Ok(body)
}

fn fetch_document(client: &reqwest::blocking::Client) -> Result<Vec<u8>, Box<dyn Error>> {
    if let Some(path) = local_registry_path() {
        return read_local_document(&path);
    }
    let registry = &crate::config::defaults().registry;
    Ok(crate::registry_document::fetch(
        client,
        &registry.engines_url,
        registry.max_bytes,
    )?)
}

/// The published registry can lag behind the reviewed one built into this program, which the
/// engine list shows. Installing and updating use the newer of the two.
fn newest_document(
    client: &reqwest::blocking::Client,
    engine: &str,
) -> Result<Vec<u8>, Box<dyn Error>> {
    let body = fetch_document(client)?;
    if local_registry_path().is_some() {
        return Ok(body);
    }
    Ok(newer_document(
        body,
        crate::registry_document::ENGINES.as_bytes(),
        engine,
    ))
}

fn newer_document(published: Vec<u8>, bundled: &[u8], engine: &str) -> Vec<u8> {
    let latest = |body: &[u8]| {
        let document: serde_json::Value = serde_json::from_slice(body).ok()?;
        let entry = document["engines"]
            .as_array()?
            .iter()
            .find(|entry| entry["id"] == engine)?;
        entry["versions"][entry["latest"].as_str()?]["release_number"].as_u64()
    };
    match (latest(&published), latest(bundled)) {
        (Some(published_number), Some(number)) if number > published_number => bundled.to_vec(),
        // An invalid published document is still reported by whoever parses it.
        _ => published,
    }
}

pub(crate) fn litert_files(
    client: &reqwest::blocking::Client,
) -> Result<BTreeMap<String, File>, Box<dyn Error>> {
    if LOCAL_REGISTRY.get().is_some() || std::env::var_os(ENGINE_REGISTRY_ENV).is_some() {
        parse_litert(&fetch_document(client)?)
    } else {
        Ok(bundled_litert().files.clone())
    }
}

pub(crate) fn nemo_release(
    client: &reqwest::blocking::Client,
) -> Result<serde_json::Value, Box<dyn Error>> {
    parse_nemo(&newest_document(client, "nemo-speech")?)
}

pub(crate) fn audio_release(
    client: &reqwest::blocking::Client,
) -> Result<serde_json::Value, Box<dyn Error>> {
    parse_audio(&newest_document(client, "audio-cpp")?)
}

pub(crate) fn crispasr_release(
    client: &reqwest::blocking::Client,
) -> Result<serde_json::Value, Box<dyn Error>> {
    parse_crispasr(&newest_document(client, "crispasr")?)
}

pub(crate) fn sd_release(
    client: &reqwest::blocking::Client,
) -> Result<serde_json::Value, Box<dyn Error>> {
    parse_sd(&newest_document(client, "sd-server")?)
}

pub(crate) fn parse_sd(body: &[u8]) -> Result<serde_json::Value, Box<dyn Error>> {
    let registry: Registry = serde_json::from_slice(body)?;
    if !crate::registry_document::supports_version(registry.schema_version) {
        return Err("Unsupported engine registry schema".into());
    }
    let mut entries = registry
        .engines
        .iter()
        .filter(|entry| entry.id == "sd-server");
    let engine = entries
        .next()
        .ok_or("SD-server missing from engine registry")?;
    let comparison = engine
        .comparison_url
        .as_deref()
        .ok_or("SD-server comparison source missing")?;
    let comparison_url = reqwest::Url::parse(comparison)?;
    if comparison_url.scheme() != "https"
        || comparison_url.host_str() != Some("api.github.com")
        || !comparison_url.username().is_empty()
        || comparison_url.password().is_some()
        || comparison_url.query().is_some()
        || comparison_url.fragment().is_some()
        || !comparison_url.path().starts_with("/repos/")
        || !comparison_url.path().ends_with("/compare")
        || comparison_url.path().split('/').count() != 5
    {
        return Err("Invalid SD-server comparison source".into());
    }
    if entries.next().is_some() || engine.kind != "managed" || engine.name.trim().is_empty() {
        return Err("Invalid SD-server registry entry".into());
    }
    let selected = engine
        .versions
        .get(&engine.latest)
        .ok_or("Missing SD-server release")?;
    let mut versions = BTreeMap::new();
    let mut numbers = std::collections::HashSet::new();
    for (tag, version) in &engine.versions {
        let commit =
            super::sd_server::release_commit(tag).ok_or("Invalid SD-server release identity")?;
        if version.release_number == 0
            || version.release_number > selected.release_number
            || !numbers.insert(version.release_number)
            || versions
                .insert(commit.to_ascii_lowercase(), version.release_number)
                .is_some()
        {
            return Err("Invalid SD-server registry order".into());
        }
    }
    let mut assets = Vec::new();
    let mut platforms = std::collections::HashSet::new();
    let mut names = std::collections::HashSet::new();
    for artifact in &selected.artifacts {
        let p = &artifact.platform;
        if !matches!(p.os.as_str(), "windows" | "linux" | "macos")
            || !matches!(p.arch.as_str(), "x86_64" | "aarch64")
            || !matches!(p.accelerator.as_str(), "cpu" | "cuda" | "vulkan" | "metal")
            || (p.accelerator == "cuda") != p.cuda_version.is_some()
            || artifact.executable
                != if p.os == "windows" {
                    "sd-server.exe"
                } else {
                    "sd-server"
                }
            || artifact.files.len()
                != if p.os == "windows" && p.accelerator == "cuda" {
                    2
                } else {
                    1
                }
            || !platforms.insert((&p.os, &p.arch, &p.accelerator, &p.cuda_version))
        {
            return Err("Invalid SD-server platform".into());
        }
        let mut ids = std::collections::HashSet::new();
        for file in &artifact.files {
            let url = reqwest::Url::parse(&file.url)?;
            let name = url
                .path_segments()
                .and_then(|mut p| p.next_back())
                .filter(|s| !s.is_empty())
                .ok_or("Missing SD-server archive name")?;
            if !matches!(file.id.as_str(), "engine" | "runtime")
                || !ids.insert(&file.id)
                || file.format != "zip"
                || !name.ends_with(".zip")
                || name.contains('%')
                || file.sha256.len() != 64
                || !file.sha256.bytes().all(|b| b.is_ascii_hexdigit())
                || file.size_bytes == 0
                || url.scheme() != "https"
                || !url.username().is_empty()
                || url.password().is_some()
                || url.query().is_some()
                || url.fragment().is_some()
                || !names.insert(name.to_owned())
            {
                return Err("Invalid SD-server artifact".into());
            }
            assets.push(serde_json::json!({"name":name,"browser_download_url":file.url,"digest":format!("sha256:{}",file.sha256),"size":file.size_bytes}));
        }
        if !ids.contains(&"engine".to_string())
            || (artifact.files.len() == 2 && !ids.contains(&"runtime".to_string()))
        {
            return Err("Incomplete SD-server bundle".into());
        }
    }
    if assets.is_empty() {
        return Err("No SD-server artifacts listed".into());
    }
    let mut release = serde_json::json!({"tag_name":engine.latest,"draft":false,"prerelease":false,"assets":assets,"rune_registry":true,"rune_registry_release":selected.release_number,"rune_registry_revisions":versions,"rune_comparison_url":comparison});
    registry
        .extensions
        .add_publication_date(&engine.id, &mut release);
    Ok(release)
}

pub(crate) fn compare_sd_registry(
    versions: &BTreeMap<String, u64>,
    installed: &str,
    selected: &str,
) -> Option<std::cmp::Ordering> {
    let commit = installed.strip_prefix("commit ")?;
    if !(7..=40).contains(&commit.len()) || !commit.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let selected = super::sd_server::release_commit(selected)?;
    let mut matches = versions
        .iter()
        .filter(|(known, _)| known.starts_with(commit) || commit.starts_with(known.as_str()));
    let (_, installed_number) = matches.next()?;
    if matches.next().is_some() {
        return None;
    }
    Some(installed_number.cmp(versions.get(selected)?))
}

pub(crate) fn parse_crispasr(body: &[u8]) -> Result<serde_json::Value, Box<dyn Error>> {
    let registry: Registry = serde_json::from_slice(body)?;
    if !crate::registry_document::supports_version(registry.schema_version) {
        return Err("Unsupported engine registry schema".into());
    }
    let mut entries = registry.engines.iter().filter(|e| e.id == "crispasr");
    let engine = entries
        .next()
        .ok_or("CrispASR missing from engine registry")?;
    if entries.next().is_some() || engine.kind != "managed" || engine.name.trim().is_empty() {
        return Err("Invalid CrispASR registry entry".into());
    }
    let selected = engine
        .versions
        .get(&engine.latest)
        .ok_or("Missing CrispASR release")?;
    let mut numbers = std::collections::HashSet::new();
    let mut revisions = BTreeMap::new();
    for (tag, version) in &engine.versions {
        let identity = tag.strip_prefix('v').unwrap_or(tag);
        if identity.is_empty()
            || identity.chars().any(char::is_whitespace)
            || version.release_number == 0
            || version.release_number > selected.release_number
            || !numbers.insert(version.release_number)
            || revisions
                .insert(identity.to_owned(), version.release_number)
                .is_some()
        {
            return Err("Invalid CrispASR release order".into());
        }
    }
    let mut platforms = std::collections::HashSet::new();
    let mut names = std::collections::HashSet::new();
    let mut assets = Vec::new();
    for artifact in &selected.artifacts {
        let p = &artifact.platform;
        if !matches!(p.os.as_str(), "windows" | "linux" | "macos")
            || !matches!(p.arch.as_str(), "x86_64" | "aarch64")
            || !matches!(
                p.accelerator.as_str(),
                "cpu" | "cpu-legacy" | "cuda" | "metal" | "vulkan"
            )
            || (p.accelerator == "cuda") != p.cuda_version.is_some()
            || artifact.executable
                != if p.os == "windows" {
                    "crispasr.exe"
                } else {
                    "crispasr"
                }
            || artifact.files.len() != 1
            || !platforms.insert((&p.os, &p.arch, &p.accelerator, &p.cuda_version))
        {
            return Err("Invalid CrispASR platform".into());
        }
        let file = &artifact.files[0];
        let url = reqwest::Url::parse(&file.url)?;
        let name = url
            .path_segments()
            .and_then(|mut p| p.next_back())
            .filter(|s| !s.is_empty())
            .ok_or("Missing CrispASR archive name")?;
        if name.contains('%')
            || !name.ends_with(&format!(".{}", file.format))
            || file.id != "engine"
            || file.format != if p.os == "windows" { "zip" } else { "tar.gz" }
            || file.sha256.len() != 64
            || !file.sha256.bytes().all(|b| b.is_ascii_hexdigit())
            || file.size_bytes == 0
            || url.scheme() != "https"
            || !url.username().is_empty()
            || url.password().is_some()
            || url.query().is_some()
            || url.fragment().is_some()
            || !names.insert(name.to_string())
        {
            return Err("Invalid CrispASR artifact".into());
        }
        assets.push(serde_json::json!({"name":name,"browser_download_url":file.url,"digest":format!("sha256:{}",file.sha256),"size":file.size_bytes,"rune_platform": {"os":p.os,"arch":p.arch,"accelerator":p.accelerator,"cuda_version":p.cuda_version}}));
    }
    if assets.is_empty() {
        return Err("No CrispASR artifacts listed".into());
    }
    Ok(
        serde_json::json!({"tag_name":engine.latest,"draft":false,"prerelease":false,"assets":assets,"rune_registry":true,"rune_registry_release":selected.release_number,"rune_registry_revisions":revisions}),
    )
}

pub(crate) fn audio_identity(output: &str) -> Option<(&str, bool)> {
    let line = output.lines().next()?.trim().strip_prefix("audio.cpp ")?;
    let mut words = line.split_whitespace();
    let identity = words.next()?;
    let suffix = words.collect::<Vec<_>>().join(" ");
    match suffix.as_str() {
        "" => Some((identity, false)),
        "(rune-gguf1)" if identity == "0.9.3" => Some((identity, true)),
        _ => None,
    }
}

fn parse_audio(body: &[u8]) -> Result<serde_json::Value, Box<dyn Error>> {
    let registry: Registry = serde_json::from_slice(body)?;
    if !crate::registry_document::supports_version(registry.schema_version) {
        return Err("Unsupported engine registry schema".into());
    }
    let mut entries = registry
        .engines
        .iter()
        .filter(|entry| entry.id == "audio-cpp");
    let engine = entries
        .next()
        .ok_or("audio.cpp missing from engine registry")?;
    if entries.next().is_some() || engine.kind != "managed" || engine.name.trim().is_empty() {
        return Err("Invalid audio.cpp registry entry".into());
    }
    let selected = engine
        .versions
        .get(&engine.latest)
        .ok_or("Missing audio.cpp release")?;
    let mut numbers = std::collections::HashSet::new();
    let mut revisions = BTreeMap::new();
    for (tag, version) in &engine.versions {
        let identity = tag.strip_prefix('v').unwrap_or(tag);
        if identity.is_empty()
            || identity.chars().any(char::is_whitespace)
            || version.release_number == 0
            || version.release_number > selected.release_number
            || !numbers.insert(version.release_number)
            || revisions
                .insert(identity.to_owned(), version.release_number)
                .is_some()
        {
            return Err("Invalid audio.cpp release order".into());
        }
    }
    let mut assets = Vec::new();
    let mut platforms = std::collections::HashSet::new();
    let mut names = std::collections::HashSet::new();
    for artifact in &selected.artifacts {
        let p = &artifact.platform;
        if !matches!(p.os.as_str(), "windows" | "linux" | "macos")
            || !matches!(p.arch.as_str(), "x86_64" | "aarch64")
            || !matches!(p.accelerator.as_str(), "cpu" | "cuda" | "metal")
            || (p.accelerator == "cuda") != p.cuda_version.is_some()
            || artifact.executable
                != if p.os == "windows" {
                    "audiocpp_cli.exe"
                } else {
                    "audiocpp_cli"
                }
            || !platforms.insert((&p.os, &p.arch, &p.accelerator, &p.cuda_version))
            || artifact.files.len()
                != if p.os == "windows" && p.accelerator == "cuda" {
                    2
                } else {
                    1
                }
        {
            return Err("Invalid audio.cpp platform".into());
        }
        let mut ids = std::collections::HashSet::new();
        for file in &artifact.files {
            let url = reqwest::Url::parse(&file.url)?;
            let name = url
                .path_segments()
                .and_then(|mut path| path.next_back())
                .filter(|name| !name.is_empty())
                .ok_or("Missing audio.cpp archive name")?;
            let arch = if p.arch == "x86_64" { "x64" } else { "arm64" };
            let os = if p.os == "linux" { "ubuntu" } else { &p.os };
            let backend = if p.accelerator == "cuda" {
                format!("cuda{}", p.cuda_version.as_deref().unwrap_or(""))
            } else {
                p.accelerator.clone()
            };
            let role = match file.id.as_str() {
                "engine" => "bin",
                "runtime" => "cudart",
                _ => return Err("Invalid audio.cpp artifact role".into()),
            };
            let expected = format!("audio-{}-{role}-{os}-{arch}-{backend}", engine.latest);
            if !ids.insert(&file.id)
                || !name.starts_with(&expected)
                || !matches!(file.format.as_str(), "zip" | "tar.gz")
                || !name.ends_with(&format!(".{}", file.format))
                || file.sha256.len() != 64
                || !file.sha256.bytes().all(|b| b.is_ascii_hexdigit())
                || file.size_bytes == 0
                || url.scheme() != "https"
                || !url.username().is_empty()
                || url.password().is_some()
                || url.query().is_some()
                || url.fragment().is_some()
                || name.contains('%')
                || !names.insert(name.to_owned())
            {
                return Err("Invalid audio.cpp artifact".into());
            }
            assets.push(serde_json::json!({"name":name,"browser_download_url":file.url,"digest":format!("sha256:{}",file.sha256),"size":file.size_bytes}));
        }
        if !ids.contains(&"engine".to_string())
            || (artifact.files.len() == 2 && !ids.contains(&"runtime".to_string()))
        {
            return Err("Incomplete audio.cpp bundle".into());
        }
    }
    if assets.is_empty() {
        return Err("No audio.cpp artifacts listed".into());
    }
    Ok(
        serde_json::json!({"tag_name":engine.latest,"draft":false,"prerelease":false,"assets":assets,"rune_registry":true,"rune_registry_release":selected.release_number,"rune_registry_revisions":revisions}),
    )
}

pub(crate) fn parse_nemo(body: &[u8]) -> Result<serde_json::Value, Box<dyn Error>> {
    let registry: Registry = serde_json::from_slice(body)?;
    if !crate::registry_document::supports_version(registry.schema_version) {
        return Err("Unsupported engine registry schema".into());
    }
    let mut entries = registry
        .engines
        .iter()
        .filter(|entry| entry.id == "nemo-speech");
    let engine = entries
        .next()
        .ok_or("NeMo Speech missing from engine registry")?;
    if entries.next().is_some() || engine.kind != "managed" || engine.name.trim().is_empty() {
        return Err("Invalid NeMo Speech registry entry".into());
    }
    let selected = engine
        .versions
        .get(&engine.latest)
        .ok_or("Missing selected NeMo Speech release")?;
    let mut numbers = std::collections::HashSet::new();
    let mut versions = BTreeMap::new();
    for (tag, entry) in &engine.versions {
        let version = tag.strip_prefix('v').unwrap_or(tag);
        let parts: Vec<_> = version.split('.').collect();
        if parts.len() != 3
            || parts.iter().any(|part| {
                part.parse::<u64>()
                    .ok()
                    .is_none_or(|n| n.to_string() != *part)
            })
            || entry.release_number == 0
            || !numbers.insert(entry.release_number)
            || entry.release_number > selected.release_number
            || versions
                .insert(version.to_string(), entry.release_number)
                .is_some()
        {
            return Err("Invalid NeMo Speech release order".into());
        }
    }
    let mut assets = Vec::new();
    let mut platforms = std::collections::HashSet::new();
    let mut names = std::collections::HashSet::new();
    for artifact in &selected.artifacts {
        let platform = &artifact.platform;
        if !matches!(platform.os.as_str(), "windows" | "linux" | "macos")
            || !matches!(platform.arch.as_str(), "x86_64" | "aarch64")
            || !matches!(
                platform.accelerator.as_str(),
                "cpu" | "cuda" | "vulkan" | "metal"
            )
            || (platform.accelerator != "cuda" && platform.cuda_version.is_some())
            || artifact.executable
                != if platform.os == "windows" {
                    "nemo-speech.exe"
                } else {
                    "nemo-speech"
                }
            || artifact.files.len() != 1
            || !platforms.insert((
                &platform.os,
                &platform.arch,
                &platform.accelerator,
                &platform.cuda_version,
            ))
        {
            return Err("Invalid NeMo Speech platform".into());
        }
        let file = &artifact.files[0];
        let url = reqwest::Url::parse(&file.url)?;
        let name = url
            .path_segments()
            .and_then(|mut path| path.next_back())
            .filter(|name| !name.is_empty())
            .ok_or("Missing NeMo archive name")?;
        if file.id != "engine"
            || !matches!(file.format.as_str(), "zip" | "tar.gz")
            || file.sha256.len() != 64
            || !file.sha256.bytes().all(|b| b.is_ascii_hexdigit())
            || file.size_bytes == 0
            || url.scheme() != "https"
            || !url.username().is_empty()
            || url.password().is_some()
            || url.query().is_some()
            || url.fragment().is_some()
            || name.contains('%')
            || !name.contains(&platform.os)
            || !name.contains(&platform.arch)
            || !names.insert(name.to_string())
        {
            return Err("Invalid NeMo Speech artifact".into());
        }
        assets.push(serde_json::json!({"name":name,"browser_download_url":file.url,"digest":format!("sha256:{}",file.sha256),"size":file.size_bytes}));
    }
    if assets.is_empty() {
        return Err("No NeMo Speech artifacts listed".into());
    }
    Ok(
        serde_json::json!({"tag_name":engine.latest,"draft":false,"prerelease":false,"assets":assets,"rune_registry":true,"rune_registry_release":selected.release_number,"rune_registry_revisions":versions}),
    )
}

pub(crate) fn compare_nemo_revision(
    versions: &BTreeMap<String, u64>,
    installed: &str,
    selected: &str,
) -> Option<std::cmp::Ordering> {
    Some(
        versions
            .get(installed.trim_start_matches('v'))?
            .cmp(versions.get(selected.trim_start_matches('v'))?),
    )
}

fn parse_litert(body: &[u8]) -> Result<BTreeMap<String, File>, Box<dyn Error>> {
    let candidate = read_litert(body)?;
    let reviewed = bundled_litert();
    if candidate.version != reviewed.version
        || candidate.files.iter().any(|(id, file)| {
            reviewed.files.get(id).is_none_or(|trusted| {
                file.sha256 != trusted.sha256 || file.size_bytes != trusted.size_bytes
            })
        })
    {
        return Err("Invalid or unreviewed LiteRT component".into());
    }
    Ok(candidate.files)
}

pub(crate) fn bundled_litert() -> &'static RuntimeRelease {
    static RELEASE: std::sync::LazyLock<RuntimeRelease> = std::sync::LazyLock::new(|| {
        read_litert(crate::registry_document::ENGINES.as_bytes())
            .expect("invalid bundled LiteRT release metadata")
    });
    &RELEASE
}

fn read_litert(body: &[u8]) -> Result<RuntimeRelease, Box<dyn Error>> {
    let registry: Registry = serde_json::from_slice(body)?;
    if !crate::registry_document::supports_version(registry.schema_version) {
        return Err("Unsupported engine registry schema".into());
    }
    let mut engines = registry
        .engines
        .iter()
        .filter(|engine| engine.id == "litert");
    let engine = engines
        .next()
        .ok_or("LiteRT missing from engine registry")?;
    if engines.next().is_some()
        || engine.kind != "managed"
        || engine.name.trim().is_empty()
        || engine.latest.is_empty()
        || !engine
            .latest
            .bytes()
            .all(|byte| byte.is_ascii_digit() || byte == b'.')
    {
        return Err("Unsupported LiteRT registry entry".into());
    }
    let version = engine
        .versions
        .get(&engine.latest)
        .ok_or("LiteRT version missing")?;
    let mut numbers = std::collections::HashSet::new();
    if engine.versions.values().any(|value| {
        value.release_number == 0
            || !numbers.insert(value.release_number)
            || value.release_number > version.release_number
    }) {
        return Err("Invalid LiteRT release order".into());
    }
    if version.artifacts.len() != 1 {
        return Err("Invalid LiteRT artifact bundle".into());
    }
    let artifact = &version.artifacts[0];
    if artifact.platform.os != "windows"
        || artifact.platform.arch != "x86_64"
        || artifact.platform.accelerator != "cpu"
        || artifact.platform.cuda_version.is_some()
        || artifact.executable != "libLiteRt.dll"
        || artifact.files.len() != 3
    {
        return Err("Invalid LiteRT platform bundle".into());
    }
    let mut files = BTreeMap::new();
    for file in &artifact.files {
        let format = match file.id.as_str() {
            "cpu" | "gpu" => "dll",
            "dxc" => "zip",
            _ => return Err("Unknown LiteRT component".into()),
        };
        let url = reqwest::Url::parse(&file.url)?;
        if url.scheme() != "https"
            || !url.username().is_empty()
            || url.password().is_some()
            || url.fragment().is_some()
            || url.query().is_some()
            || file.sha256.len() != 64
            || !file.sha256.bytes().all(|byte| byte.is_ascii_hexdigit())
            || file.size_bytes == 0
            || file.format != format
            || files.insert(file.id.clone(), file.clone()).is_some()
        {
            return Err("Invalid or unreviewed LiteRT component".into());
        }
    }
    Ok(RuntimeRelease {
        version: engine.latest.clone(),
        files,
    })
}

pub(crate) fn onnx_files(
    client: &reqwest::blocking::Client,
) -> Result<BTreeMap<String, File>, Box<dyn Error>> {
    if LOCAL_REGISTRY.get().is_some() || std::env::var_os(ENGINE_REGISTRY_ENV).is_some() {
        parse_onnx(&fetch_document(client)?)
    } else {
        Ok(bundled_onnx().files.clone())
    }
}

pub(crate) struct RuntimeRelease {
    pub(crate) version: String,
    pub(crate) files: BTreeMap<String, File>,
}

pub(crate) fn bundled_onnx() -> &'static RuntimeRelease {
    static RELEASE: std::sync::LazyLock<RuntimeRelease> = std::sync::LazyLock::new(|| {
        read_onnx(crate::registry_document::ENGINES.as_bytes())
            .expect("invalid bundled ONNX Runtime release")
    });
    &RELEASE
}

fn parse_onnx(body: &[u8]) -> Result<BTreeMap<String, File>, Box<dyn Error>> {
    let candidate = read_onnx(body)?;
    let reviewed = bundled_onnx();
    if candidate.version != reviewed.version
        || candidate.files.iter().any(|(id, file)| {
            reviewed
                .files
                .get(id)
                .is_none_or(|expected| file.sha256 != expected.sha256)
        })
    {
        return Err("Invalid or unreviewed ONNX component".into());
    }
    Ok(candidate.files)
}

fn read_onnx(body: &[u8]) -> Result<RuntimeRelease, Box<dyn Error>> {
    let registry: Registry = serde_json::from_slice(body)?;
    if !crate::registry_document::supports_version(registry.schema_version) {
        return Err("Unsupported engine registry schema".into());
    }
    let mut engines = registry.engines.iter().filter(|engine| engine.id == "onnx");
    let engine = engines.next().ok_or("ONNX missing from engine registry")?;
    if engines.next().is_some()
        || engine.kind != "managed"
        || engine.name.trim().is_empty()
        || engine.latest.is_empty()
    {
        return Err("Unsupported ONNX registry entry".into());
    }
    let version = engine
        .versions
        .get(&engine.latest)
        .ok_or("ONNX version missing")?;
    let mut numbers = std::collections::HashSet::new();
    if engine.versions.values().any(|value| {
        value.release_number == 0
            || !numbers.insert(value.release_number)
            || value.release_number > version.release_number
    }) {
        return Err("Invalid ONNX release order".into());
    }
    if version.artifacts.len() != 1 {
        return Err("Invalid ONNX artifact bundle".into());
    }
    let artifact = &version.artifacts[0];
    if artifact.platform.os != "windows"
        || artifact.platform.arch != "x86_64"
        || artifact.platform.accelerator != "cuda"
        || artifact.platform.cuda_version.as_deref() != Some("12")
        || artifact.executable != "onnxruntime.dll"
        || artifact.files.len() != 4
    {
        return Err("Invalid ONNX platform bundle".into());
    }
    let mut files = BTreeMap::new();
    for file in &artifact.files {
        let format = match file.id.as_str() {
            "ort" => "zip",
            "cudnn" | "cublas" | "cudart" => "whl",
            _ => return Err("Unknown ONNX component".into()),
        };
        let url = reqwest::Url::parse(&file.url)?;
        if url.scheme() != "https"
            || !url.username().is_empty()
            || url.password().is_some()
            || url.fragment().is_some()
            || url.query().is_some()
            || file.sha256.len() != 64
            || !file.sha256.bytes().all(|b| b.is_ascii_hexdigit())
            || file.size_bytes == 0
            || file.format != format
            || files.insert(file.id.clone(), file.clone()).is_some()
        {
            return Err("Invalid or unreviewed ONNX component".into());
        }
    }
    Ok(RuntimeRelease {
        version: engine.latest.clone(),
        files,
    })
}

fn parse_llama(body: &[u8]) -> Result<serde_json::Value, Box<dyn Error>> {
    parse_llama_engine(body, "llama-server")
}

fn parse_llama_engine(body: &[u8], engine_id: &str) -> Result<serde_json::Value, Box<dyn Error>> {
    parse_llama_for(
        body,
        engine_id,
        std::env::consts::OS,
        std::env::consts::ARCH,
    )
}

fn parse_llama_for(
    body: &[u8],
    engine_id: &str,
    os: &str,
    arch: &str,
) -> Result<serde_json::Value, Box<dyn Error>> {
    let registry: Registry = serde_json::from_slice(body)?;
    if !crate::registry_document::supports_version(registry.schema_version) {
        return Err("Unsupported engine registry schema".into());
    }
    let mut ids = std::collections::HashSet::new();
    if registry.engines.iter().any(|e| !ids.insert(&e.id)) {
        return Err("Duplicate engine registry ID".into());
    }
    let engine = registry
        .engines
        .iter()
        .find(|e| e.id == engine_id)
        .ok_or("llama-server missing from engine registry")?;
    if engine.kind != "managed" || engine.name.trim().is_empty() {
        return Err("Invalid llama-server registry entry".into());
    }
    let tag = &engine.latest;
    let version = engine
        .versions
        .get(tag)
        .ok_or("Missing selected engine version")?;
    let mut release_numbers = std::collections::HashSet::new();
    let mut registry_versions = BTreeMap::new();
    let mut registry_revisions = BTreeMap::new();
    for (id, entry) in &engine.versions {
        let number = if engine_id == "llama-server-prism" {
            let (build, commit) = prism_identity(id).ok_or("Invalid Prism build identity")?;
            registry_revisions.insert(id.clone(), entry.release_number);
            if commit.is_empty() {
                return Err("Invalid Prism commit".into());
            }
            build
        } else {
            id.strip_prefix('b')
                .and_then(|s| s.parse::<u64>().ok())
                .filter(|number| format!("b{number}") == *id)
                .ok_or("Invalid llama-server build identity")?
        };
        if registry_versions
            .insert(number, entry.release_number)
            .is_some()
        {
            return Err("Duplicate llama-server build identity".into());
        }
    }
    if engine
        .versions
        .values()
        .any(|v| v.release_number == 0 || !release_numbers.insert(v.release_number))
        || engine
            .versions
            .values()
            .any(|v| v.release_number > version.release_number)
    {
        return Err("Invalid registry release order".into());
    }
    if engine_id == "llama-server"
        && tag
            .strip_prefix('b')
            .is_none_or(|n| n.is_empty() || !n.bytes().all(|b| b.is_ascii_digit()))
    {
        return Err("Invalid engine build".into());
    }
    // Upstream stopped shipping Intel Mac archives. Preserve the real build identity.
    let (tag, version) = if engine_id == "llama-server" && (os, arch) == ("macos", "x86_64") {
        engine
            .versions
            .iter()
            .filter(|(_, v)| {
                v.artifacts
                    .iter()
                    .any(|a| a.platform.os == os && a.platform.arch == arch)
            })
            .max_by_key(|(_, v)| v.release_number)
            .ok_or("No Intel Mac llama-server build")?
    } else {
        (tag, version)
    };
    let mut assets = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut platforms = std::collections::HashSet::new();
    for artifact in &version.artifacts {
        let platform = &artifact.platform;
        if !matches!(platform.os.as_str(), "windows" | "linux" | "macos")
            || !matches!(platform.arch.as_str(), "x86_64" | "aarch64")
            || !matches!(platform.accelerator.as_str(), "cpu" | "vulkan" | "cuda")
            || (platform.accelerator == "cuda") != platform.cuda_version.is_some()
            || artifact.files.is_empty()
            || artifact.executable
                != if platform.os == "windows" {
                    "llama-server.exe"
                } else {
                    "llama-server"
                }
        {
            return Err("Invalid engine artifact platform".into());
        }
        if !platforms.insert((
            &platform.os,
            &platform.arch,
            &platform.accelerator,
            &platform.cuda_version,
        )) {
            return Err("Duplicate engine platform".into());
        }
        if artifact.files.iter().filter(|f| f.id == "engine").count() != 1
            || artifact.files.iter().filter(|f| f.id == "runtime").count()
                != usize::from(platform.accelerator == "cuda" && platform.os == "windows")
        {
            return Err("Invalid engine artifact bundle".into());
        }
        for file in &artifact.files {
            let url = reqwest::Url::parse(&file.url)?;
            let name = url
                .path_segments()
                .and_then(|mut p| p.next_back())
                .filter(|n| !n.is_empty())
                .ok_or("Missing archive name")?;
            if url.scheme() != "https"
                || url.username() != ""
                || url.password().is_some()
                || url.query().is_some()
                || url.fragment().is_some()
                || name.contains('%')
                || !matches!(file.format.as_str(), "zip" | "tar.gz")
                || file.sha256.len() != 64
                || !file.sha256.bytes().all(|c| c.is_ascii_hexdigit())
                || file.size_bytes == 0
                || !matches!(file.id.as_str(), "engine" | "runtime")
            {
                return Err("Invalid engine artifact metadata".into());
            }
            if !seen.insert(name.to_string()) {
                return Err("Duplicate engine archive name".into());
            }
            if platform.os == os && platform.arch == arch {
                assets.push(serde_json::json!({"name": name, "browser_download_url":file.url, "digest":format!("sha256:{}", file.sha256), "size":file.size_bytes}));
            }
        }
    }
    if assets.is_empty() {
        return Err("No engine artifacts listed".into());
    }
    let mut release = serde_json::json!({"tag_name":tag,"draft":false,"prerelease":true,"assets":assets,"rune_registry":true,"rune_registry_release":version.release_number,"rune_registry_versions":registry_versions,"rune_registry_revisions":registry_revisions});
    registry
        .extensions
        .add_publication_date(engine_id, &mut release);
    Ok(release)
}

pub(crate) fn prism_identity(tag: &str) -> Option<(u64, &str)> {
    let (build, commit) = tag.strip_prefix("prism-b")?.split_once('-')?;
    let number = build.parse::<u64>().ok()?;
    if format!("{number}") != build
        || !(7..=40).contains(&commit.len())
        || !commit.bytes().all(|c| c.is_ascii_hexdigit())
    {
        return None;
    }
    Some((number, commit))
}

pub(crate) fn compare_prism_revision(
    versions: &BTreeMap<String, u64>,
    installed_build: u64,
    installed_commit: &str,
    selected: &str,
) -> Option<std::cmp::Ordering> {
    let mut matches = versions.iter().filter(|(tag, _)| {
        prism_identity(tag).is_some_and(|(build, commit)| {
            build == installed_build
                && installed_commit.len() >= 7
                && installed_commit
                    .to_ascii_lowercase()
                    .starts_with(&commit.to_ascii_lowercase())
        })
    });
    let (_, installed) = matches.next()?;
    if matches.next().is_some() {
        return None;
    }
    Some(installed.cmp(versions.get(selected)?))
}

pub(crate) fn compare_llama_build(
    versions: &BTreeMap<u64, u64>,
    installed: u64,
    selected: u64,
) -> Option<std::cmp::Ordering> {
    Some(versions.get(&installed)?.cmp(versions.get(&selected)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    const SEED: &[u8] = include_bytes!("../../../../../public/registry/engines.v2.json");

    #[test]
    fn needle_registry_validates_reviewed_platform_and_immutable_artifact() {
        for (os, arch) in [
            ("windows", "x86_64"),
            ("windows", "aarch64"),
            ("linux", "x86_64"),
            ("linux", "aarch64"),
            ("linux", "riscv64"),
            ("android", "aarch64"),
            ("android", "riscv64"),
            ("macos", "aarch64"),
        ] {
            let runtime = parse_needle(SEED, os, arch).unwrap();
            assert_eq!(runtime.revision.len(), 40);
            assert_eq!(runtime.file.sha256.len(), 64);
        }
        assert!(parse_needle(SEED, "macos", "x86_64").is_err());
        let mut changed: serde_json::Value = serde_json::from_slice(SEED).unwrap();
        let engine = changed["engines"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|entry| entry["id"] == "needle")
            .unwrap();
        let old_version = engine["latest"].as_str().unwrap().to_owned();
        let mut updated = engine["versions"]
            .as_object_mut()
            .unwrap()
            .remove(&old_version)
            .unwrap();
        let file = &mut updated["artifacts"][0]["files"][0];
        let new_revision = "a".repeat(40);
        file["url"] = serde_json::json!(format!(
            "https://huggingface.co/Cactus-Compute/cactus/resolve/{new_revision}/releases/9.8.7/windows-x86_64/cactus.exe"
        ));
        engine["latest"] = serde_json::json!("9.8.7");
        engine["versions"]["9.8.7"] = updated;
        let runtime =
            parse_needle(&serde_json::to_vec(&changed).unwrap(), "windows", "x86_64").unwrap();
        assert_eq!(runtime.version, "9.8.7");
        assert_eq!(runtime.revision, new_revision);
        let mut registry: serde_json::Value = serde_json::from_slice(SEED).unwrap();
        let needle = registry["engines"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|entry| entry["id"] == "needle")
            .unwrap();
        let version = needle["latest"].as_str().unwrap().to_owned();
        let file = &mut needle["versions"][&version]["artifacts"][0]["files"][0];
        file["url"] = serde_json::json!("https://example.com/binary");
        assert!(
            parse_needle(&serde_json::to_vec(&registry).unwrap(), "windows", "x86_64").is_err()
        );
    }
    #[test]
    fn embedded_llama_uses_the_reviewed_bundled_registry() {
        let client = reqwest::blocking::Client::new();
        let actual = llama_release_for_host(&client, true).unwrap();
        let expected = parse_llama(crate::registry_document::ENGINES.as_bytes()).unwrap();
        assert_eq!(actual, expected);
        assert!(
            actual["assets"]
                .as_array()
                .is_some_and(|assets| !assets.is_empty())
        );
    }
    #[test]
    fn unsloth_default_selects_matching_windows_packages_only() {
        let registry: Registry = serde_json::from_str(crate::registry_document::ENGINES).unwrap();
        let preferred = registry.extensions.llama_windows_x64.unwrap();
        let whisper = registry.extensions.whisper_windows_x64.unwrap();
        let runtime = whisper.runtime.as_ref().unwrap_or(&preferred);
        assert_eq!(runtime.tag, whisper.llama_tag);
        preferred_llama_release(runtime, &runtime.cpu).unwrap();
        preferred_llama_release(runtime, &runtime.cuda.as_ref().unwrap().package).unwrap();
        let caps = ["12.0".to_owned()];
        let cpu = preferred_llama_package(&preferred, None, &[]).unwrap();
        let gpu = preferred_llama_package(&preferred, Some((13, 5)), &caps).unwrap();
        assert!(cpu.url.ends_with("-windows-x64-cpu.zip"));
        assert!(gpu.url.ends_with("-windows-x64-cuda13-portable.zip"));
        for (driver, capabilities) in [
            ((12, 8), caps.as_slice()),
            ((13, 2), caps.as_slice()),
            ((13, 5), &[]),
            ((13, 5), &["8.7".to_owned()]),
        ] {
            assert!(preferred_llama_package(&preferred, Some(driver), capabilities).is_none());
        }
        for package in [cpu, gpu] {
            let release = preferred_llama_release(&preferred, package).unwrap();
            let selected = super::super::download::preferred_release(&release)
                .expect("the installer must accept the pinned Unsloth release");
            assert_eq!(selected["tag_name"], preferred.tag);
            assert_eq!(selected["assets"][0]["browser_download_url"], package.url);
        }
        let release = preferred_llama_release(&preferred, gpu).unwrap();
        assert_eq!(release["rune_build_tag"], "b13656");
        assert!(release["rune_registry_versions"]["12603"].is_null());
        assert_eq!(release["rune_registry_versions"]["12651"], 4);
        assert_eq!(release["rune_registry_versions"]["12776"], 5);
        assert_eq!(release["rune_registry_versions"]["12966"], 6);
        assert_eq!(release["rune_registry_versions"]["13029"], 7);
        assert_eq!(release["rune_registry_versions"]["13146"], 8);
        assert_eq!(release["rune_registry_versions"]["13171"], 9);
        assert_eq!(release["rune_registry_versions"]["13656"], 10);
        assert_eq!(
            release["rune_preselected_asset"],
            release["assets"][0]["name"]
        );
    }
    #[test]
    fn the_newer_registry_decides_the_latest_engine() {
        let document = |latest: &str| {
            format!(
                r#"{{"engines":[{{"id":"a","latest":"{latest}","versions":{{"1":{{"release_number":1}},"2":{{"release_number":2}}}}}}]}}"#
            )
            .into_bytes()
        };
        let (old, new) = (document("1"), document("2"));
        assert_eq!(newer_document(old.clone(), &new, "a"), new);
        assert_eq!(newer_document(new.clone(), &old, "a"), new);
        assert_eq!(newer_document(old.clone(), &new, "missing"), old);
        assert_eq!(newer_document(b"broken".to_vec(), &new, "a"), b"broken");
    }

    #[test]
    fn unsloth_linux_packages_match_the_windows_release() {
        let registry: Registry = serde_json::from_str(crate::registry_document::ENGINES).unwrap();
        let linux = registry.extensions.llama_linux_x64.unwrap();
        let windows = registry.extensions.llama_windows_x64.unwrap();
        assert_eq!(linux.tag, windows.tag);
        assert_eq!(linux.commit, windows.commit);
        assert_eq!(linux.previous_builds, windows.previous_builds);
        let gpu = preferred_llama_package(&linux, Some((13, 5)), &["12.0".to_owned()]).unwrap();
        assert!(gpu.url.ends_with("-linux-x64-cuda13-newer.tar.gz"));
        // This package has no code for cards older than the RTX 30 series.
        assert!(preferred_llama_package(&linux, Some((13, 5)), &["7.5".to_owned()]).is_none());
        for package in [gpu, &linux.cpu] {
            preferred_llama_release(&linux, package).unwrap();
        }
        let mut wrong = gpu.clone();
        wrong.format = "zip".into();
        assert!(preferred_llama_release(&linux, &wrong).is_err());
    }
    #[test]
    fn prism_registry_orders_only_matching_build_and_commit() {
        let release = parse_llama_engine(SEED, "llama-server-prism").unwrap();
        let versions: BTreeMap<String, u64> =
            serde_json::from_value(release["rune_registry_revisions"].clone()).unwrap();
        let latest = "prism-b12397-30256a2";
        assert_eq!(
            compare_prism_revision(&versions, 10831, "9d9efea11", latest),
            Some(std::cmp::Ordering::Less)
        );
        assert_eq!(
            compare_prism_revision(&versions, 12128, "d7b289683", latest),
            Some(std::cmp::Ordering::Less)
        );
        assert_eq!(
            compare_prism_revision(&versions, 12232, "f70247610", latest),
            Some(std::cmp::Ordering::Less)
        );
        assert_eq!(
            compare_prism_revision(&versions, 12397, "30256a2", latest),
            Some(std::cmp::Ordering::Equal)
        );
        assert_eq!(
            compare_prism_revision(&versions, 12232, "aaaaaaa", latest),
            None
        );
        assert_eq!(
            compare_prism_revision(&versions, 42, "f70247610", latest),
            None
        );
        assert!(
            release["assets"]
                .as_array()
                .is_some_and(|assets| !assets.is_empty())
        );
    }
    #[test]
    fn sd_registry_contains_verified_bundles_and_ordered_commits() {
        let release = parse_sd(SEED).unwrap();
        let latest = "master-1307-0a45f1e";
        assert_eq!(release["tag_name"], latest);
        assert_eq!(release["rune_registry_revisions"]["c6dfa9d"], 1);
        assert_eq!(release["rune_registry_revisions"]["3be2378"], 2);
        assert_eq!(release["rune_registry_revisions"]["532d2c1"], 3);
        assert_eq!(release["rune_registry_revisions"]["e637c7b"], 4);
        assert_eq!(release["rune_registry_revisions"]["5fdf590"], 5);
        assert_eq!(release["rune_registry_revisions"]["825c96f"], 6);
        assert_eq!(release["rune_registry_revisions"]["9e2415c"], 7);
        {
            let revisions =
                serde_json::from_value(release["rune_registry_revisions"].clone()).unwrap();
            assert_eq!(
                compare_sd_registry(
                    &revisions,
                    "commit c6dfa9def12fd0cb36ac7149ba30a75792bedbf0",
                    latest
                ),
                Some(std::cmp::Ordering::Less)
            );
            assert_eq!(
                compare_sd_registry(&revisions, "commit 0a45f1e", latest),
                Some(std::cmp::Ordering::Equal)
            );
            assert_eq!(
                compare_sd_registry(&revisions, "commit ffffffff", latest),
                None
            );
        }
        assert_eq!(release["assets"].as_array().unwrap().len(), 7);
        let mut bad: serde_json::Value = serde_json::from_slice(SEED).unwrap();
        let engine = bad["engines"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|entry| entry["id"] == "sd-server")
            .unwrap();
        engine["versions"][latest]["artifacts"][2]["files"]
            .as_array_mut()
            .unwrap()
            .pop();
        assert!(parse_sd(&serde_json::to_vec(&bad).unwrap()).is_err());
    }
    #[test]
    fn crispasr_registry_validates_artifacts_and_release_order() {
        let release = parse_crispasr(SEED).unwrap();
        assert_eq!(release["tag_name"], "v0.8.61");
        assert_eq!(release["rune_registry_revisions"]["0.8.48"], 1);
        assert_eq!(release["rune_registry_revisions"]["0.8.49"], 2);
        assert_eq!(release["rune_registry_revisions"]["0.8.55"], 3);
        assert_eq!(release["rune_registry_revisions"]["0.8.56"], 4);
        assert_eq!(release["rune_registry_revisions"]["0.8.59"], 5);
        assert_eq!(release["assets"].as_array().unwrap().len(), 12);
        let mut bad: serde_json::Value = serde_json::from_slice(SEED).unwrap();
        let engine = bad["engines"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|e| e["id"] == "crispasr")
            .unwrap();
        engine["versions"]["v0.8.61"]["artifacts"][0]["files"][0]["sha256"] = "bad".into();
        assert!(parse_crispasr(&serde_json::to_vec(&bad).unwrap()).is_err());
    }
    #[test]
    fn audio_registry_requires_complete_verified_bundles() {
        let release = parse_audio(SEED).unwrap();
        let latest = "v0.9.9";
        assert_eq!(release["tag_name"], latest);
        assert_eq!(release["rune_registry_revisions"]["0.9.3"], 1);
        assert_eq!(release["rune_registry_revisions"]["0.9.6"], 2);
        assert_eq!(release["rune_registry_revisions"]["0.9.7"], 3);
        assert_eq!(release["rune_registry_revisions"]["0.9.8"], 4);
        assert_eq!(release["rune_registry_revisions"]["0.9.9"], 6);
        assert_eq!(release["assets"].as_array().unwrap().len(), 8);
        let mut bad: serde_json::Value = serde_json::from_slice(SEED).unwrap();
        let engine = bad["engines"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|entry| entry["id"] == "audio-cpp")
            .unwrap();
        engine["versions"][latest]["artifacts"][4]["files"]
            .as_array_mut()
            .unwrap()
            .pop();
        assert!(parse_audio(&serde_json::to_vec(&bad).unwrap()).is_err());
    }

    #[test]
    fn audio_identity_recognizes_only_known_custom_build() {
        assert_eq!(
            audio_identity("audio.cpp 0.9.3\ngit: abc"),
            Some(("0.9.3", false))
        );
        assert_eq!(
            audio_identity("audio.cpp 0.9.3 (rune-gguf1)\ngit: 41c1f8f"),
            Some(("0.9.3", true))
        );
        assert_eq!(audio_identity("audio.cpp 0.9.3 (other)"), None);
        assert_eq!(audio_identity("audio.cpp 0.9.4 (rune-gguf1)"), None);
    }
    #[test]
    fn nemo_registry_contains_verified_cross_platform_packages() {
        let release = parse_nemo(SEED).unwrap();
        let latest = "v0.4.0";
        assert_eq!(release["tag_name"], latest);
        assert_eq!(release["rune_registry_revisions"]["0.3.0"], 1);
        assert_eq!(release["rune_registry_revisions"]["0.3.1"], 2);
        assert_eq!(release["rune_registry_revisions"]["0.4.0"], 3);
        assert!(release["assets"].as_array().unwrap().len() >= 10);
        let mut bad: serde_json::Value = serde_json::from_slice(SEED).unwrap();
        let engine = bad["engines"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|engine| engine["id"] == "nemo-speech")
            .unwrap();
        engine["versions"][latest]["artifacts"][0]["files"][0]["sha256"] = "bad".into();
        assert!(parse_nemo(&serde_json::to_vec(&bad).unwrap()).is_err());
    }
    #[test]
    fn litert_registry_pins_all_runtime_components() {
        let files = parse_litert(SEED).unwrap();
        assert_eq!(files.len(), 3);
        assert_eq!(files["cpu"].size_bytes, 10496512);
        let mut value: serde_json::Value = serde_json::from_slice(SEED).unwrap();
        let engine = value["engines"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|e| e["id"] == "litert")
            .unwrap();
        engine["versions"]["2.5.0"]["artifacts"][0]["files"][0]["sha256"] = "bad".into();
        assert!(parse_litert(&serde_json::to_vec(&value).unwrap()).is_err());
        let engine = value["engines"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|e| e["id"] == "litert")
            .unwrap();
        engine["latest"] = "2.4.0".into();
        assert!(parse_litert(&serde_json::to_vec(&value).unwrap()).is_err());
    }
    #[test]
    fn onnx_registry_pins_all_runtime_components() {
        let files = parse_onnx(SEED).unwrap();
        assert_eq!(files.len(), 4);
        assert_eq!(files["ort"].size_bytes, 290645686);
        let mut value: serde_json::Value = serde_json::from_slice(SEED).unwrap();
        let engine = value["engines"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|e| e["id"] == "onnx")
            .unwrap();
        engine["versions"]["1.32.0"]["artifacts"][0]["files"][1]["sha256"] = "bad".into();
        assert!(parse_onnx(&serde_json::to_vec(&value).unwrap()).is_err());
    }
    #[test]
    fn keyhole_release_pins_both_native_components() {
        let pins = serde_json::from_slice::<Registry>(SEED).unwrap().extensions;
        for (os, pin, ext) in [
            ("windows", pins.keyhole_windows_x64.unwrap(), "zip"),
            ("linux", pins.keyhole_linux_x64.unwrap(), "tar.gz"),
        ] {
            assert_eq!(
                pin.package.url,
                format!(
                    "https://github.com/iTroy0/Keyhole/releases/download/v{0}/Keyhole-{0}-{os}-x64.{ext}",
                    pin.version
                )
            );
            assert!(pin.package.size_bytes > 0);
            for digest in [pin.package.sha256, pin.binary_sha256, pin.warm_sha256] {
                assert_eq!(digest.len(), 64);
                assert!(digest.bytes().all(|b| b.is_ascii_hexdigit()));
            }
        }
    }
    #[test]
    fn seed_is_valid_and_pinned() {
        let intel = parse_llama_for(SEED, "llama-server", "macos", "x86_64").unwrap();
        assert_eq!(intel["tag_name"], "b13146");
        assert_eq!(intel["published_at"], "2026-12-10");
        let r = parse_llama_for(SEED, "llama-server", "linux", "x86_64").unwrap();
        assert_eq!(r["tag_name"], "b13718");
        assert_eq!(r["published_at"], "2026-12-26");
        let order: BTreeMap<u64, u64> =
            serde_json::from_value(r["rune_registry_versions"].clone()).unwrap();
        assert_eq!(
            compare_llama_build(&order, 13718, 13718),
            Some(std::cmp::Ordering::Equal)
        );
        assert_eq!(
            compare_llama_build(&order, 13146, 13718),
            Some(std::cmp::Ordering::Less)
        );
        assert!(!r["assets"].as_array().unwrap().is_empty());
    }

    #[test]
    fn registry_order_is_independent_of_upstream_build_numbers() {
        let order = BTreeMap::from([(900, 1), (3, 2), (100, 3)]);
        use std::cmp::Ordering;
        assert_eq!(compare_llama_build(&order, 900, 3), Some(Ordering::Less));
        assert_eq!(compare_llama_build(&order, 3, 3), Some(Ordering::Equal));
        assert_eq!(compare_llama_build(&order, 100, 3), Some(Ordering::Greater));
        assert_eq!(compare_llama_build(&order, 42, 3), None);
        assert_eq!(compare_llama_build(&order, 3, 42), None);
    }
    #[test]
    fn rejects_invalid_registry_data() {
        let mut v: serde_json::Value = serde_json::from_slice(SEED).unwrap();
        let engine = v["engines"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|e| e["id"] == "llama-server")
            .unwrap();
        engine["versions"]["b13718"]["artifacts"][0]["files"][0]["sha256"] = "bad".into();
        assert!(
            parse_llama_for(
                &serde_json::to_vec(&v).unwrap(),
                "llama-server",
                "linux",
                "x86_64"
            )
            .is_err()
        );
        v["schema_version"] = 9.into();
        assert!(parse_llama(&serde_json::to_vec(&v).unwrap()).is_err());
    }

    #[test]
    fn latest_is_explicit_not_lexicographically_selected() {
        let mut v: serde_json::Value = serde_json::from_slice(SEED).unwrap();
        let version = {
            let engine = v["engines"]
                .as_array()
                .unwrap()
                .iter()
                .find(|e| e["id"] == "llama-server")
                .unwrap();
            engine["versions"]["b12806"].clone()
        };
        let engine = v["engines"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|e| e["id"] == "llama-server")
            .unwrap();
        engine["versions"]["b9"] = version;
        let latest = engine["latest"].as_str().unwrap();
        let latest_number = engine["versions"][latest]["release_number"]
            .as_u64()
            .unwrap();
        engine["versions"]["b9"]["release_number"] = (latest_number + 1).into();
        engine["latest"] = "b9".into();
        assert_eq!(
            parse_llama(&serde_json::to_vec(&v).unwrap()).unwrap()["tag_name"],
            "b9"
        );
        let engine = v["engines"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|e| e["id"] == "llama-server")
            .unwrap();
        engine["latest"] = "b10".into();
        assert!(parse_llama(&serde_json::to_vec(&v).unwrap()).is_err());
    }

    #[test]
    fn release_numbers_must_be_unique_positive_and_latest_must_be_newest() {
        let mut v: serde_json::Value = serde_json::from_slice(SEED).unwrap();
        let version = {
            let engine = v["engines"]
                .as_array()
                .unwrap()
                .iter()
                .find(|e| e["id"] == "llama-server")
                .unwrap();
            engine["versions"]["b12806"].clone()
        };
        let engine = v["engines"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|e| e["id"] == "llama-server")
            .unwrap();
        engine["versions"]["b9"] = version;
        assert!(parse_llama(&serde_json::to_vec(&v).unwrap()).is_err());
        let engine = v["engines"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|e| e["id"] == "llama-server")
            .unwrap();
        let latest = engine["latest"].as_str().unwrap();
        let latest_number = engine["versions"][latest]["release_number"]
            .as_u64()
            .unwrap();
        engine["versions"]["b9"]["release_number"] = (latest_number + 1).into();
        assert!(parse_llama(&serde_json::to_vec(&v).unwrap()).is_err());
        let engine = v["engines"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|e| e["id"] == "llama-server")
            .unwrap();
        engine["latest"] = "b9".into();
        assert!(parse_llama(&serde_json::to_vec(&v).unwrap()).is_ok());
        let engine = v["engines"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|e| e["id"] == "llama-server")
            .unwrap();
        engine["versions"]["b12027"]["release_number"] = 0.into();
        assert!(parse_llama(&serde_json::to_vec(&v).unwrap()).is_err());
    }
}
