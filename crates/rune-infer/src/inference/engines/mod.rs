pub mod audio;
pub mod basalt;
pub mod crispasr;
pub mod download;
pub mod gnm;
pub(crate) mod linux_cpu;
pub mod litert;
pub mod llama_server;
pub mod needle;
pub mod nemo_speech;
pub mod onnx;
pub(crate) mod registry;
pub(crate) mod release_cache;
pub mod sd_server;
pub mod sherpa_onnx;
pub(crate) mod speech;
pub(crate) mod trellis;
pub mod whisper;
pub(crate) mod woof;

pub(crate) mod update;

fn engine_model_path(path: &str) -> &str {
    // Some native engines reject verbatim Windows paths or append forward slashes.
    #[cfg(windows)]
    if let Some(ordinary) = path.strip_prefix(r"\\?\")
        && std::path::Path::new(ordinary).is_absolute()
        && std::fs::canonicalize(ordinary)
            .is_ok_and(|resolved| resolved == std::path::Path::new(path))
    {
        return ordinary;
    }
    path
}
