pub mod audio;
pub mod basalt;
pub mod crispasr;
pub mod download;
pub mod encoder;
pub mod gnm;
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

#[cfg_attr(not(feature = "tui"), allow(dead_code))]
pub(crate) mod update;
