#![allow(clippy::too_many_arguments, clippy::collapsible_if)]

pub mod api;
pub mod audio_operations;
mod background;
pub mod catalog_management;
pub mod config;
pub mod detect;
pub mod embedding;
mod engine_inventory;
pub use engine_inventory::{ENGINES_DIR_ENV, set_default_engines_dir, set_engines_dir};
pub use inference::engines::registry::{ENGINE_REGISTRY_ENV, set_engine_registry};
mod engine_releases;
pub mod home;
mod host;
pub mod inference;
pub mod media;
pub mod model_management;
pub mod model_registry;
mod model_storage;
mod reasoning;
mod registry_document;
mod resources;
mod routing;
pub mod schema;
pub mod server;
mod tunnel;
mod web;
pub mod worker {
    pub use crate::background::{paused, setup_worker, start_worker, stop_worker, until_paused};
    pub use crate::host::{Desktop, init_logging, initialize, run_helper};
    pub use crate::server::serve_embedded_with_management as serve_embedded;
    pub use crate::web::{LogLayer, UI_DIR_ENV};
}
pub mod setup;
pub mod telemetry;
pub mod types;

pub use api::{AppState, create_router};
pub use config::{
    Modality, ModelConfig, ModelRegistry, ProviderType, RateLimitConfig, ServerConfig,
};
pub use types::{
    ApiError, ChatCompletionRequest, Choice, ChoiceDelta, HealthResponse, LivezResponse, ModelInfo,
    ModelsResponse, ReadyzResponse, SseResponse,
};

pub const CLI_LOGO: &str = "          .   .\n     . .         . .\n   .     o  o  o     .\n      o   o   o   o\n .  o   o       o   o  .\n.  o  o  O  O  O  o  o  .\n            *\n.  o  o  O  O  O  o  o  .\n .  o   o       o   o  .\n      o   o   o   o\n   .     o  o  o     .\n     . .         . .\n          .   .";
