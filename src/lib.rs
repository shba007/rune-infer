#![allow(clippy::too_many_arguments, clippy::collapsible_if)]

pub mod api;
pub mod audio_operations;
pub mod catalog_management;
pub mod config;
pub mod detect;
pub mod embedding;
mod engine_inventory;
pub use engine_inventory::{ENGINES_DIR_ENV, set_default_engines_dir, set_engines_dir};
pub use inference::engines::registry::{ENGINE_REGISTRY_ENV, set_engine_registry};
mod engine_releases;
pub mod home;
pub mod inference;
#[cfg(feature = "master")]
pub mod master;
pub mod media;
pub mod model_management;
pub mod model_registry;
mod model_storage;
mod pool;
pub mod proxy;
mod registry_document;
mod routing;
pub mod schema;
pub mod server;
pub mod worker {
    pub use crate::pool::{
        run_worker as run_pool_worker, setup_worker as setup_pool_worker,
        start_worker as start_pool_worker, stop_worker as stop_pool_worker,
    };
    pub use crate::server::serve_embedded_with_management as serve_embedded;
}
pub mod setup;
pub mod telemetry;
#[cfg(feature = "master-tui")]
mod tui;
pub mod types;

pub use api::{AppState, create_router};
pub use config::{
    Modality, ModelConfig, ModelRegistry, ProviderType, RateLimitConfig, ServerConfig,
};
pub use proxy::ProxyService;
pub use types::{
    ApiError, ChatCompletionRequest, Choice, ChoiceDelta, HealthResponse, LivezResponse, ModelInfo,
    ModelsResponse, ReadyzResponse, SseResponse,
};

pub const CLI_LOGO: &str = "          .   .\n     . .         . .\n   .     o  o  o     .\n      o   o   o   o\n .  o   o       o   o  .\n.  o  o  O  O  O  o  o  .\n            *\n.  o  o  O  O  O  o  o  .\n .  o   o       o   o  .\n      o   o   o   o\n   .     o  o  o     .\n     . .         . .\n          .   .";
