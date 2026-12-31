//! What a program that runs the worker needs, whether it is the container's `serve` or the desktop app.
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use axum::Router;
use axum::body::Body;
use axum::http::{Method, Request, header};
use clap::{Parser, Subcommand};
use tokio::sync::{Mutex, oneshot};
use tokio::task::JoinHandle;
use tower::ServiceExt;
use tracing_subscriber::filter::{EnvFilter, filter_fn};
use tracing_subscriber::fmt;
use tracing_subscriber::prelude::*;

use crate::api::AppState;
use crate::config::{ListenAddress, ModelRegistry};
use crate::home::Workspace;

#[derive(Parser)]
struct Helper {
    #[command(subcommand)]
    command: HelperCommand,
}

#[derive(Subcommand)]
enum HelperCommand {
    WorkerContract,
    OnnxWorker {
        #[arg(long)]
        runtime: PathBuf,
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        cpu: bool,
        /// `WIDTHxHEIGHT` of a catalog-declared model (recipe worker).
        #[arg(long)]
        recipe_size: Option<String>,
        #[arg(long, default_value_t = 3)]
        recipe_channels: usize,
    },
    LitertWorker {
        #[arg(long)]
        runtime: PathBuf,
        #[arg(long)]
        model: PathBuf,
    },
    LitertGpuWorker {
        #[arg(long)]
        runtime: PathBuf,
        #[arg(long)]
        model: PathBuf,
    },
}

/// ONNX and LiteRT models run in a second copy of the program. Call this before anything else,
/// and return what it returns when this process is such a copy.
pub fn run_helper() -> Option<Result<()>> {
    let first = std::env::args().nth(1)?;
    [
        "worker-contract",
        "onnx-worker",
        "litert-worker",
        "litert-gpu-worker",
    ]
    .contains(&first.as_str())
    .then(|| help(Helper::try_parse()?.command))
}

fn help(command: HelperCommand) -> Result<()> {
    use crate::inference::engines::{litert, onnx};
    match command {
        HelperCommand::WorkerContract => {
            println!("{}", crate::embedding::WORKER_CONTRACT);
            Ok(())
        }
        HelperCommand::OnnxWorker {
            runtime,
            model,
            cpu,
            recipe_size,
            recipe_channels,
        } => match recipe_size {
            Some(size) => {
                let (width, height) = size
                    .split_once('x')
                    .and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)))
                    .context("--recipe-size must look like 112x112")?;
                onnx::recipe_worker(&runtime, &model, cpu, width, height, recipe_channels)
            }
            None => onnx::worker(&runtime, &model, cpu),
        },
        HelperCommand::LitertWorker { runtime, model } => litert::native::run(&runtime, &model),
        HelperCommand::LitertGpuWorker { runtime, model } => {
            litert::native_gpu::run(&runtime, &model)
        }
    }
}

/// Writes the default configuration, unless there already is one.
pub fn initialize(workspace: &Workspace) -> Result<()> {
    let address = ListenAddress::setup()?;
    workspace.initialize_config(crate::ServerConfig {
        host: address.host,
        port: address.port,
        api_key: ["RUNE_API_KEY", crate::routing::WORKER_KEY]
            .iter()
            .all(|name| std::env::var_os(name).is_none())
            .then(crate::setup::generate_api_key),
        ..Default::default()
    })
}

/// Sends what happens to the terminal, `logs/rune-infer.log` and the Logs page.
/// The current folder must be the worker's home.
pub fn init_logging() -> Result<()> {
    std::fs::create_dir_all("logs").context("Failed to create 'logs' directory")?;
    let file = tracing_appender::rolling::never("logs", "rune-infer.log");
    crate::telemetry::payload::activity_file("logs/rune-infer.log");
    crate::telemetry::payload::init("logs/rune-infer-requests.log")
        .context("Failed to create request/response payload log")?;
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| {
        EnvFilter::new(
            "rune_infer=info,audit=info,llama_server=info,nemo_speech=info,tower_http=info",
        )
    });
    tracing_subscriber::registry()
        .with(filter)
        .with(
            fmt::layer()
                .with_writer(file)
                .with_ansi(false)
                .with_target(true),
        )
        .with(
            fmt::layer()
                .with_writer(std::io::stdout)
                .with_ansi(true)
                .with_filter(filter_fn(|meta| meta.target() != "llama_server")),
        )
        .with(crate::web::LogLayer)
        .init();
    Ok(())
}

struct Running {
    stop: oneshot::Sender<()>,
    server: JoinHandle<Result<()>>,
}

/// The worker inside the desktop app: it serves other programs on its port and answers the
/// app's own pages directly, so that no key ever reaches them.
pub struct Desktop {
    state: AppState,
    pages: Router,
    workspace: Workspace,
    running: Mutex<Option<Running>>,
    replaced_sign_in: bool,
}

impl Desktop {
    /// Prepares the worker in its home folder. It does not listen before [`Desktop::resume`].
    pub fn open() -> Result<Self> {
        let workspace = Workspace::resolve(None).context("Cannot determine working folder")?;
        crate::set_default_engines_dir(&workspace.root);
        workspace
            .enter()
            .with_context(|| format!("Cannot use folder {}", workspace.root.display()))?;
        // The app writes this file, so it wins over what a restart inherited.
        let env = dotenvy::from_path_override(workspace.env_file());
        initialize(&workspace)?;
        init_logging()?;
        if let Err(error) = env
            && !error.not_found()
        {
            tracing::warn!("Failed to load .env file: {error}");
        }
        let replaced_sign_in = crate::background::retire_sign_in(&workspace)
            .inspect_err(|error| tracing::warn!("{error:#}"))
            .unwrap_or(false);
        crate::inference::process::cleanup_orphaned_pids();
        let config =
            ModelRegistry::from_worker_files(&workspace.server_path, &workspace.catalog_path)?;
        let inference = Arc::new(crate::inference::AppState::new(&config));
        let state = crate::server::worker_state(
            config,
            inference,
            Some((&workspace.server_path, &workspace.catalog_path)),
        );
        let mut own = state.clone();
        own.own_pages = true;
        let pages = Router::new().nest("/v1", crate::api::interface_routes(own));
        Ok(Self {
            state,
            pages,
            workspace,
            running: Mutex::new(None),
            replaced_sign_in,
        })
    }

    /// Whether this start took over from a command-line worker that started at sign-in, so the
    /// app has to start at sign-in in its place.
    pub fn replaced_sign_in(&self) -> bool {
        self.replaced_sign_in
    }

    pub fn home(&self) -> &std::path::Path {
        &self.workspace.root
    }

    /// The master this worker connects to.
    pub fn master(&self) -> Option<String> {
        std::env::var("RUNE_MASTER_URL")
            .ok()
            .filter(|url| !url.trim().is_empty())
    }

    /// Saves the master to connect to with its worker key, or forgets it when the address
    /// is empty. The change applies when the app starts again.
    pub fn connect(&self, master: &str, key: &str) -> Result<()> {
        let (master, key) = if master.trim().is_empty() {
            (String::new(), String::new())
        } else {
            let master = crate::routing::endpoint(master.trim())?.to_string();
            anyhow::ensure!(!key.trim().is_empty(), "Give the master's worker key");
            (master, key.trim().to_owned())
        };
        crate::setup::merge_env_file(
            &self.workspace.env_file(),
            &[
                ("RUNE_MASTER_URL".to_string(), master),
                (crate::routing::WORKER_KEY.to_string(), key),
            ],
        )?;
        Ok(())
    }

    /// The address other programs on this computer use.
    pub fn address(&self) -> Result<ListenAddress> {
        ListenAddress::listen(None, None, &self.state.config().server)
    }

    /// Whether the owner paused the worker, which lasts until they resume it.
    pub fn paused(&self) -> bool {
        crate::background::paused(&self.workspace.root).unwrap_or(false)
    }

    pub async fn serving(&self) -> bool {
        self.running
            .lock()
            .await
            .as_ref()
            .is_some_and(|running| !running.server.is_finished())
    }

    /// Starts listening, and forgets an earlier pause.
    pub async fn resume(&self) -> Result<()> {
        crate::background::clear_pause(&self.workspace.root)?;
        let mut running = self.running.lock().await;
        if running
            .as_ref()
            .is_some_and(|running| !running.server.is_finished())
        {
            return Ok(());
        }
        let address = self.address()?;
        let exposed = !matches!(address.host.as_str(), "127.0.0.1" | "localhost" | "::1");
        anyhow::ensure!(
            !exposed || self.state.config().server.effective_api_key().is_some(),
            "Set an API key before listening beyond this computer"
        );
        let listener = crate::server::bind(&address.host, address.port).await?;
        let (stop, stopped) = oneshot::channel::<()>();
        let server = tokio::spawn(crate::server::serve_state(
            self.state.clone(),
            Some(self.workspace.server_path.clone()),
            Some(self.workspace.catalog_path.clone()),
            listener,
            async {
                let _ = stopped.await;
            },
        ));
        // A server that cannot start, such as with an unusable master, fails at once. Say why.
        tokio::time::sleep(Duration::from_millis(500)).await;
        if server.is_finished() {
            server.await??;
            anyhow::bail!("The server stopped as soon as it started");
        }
        tracing::info!("Server listening on {}:{}", address.host, address.port);
        *running = Some(Running { stop, server });
        Ok(())
    }

    /// Stops listening and unloads the models. The pages keep working.
    pub async fn shut_down(&self) {
        if let Some(Running { stop, server }) = self.running.lock().await.take() {
            let _ = stop.send(());
            let _ = tokio::time::timeout(Duration::from_secs(10), server).await;
        }
        if let Ok(mut registry) = self.state.inference.registry.lock() {
            registry.evict_idle(Duration::ZERO);
        }
        crate::inference::process::cleanup_orphaned_pids();
    }

    /// [`Desktop::shut_down`], remembered across restarts.
    pub async fn pause(&self) -> Result<()> {
        crate::background::stop_worker(&self.workspace.root)?;
        self.shut_down().await;
        Ok(())
    }

    /// A call of the app's own pages: the model list and what manages this worker.
    pub async fn call(
        &self,
        method: &str,
        path: &str,
        body: Option<String>,
    ) -> Result<(u16, String)> {
        let mut request = Request::builder()
            .method(Method::from_bytes(method.as_bytes())?)
            .uri(path);
        if body.is_some() {
            request = request.header(header::CONTENT_TYPE, "application/json");
        }
        let request = request.body(body.map_or_else(Body::empty, Body::from))?;
        let response = self.pages.clone().oneshot(request).await?;
        let status = response.status().as_u16();
        let bytes = axum::body::to_bytes(response.into_body(), 32 * 1024 * 1024).await?;
        Ok((status, String::from_utf8_lossy(&bytes).into_owned()))
    }
}
