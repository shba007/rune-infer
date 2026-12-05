#![allow(clippy::too_many_arguments, clippy::collapsible_if)]

use anyhow::{Context, Result};
use clap::{CommandFactory, Parser, Subcommand};

use rune_infer::config::ModelRegistry;
use rune_infer::home::Workspace;

use tracing_subscriber::filter::{EnvFilter, filter_fn};
use tracing_subscriber::fmt;
use tracing_subscriber::prelude::*;

mod self_update;
mod tunnel;

#[derive(Parser, Debug)]
#[command(name = "rune-infer-worker")]
#[command(author = "Rune Infer Team")]
#[command(before_help = rune_infer::CLI_LOGO)]
#[command(version = env!("CARGO_PKG_VERSION"))]
#[command(about = "A standalone worker for local model inference")]
#[command(after_help = "Data lives in ~/.rune/infer (override with RUNE_HOME). \
Precedence: --config, RUNE_HOME, local ./config (development checkouts), default home.")]
struct Args {
    #[command(subcommand)]
    command: Option<Command>,

    /// Configuration directory, server.json, catalog.json or legacy models.json (overrides RUNE_HOME)
    #[arg(short, long, global = true)]
    config: Option<String>,

    /// Directory for managed engine binaries (default: bin/ next to the resolved config; also RUNE_ENGINES_DIR)
    #[arg(long, global = true, value_name = "PATH")]
    engines_dir: Option<std::path::PathBuf>,

    /// Use a local engines.json for engine install/update instead of the published one (also RUNE_ENGINE_REGISTRY)
    #[arg(long, global = true, value_name = "PATH")]
    engine_registry: Option<std::path::PathBuf>,

    #[arg(long, global = true)]
    host: Option<String>,

    #[arg(short, long, global = true)]
    port: Option<u16>,

    /// Max models kept loaded at once, 0 = unlimited [default: from config]
    #[arg(long, global = true)]
    max_loaded_models: Option<usize>,

    /// Unload a model after this many idle seconds, 0 = never [default: from config]
    #[arg(long, global = true)]
    idle_timeout: Option<u64>,

    #[arg(long, global = true, hide = true)]
    headless: bool,

    /// Allow binding to a non-localhost address without an API key (INSECURE)
    #[arg(long, global = true)]
    insecure_no_auth: bool,
}

#[derive(Subcommand, Debug)]
enum Command {
    #[command(hide = true)]
    WorkerContract,
    #[command(hide = true)]
    OnnxWorker {
        #[arg(long)]
        runtime: std::path::PathBuf,
        #[arg(long)]
        model: std::path::PathBuf,
        #[arg(long)]
        cpu: bool,
        /// `WIDTHxHEIGHT` of a catalog-declared model (recipe worker).
        #[arg(long)]
        recipe_size: Option<String>,
        #[arg(long, default_value_t = 3)]
        recipe_channels: usize,
    },
    #[command(hide = true)]
    LitertWorker {
        #[arg(long)]
        runtime: std::path::PathBuf,
        #[arg(long)]
        model: std::path::PathBuf,
    },
    #[command(hide = true)]
    LitertGpuWorker {
        #[arg(long)]
        runtime: std::path::PathBuf,
        #[arg(long)]
        model: std::path::PathBuf,
    },
    /// Export a GNM Head v3.0 bind-pose mesh to Wavefront OBJ
    GnmHead {
        /// Path to Google's gnm_head.npz
        #[arg(long)]
        model: std::path::PathBuf,
        /// JSON file with optional identity and expression coefficient arrays
        #[arg(long)]
        parameters: Option<std::path::PathBuf>,
        /// Path for the new OBJ file
        #[arg(long)]
        output: std::path::PathBuf,
    },
    /// Update this executable from a verified release archive
    SelfUpdate {
        /// Check for an update without replacing the executable
        #[arg(long)]
        check: bool,
        /// Install a specific stable version (default: latest, or RUNE_VERSION)
        #[arg(long)]
        version: Option<String>,
    },
    /// Start the local worker server
    Serve {
        /// Start a temporary Cloudflare Quick Tunnel using cloudflared on PATH (requires an API key, no SSE)
        #[arg(long)]
        tunnel: bool,
    },
    /// Initialize the native worker configuration
    Setup,
    /// Download a reviewed model from the registry (omit the id to list them)
    Download {
        /// Registry model id, e.g. wan2.2-ti2v-5b
        id: Option<String>,
        /// Install a verified local ONNX export and UV asset from this folder.
        #[arg(long, requires = "id")]
        from_folder: Option<std::path::PathBuf>,
    },
    /// Upgrade a schema 1 models.json to the current schema (keeps a .v1.bak backup)
    Migrate {
        /// Show what would change without writing anything
        #[arg(long, global = true)]
        dry_run: bool,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    if matches!(&args.command, Some(Command::WorkerContract)) {
        println!("{}", rune_infer::embedding::WORKER_CONTRACT);
        return Ok(());
    }
    if let Some(Command::OnnxWorker {
        runtime,
        model,
        cpu,
        recipe_size,
        recipe_channels,
    }) = &args.command
    {
        return match recipe_size {
            Some(size) => {
                let (width, height) = size
                    .split_once('x')
                    .and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)))
                    .context("--recipe-size must look like 112x112")?;
                rune_infer::inference::engines::onnx::recipe_worker(
                    runtime,
                    model,
                    *cpu,
                    width,
                    height,
                    *recipe_channels,
                )
            }
            None => rune_infer::inference::engines::onnx::worker(runtime, model, *cpu),
        };
    }
    if let Some(Command::LitertWorker { runtime, model }) = &args.command {
        return rune_infer::inference::engines::litert::native::run(runtime, model);
    }
    if let Some(Command::LitertGpuWorker { runtime, model }) = &args.command {
        return rune_infer::inference::engines::litert::native_gpu::run(runtime, model);
    }
    if let Some(Command::GnmHead {
        model,
        parameters,
        output,
    }) = &args.command
    {
        return rune_infer::inference::engines::gnm::export(model, parameters.as_deref(), output);
    }
    if args.command.is_none() {
        Args::command().print_help()?;
        println!();
        return Ok(());
    }
    if let Some(Command::SelfUpdate { check, version }) = &args.command {
        return self_update::run(*check, version.as_deref()).await;
    }
    let ws =
        Workspace::resolve(args.config.as_deref()).context("Cannot determine working folder")?;
    rune_infer::set_default_engines_dir(&ws.root);
    if let Some(dir) = &args.engines_dir {
        rune_infer::set_engines_dir(dir).context("Cannot resolve the engines directory")?;
    }
    if let Some(path) = &args.engine_registry {
        rune_infer::set_engine_registry(path).context("Cannot resolve the engine registry")?;
    }

    if let Some(Command::Migrate { dry_run }) = &args.command {
        return rune_infer::migrate::run(&ws.legacy_config_path, *dry_run);
    }

    let import_folder = match &args.command {
        Some(Command::Download {
            from_folder: Some(path),
            ..
        }) => Some(
            std::fs::canonicalize(path).context("Cannot resolve the local model bundle folder")?,
        ),
        _ => None,
    };
    ws.enter()
        .with_context(|| format!("Cannot use folder {}", ws.root.display()))?;
    let env_result = dotenvy::from_path(ws.env_file()).map(|_| ws.env_file());

    if let Some(Command::Download { id, .. }) = &args.command {
        let (root, server, catalog, id) = (
            ws.root.clone(),
            ws.server_path.clone(),
            ws.catalog_path.clone(),
            id.clone(),
        );
        return tokio::task::spawn_blocking(move || {
            rune_infer::model_registry::download_from_folder_for_cli(
                &root,
                &server,
                &catalog,
                id.as_deref(),
                import_folder.as_deref(),
            )
        })
        .await?;
    }

    if !ws.config_exists()
        && ws.legacy_config_exists()
        && matches!(args.command, Some(Command::Setup))
    {
        println!(
            "Legacy worker configuration preserved. Run rune-infer-worker migrate to upgrade {}.",
            ws.legacy_config_path.display()
        );
        return Ok(());
    }
    if !ws.config_exists() && ws.legacy_config_exists() {
        anyhow::bail!(
            "Found legacy configuration at {}.\n\
             Schema 3 splits configuration into server.json and catalog.json.\n\
             Run `rune-infer-worker migrate` to automatically upgrade your configuration.",
            ws.legacy_config_path.display()
        );
    }

    if matches!(args.command, Some(Command::Setup)) {
        ws.initialize_config(rune_infer::ServerConfig {
            host: "127.0.0.1".into(),
            api_key: std::env::var_os("RUNE_API_KEY")
                .is_none()
                .then(rune_infer::setup::generate_api_key),
            ..Default::default()
        })?;
        println!(
            "Worker configuration is ready at {}",
            ws.server_path.display()
        );
        return Ok(());
    }
    if !ws.config_exists() {
        anyhow::bail!("No worker configuration. Run rune-infer-worker setup first.");
    }

    std::fs::create_dir_all("logs").context("Failed to create 'logs' directory")?;
    let file_appender = tracing_appender::rolling::never("logs", "rune-infer.log");
    rune_infer::telemetry::payload::init("logs/rune-infer-requests.log")
        .context("Failed to create request/response payload log")?;

    let env_filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| {
        EnvFilter::new(
            "rune_infer=info,audit=info,llama_server=info,nemo_speech=info,tower_http=info",
        )
    });

    let file_layer = fmt::layer()
        .with_writer(file_appender)
        .with_ansi(false)
        .with_target(true);

    let stdout_layer = fmt::layer()
        .with_writer(std::io::stdout)
        .with_ansi(true)
        .with_filter(filter_fn(|meta| meta.target() != "llama_server"));

    tracing_subscriber::registry()
        .with(env_filter)
        .with(file_layer)
        .with(stdout_layer)
        .init();

    tracing::info!("Starting Rune Infer v{}...", env!("CARGO_PKG_VERSION"));
    tracing::info!("Working folder: {}", ws.root.display());
    rune_infer::inference::process::cleanup_orphaned_pids();

    match env_result {
        Ok(path) => tracing::info!(
            "✓ Loaded environment configurations from {}",
            path.display()
        ),
        Err(e) if e.not_found() => {
            tracing::info!("No .env file; using system environment variables")
        }
        Err(e) => {
            tracing::warn!("Failed to load .env file: {e}; continuing with system environment")
        }
    }

    run(args, ws).await
}

async fn run(args: Args, ws: Workspace) -> Result<()> {
    let (config, listener, addr) = prepare(&args, &ws).await?;

    let tunnel_requested = matches!(args.command, Some(Command::Serve { tunnel: true }));
    let auth_enabled = config.server.effective_api_key().is_some();
    if tunnel_requested && !auth_enabled {
        anyhow::bail!(
            "--tunnel requires an API key. Set RUNE_API_KEY or configure server.api_key."
        );
    }
    let host = addr.rsplit_once(':').map(|(h, _)| h).unwrap_or("");
    let exposed = !matches!(host, "127.0.0.1" | "localhost" | "::1" | "[::1]");

    if exposed && !auth_enabled {
        let allow_insecure = args.insecure_no_auth
            || std::env::var("RUNE_INSECURE_NO_AUTH")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false);

        if !allow_insecure {
            anyhow::bail!(
                "SECURITY ERROR: Server is configured to listen on '{addr}' without an API key.\n\
                 Anyone on your network or internet can access your models and resources.\n\
                 To fix:\n\
                   1. Bind to localhost: set server.host to \"127.0.0.1\" (or pass --host 127.0.0.1)\n\
                   2. Set an API key: set server.api_key (e.g. \"{{{{RUNE_API_KEY}}}}\") or RUNE_API_KEY in .env\n\
                   3. Explicitly override (UNSAFE): pass --insecure-no-auth"
            );
        }
        tracing::warn!(
            "Listening on {addr} with NO API key (--insecure-no-auth active) — anyone on the network can use your models."
        );
    }
    tracing::info!("Server listening on {addr}");
    let mut tunnel = if tunnel_requested {
        match listener
            .local_addr()
            .context("Cannot resolve the bound tunnel origin")
            .and_then(|address| tunnel::QuickTunnel::start(address, None))
        {
            Ok(tunnel) => Some(tunnel),
            Err(error) => {
                return Err(error);
            }
        }
    } else {
        None
    };

    let inference_state = std::sync::Arc::new(rune_infer::inference::AppState::new(&config));
    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
    let server = tokio::spawn(rune_infer::server::serve_with_inference_and_auth(
        config,
        Some(ws.server_path.clone()),
        Some(ws.catalog_path.clone()),
        listener,
        async {
            let _ = stop_rx.await;
        },
        inference_state.clone(),
        tunnel_requested,
    ));

    let mut server = server;
    tokio::select! {
        _ = wait_for_shutdown_signal() => {
            tracing::info!("Graceful shutdown initiated...");
            drop(tunnel.take());
            let _ = stop_tx.send(());
            shutdown(server).await;
        }
        res = &mut server => {
            res.context("server task panicked")??;
        }
    }
    tracing::info!("Server stopped");
    Ok(())
}

async fn wait_for_shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        let mut sigterm = signal(SignalKind::terminate()).ok();
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                tracing::info!("Received SIGINT (Ctrl-C) shutdown signal");
            }
            _ = async {
                if let Some(ref mut s) = sigterm {
                    s.recv().await;
                } else {
                    std::future::pending::<()>().await;
                }
            } => {
                tracing::info!("Received SIGTERM shutdown signal");
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
        tracing::info!("Received Ctrl-C shutdown signal");
    }
}

async fn shutdown(server: tokio::task::JoinHandle<Result<()>>) {
    let _ = tokio::time::timeout(std::time::Duration::from_secs(10), server).await;
    rune_infer::inference::process::cleanup_orphaned_pids();
}

async fn prepare(
    args: &Args,
    ws: &Workspace,
) -> Result<(ModelRegistry, tokio::net::TcpListener, String)> {
    let mut config = ModelRegistry::from_worker_files(&ws.server_path, &ws.catalog_path)
        .with_context(|| {
            format!(
                "Failed to load config from {} and {}",
                ws.server_path.display(),
                ws.catalog_path.display()
            )
        })?;
    if let Some(n) = args.max_loaded_models {
        config.server.max_loaded_models = n;
    }
    if let Some(secs) = args.idle_timeout {
        config.server.idle_unload_seconds = secs;
    }

    let host = args
        .host
        .clone()
        .unwrap_or_else(|| config.server.host.clone());
    let port = args.port.unwrap_or(config.server.port);
    let listener = rune_infer::server::bind(&host, port).await?;
    Ok((config, listener, format!("{host}:{port}")))
}

#[cfg(test)]
mod cli_tests {
    use super::*;
    #[test]
    fn tunnel_is_opt_in_and_scoped_to_serve() {
        let args = Args::try_parse_from(["rune-infer-worker", "serve", "--tunnel"]).unwrap();
        assert!(matches!(
            args.command,
            Some(Command::Serve { tunnel: true })
        ));
        let args = Args::try_parse_from(["rune-infer-worker", "serve"]).unwrap();
        assert!(matches!(
            args.command,
            Some(Command::Serve { tunnel: false })
        ));
        assert!(Args::try_parse_from(["rune-infer-worker", "setup", "--tunnel"]).is_err());
    }

    #[test]
    fn serve_accepts_global_server_options() {
        let args =
            Args::try_parse_from(["rune-infer-worker", "serve", "--headless", "--port", "8089"])
                .unwrap();
        assert!(matches!(args.command, Some(Command::Serve { .. })));
        assert!(args.headless);
        assert_eq!(args.port, Some(8089));
        let args = Args::try_parse_from(["rune-infer-worker", "--headless", "serve"]).unwrap();
        assert!(matches!(args.command, Some(Command::Serve { .. })));
        assert!(args.headless);
    }
}
