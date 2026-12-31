#![allow(clippy::too_many_arguments, clippy::collapsible_if)]

use anyhow::{Context, Result};
use clap::{CommandFactory, Parser, Subcommand};

use rune_infer::config::{ListenAddress, ModelRegistry};
use rune_infer::home::Workspace;

mod self_update;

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

    /// Configuration directory, server.json or catalog.json (overrides RUNE_HOME)
    #[arg(short, long, global = true)]
    config: Option<String>,

    /// Directory for managed engine binaries (default: bin/ next to the resolved config; also RUNE_ENGINES_DIR)
    #[arg(long, global = true, value_name = "PATH")]
    engines_dir: Option<std::path::PathBuf>,

    /// Use a local v2 engine registry for engine install/update instead of the published one (also RUNE_ENGINE_REGISTRY)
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

    /// Allow binding to a non-localhost address without an API key (INSECURE)
    #[arg(long, global = true)]
    insecure_no_auth: bool,
}

#[derive(Subcommand, Debug)]
enum Command {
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
    Serve,
    /// Initialize the native worker configuration
    Setup,
    /// Save the master this worker connects to (the key is read from RUNE_WORKER_KEY)
    WorkerSetup {
        /// Address of the master, such as https://master.example.com
        #[arg(long)]
        master: Option<String>,
        /// Start this worker automatically at the next user sign-in
        #[arg(long)]
        start_at_sign_in: bool,
    },
    /// Run the worker in this terminal until paused
    WorkerRun,
    /// Start or resume the worker in the background
    WorkerStart {
        #[arg(long, hide = true)]
        sign_in: bool,
    },
    /// Stop the background worker and pause future starts
    WorkerStop,
    /// Download a reviewed model from the registry (omit the id to list them)
    Download {
        /// Registry model id, e.g. wan2.2-ti2v-5b
        id: Option<String>,
        /// Install a verified local ONNX export and UV asset from this folder.
        #[arg(long, requires = "id")]
        from_folder: Option<std::path::PathBuf>,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    if let Some(done) = rune_infer::worker::run_helper() {
        return done;
    }
    let args = Args::parse();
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

    if let Some(Command::WorkerSetup {
        master,
        start_at_sign_in,
    }) = &args.command
    {
        rune_infer::worker::initialize(&ws)?;
        return rune_infer::worker::setup_worker(&ws, master.as_deref(), *start_at_sign_in);
    }
    if let Some(Command::WorkerStart { sign_in }) = &args.command {
        return rune_infer::worker::start_worker(&ws, *sign_in);
    }
    if matches!(&args.command, Some(Command::WorkerStop)) {
        return rune_infer::worker::stop_worker(&ws.root);
    }
    if matches!(&args.command, Some(Command::WorkerRun)) && rune_infer::worker::paused(&ws.root)? {
        return Ok(());
    }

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

    if matches!(args.command, Some(Command::Setup)) {
        rune_infer::worker::initialize(&ws)?;
        println!(
            "Worker configuration is ready at {}",
            ws.server_path.display()
        );
        return Ok(());
    }
    if !ws.config_exists() {
        anyhow::bail!("No worker configuration. Run rune-infer-worker setup first.");
    }

    rune_infer::worker::init_logging()?;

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

    let auth_enabled = config.server.effective_api_key().is_some();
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
                   1. Bind to localhost: set server.host or RUNE_WORKER_HOST to \"127.0.0.1\" (or pass --host 127.0.0.1)\n\
                   2. Set an API key: set server.api_key (e.g. \"{{{{RUNE_API_KEY}}}}\") or RUNE_WORKER_KEY or RUNE_API_KEY in .env\n\
                   3. Explicitly override (UNSAFE): pass --insecure-no-auth"
            );
        }
        tracing::warn!(
            "Listening on {addr} with NO API key (--insecure-no-auth active) — anyone on the network can use your models."
        );
    }
    tracing::info!("Server listening on {addr}");
    let inference_state = std::sync::Arc::new(rune_infer::inference::AppState::new(&config));
    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
    let server = tokio::spawn(rune_infer::server::serve_with_inference(
        config,
        Some(ws.server_path.clone()),
        Some(ws.catalog_path.clone()),
        listener,
        async {
            let _ = stop_rx.await;
        },
        inference_state.clone(),
    ));

    let mut server = server;
    let background = matches!(args.command, Some(Command::WorkerRun));
    let paused = async {
        match background {
            true => rune_infer::worker::until_paused(&ws.root).await,
            false => std::future::pending().await,
        }
    };
    tokio::select! {
        _ = async { tokio::select! { _ = wait_for_shutdown_signal() => {}, _ = paused => {} } } => {
            tracing::info!("Graceful shutdown initiated...");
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

    let address = ListenAddress::listen(args.host.as_deref(), args.port, &config.server)?;
    let listener = rune_infer::server::bind(&address.host, address.port).await?;
    Ok((
        config,
        listener,
        format!("{}:{}", address.host, address.port),
    ))
}

#[cfg(test)]
mod cli_tests {
    use super::*;
    #[test]
    fn serve_accepts_global_server_options() {
        let args = Args::try_parse_from(["rune-infer-worker", "serve", "--port", "8089"]).unwrap();
        assert!(matches!(args.command, Some(Command::Serve)));
        assert_eq!(args.port, Some(8089));
        let args = Args::try_parse_from(["rune-infer-worker", "--port", "8089", "serve"]).unwrap();
        assert!(matches!(args.command, Some(Command::Serve)));
    }
}
