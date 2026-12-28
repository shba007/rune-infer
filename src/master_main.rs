use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use rune_infer::ModelRegistry;
use rune_infer::config::Role;

#[derive(Parser)]
#[command(
    name = "rune-infer-master",
    version,
    about = "Rune Infer master for routing to cloud providers and registered workers"
)]
struct Args {
    #[command(subcommand)]
    command: Option<Command>,
    #[arg(short, long, global = true)]
    config: Option<PathBuf>,
    #[arg(long, global = true)]
    host: Option<String>,
    #[arg(short, long, global = true)]
    port: Option<u16>,
    #[arg(long, global = true, hide = true)]
    headless: bool,
}

#[derive(Subcommand)]
enum Command {
    /// Start the gateway and serve the master web dashboard.
    Serve,
    /// Initialize the native master configuration.
    Setup,
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    let workspace = rune_infer::home::Workspace::resolve_master(
        args.config.as_deref().and_then(std::path::Path::to_str),
    )?;
    let _ = dotenvy::from_path(workspace.env_file());
    if matches!(args.command, Some(Command::Setup))
        || (args.config.is_none() && !workspace.config_exists())
    {
        let address = Role::Master.setup_address()?;
        workspace.initialize_config(rune_infer::ServerConfig {
            host: address.host,
            port: address.port,
            api_key: std::env::var_os("RUNE_API_KEY")
                .is_none()
                .then(rune_infer::setup::generate_api_key),
            ..Default::default()
        })?;
        if matches!(args.command, Some(Command::Setup)) {
            println!(
                "Master configuration is ready at {}",
                workspace.server_path.display()
            );
            return Ok(());
        }
    }

    let registry =
        ModelRegistry::from_master_files(&workspace.server_path, &workspace.catalog_path)
            .context("Could not load master configuration")?;
    let address = Role::Master.listen_address(args.host.as_deref(), args.port, &registry.server)?;
    let listener = rune_infer::server::bind(&address.host, address.port).await?;
    {
        use tracing_subscriber::{EnvFilter, prelude::*};
        // Dependencies report only warnings and errors, or connection chatter
        // pushes real problems out of the dashboard log. RUST_LOG overrides.
        let filter = EnvFilter::try_from_default_env()
            .unwrap_or_else(|_| EnvFilter::new("warn,rune_infer=info,audit=info"));
        tracing_subscriber::registry()
            .with(filter)
            .with(tracing_subscriber::fmt::layer())
            .with(rune_infer::master::web::DashboardLogLayer)
            .init();
    }
    let bound = listener.local_addr()?;
    if !args.headless {
        use std::io::IsTerminal;
        if std::io::stdout().is_terminal() {
            println!("Rune Infer master dashboard available at http://{bound}/");
        }
    }
    tracing::info!(address = %bound, dashboard = %format!("http://{bound}/"), "Rune Infer master listening");
    rune_infer::master::serve(registry, listener, async {
        let _ = tokio::signal::ctrl_c().await;
    })
    .await
}
