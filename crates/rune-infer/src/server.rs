use std::future::Future;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use tokio::net::TcpListener;

use crate::api::{AppState, create_router};
use crate::config::ModelRegistry;
use crate::inference::AppState as InferenceAppState;

use std::path::{Path, PathBuf};

pub async fn bind(host: &str, port: u16) -> Result<TcpListener> {
    let addr = format!("{host}:{port}");
    TcpListener::bind(&addr).await.map_err(|e| match e.kind() {
        std::io::ErrorKind::AddrInUse => anyhow::anyhow!(
            "Cannot listen on {addr}: the port is already in use. \
             Stop the other process or choose another port with --port."
        ),
        std::io::ErrorKind::PermissionDenied => anyhow::anyhow!(
            "Cannot listen on {addr}: permission denied (ports below 1024 may need elevated rights)."
        ),
        _ => anyhow::Error::new(e).context(format!("Cannot listen on {addr}")),
    })
}

fn application(state: AppState) -> axum::Router {
    let pages = std::env::var_os(crate::web::UI_DIR_ENV)
        .filter(|folder| !folder.is_empty())
        .map(PathBuf::from);
    let interface = crate::web::router(state.clone(), pages);
    create_router(state)
        .layer(tower_http::trace::TraceLayer::new_for_http())
        .layer(tower::ServiceBuilder::new().layer(tower_http::cors::CorsLayer::permissive()))
        // Outside the permissive CORS layer above, because it trusts a cookie.
        .merge(interface)
}

pub async fn serve(
    config: ModelRegistry,
    listener: TcpListener,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> Result<()> {
    serve_with_paths(config, None, None, listener, shutdown).await
}

pub async fn serve_embedded_with_management(
    config: ModelRegistry,
    server_path: PathBuf,
    catalog_path: PathBuf,
    listener: TcpListener,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> Result<()> {
    let config = config.into_worker();
    let inference = Arc::new(InferenceAppState::new(&config));
    let reaper = spawn_idle_reaper(inference.clone(), config.server.idle_unload_seconds);
    let mut state = AppState::new(inference, config);
    state.management = Some(Arc::new(crate::api::management::CatalogStore::new(
        server_path.clone(),
        catalog_path,
    )));
    let registration =
        crate::routing::spawn_worker_registration(state.clone(), Some(&server_path))?;
    let app = application(state);
    let result = axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(crate::routing::drain_on_shutdown(shutdown, registration))
    .await
    .context("HTTP server error");
    if let Some(handle) = reaper {
        handle.abort();
    }
    result
}

pub async fn serve_with_paths(
    config: ModelRegistry,
    server_path: Option<PathBuf>,
    catalog_path: Option<PathBuf>,
    listener: TcpListener,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> Result<()> {
    let config = config.into_worker();
    let inference = Arc::new(InferenceAppState::new(&config));
    serve_with_inference(
        config,
        server_path,
        catalog_path,
        listener,
        shutdown,
        inference,
    )
    .await
}

pub async fn serve_with_inference(
    config: ModelRegistry,
    server_path: Option<PathBuf>,
    catalog_path: Option<PathBuf>,
    listener: TcpListener,
    shutdown: impl Future<Output = ()> + Send + 'static,
    inference: Arc<InferenceAppState>,
) -> Result<()> {
    let config = config.into_worker();
    let state = worker_state(
        config,
        inference,
        server_path.as_deref().zip(catalog_path.as_deref()),
    );
    serve_state(state, server_path, catalog_path, listener, shutdown).await
}

/// The state of a worker that manages the configuration files it was given.
pub(crate) fn worker_state(
    config: ModelRegistry,
    inference: Arc<InferenceAppState>,
    files: Option<(&Path, &Path)>,
) -> AppState {
    crate::engine_inventory::set_saved_engines_dir(config.server.engines_dir.as_deref());
    let mut state = AppState::new(inference, config);
    if let Some((server, catalog)) = files {
        state.management = Some(Arc::new(crate::api::management::CatalogStore::new(
            server.to_path_buf(),
            catalog.to_path_buf(),
        )));
    }
    state
}

pub(crate) async fn serve_state(
    state: AppState,
    server_path: Option<PathBuf>,
    catalog_path: Option<PathBuf>,
    listener: TcpListener,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> Result<()> {
    let reaper = spawn_idle_reaper(
        state.inference.clone(),
        state.config().server.idle_unload_seconds,
    );
    let registration =
        crate::routing::spawn_worker_registration(state.clone(), server_path.as_deref())?;
    let watcher = match (server_path, catalog_path) {
        (Some(srv), Some(cat)) => Some(spawn_config_watcher(state.clone(), srv, cat)),
        _ => None,
    };

    let app = application(state);

    let result = axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(crate::routing::drain_on_shutdown(shutdown, registration))
    .await
    .context("HTTP server error");
    if let Some(handle) = reaper {
        handle.abort();
    }
    if let Some(handle) = watcher {
        handle.abort();
    }
    result
}

fn get_file_mtime(path: &Path) -> Option<std::time::SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

fn get_max_mtime(srv: &Path, cat: &Path) -> Option<std::time::SystemTime> {
    match (get_file_mtime(srv), get_file_mtime(cat)) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

fn spawn_config_watcher(
    state: AppState,
    server_path: PathBuf,
    catalog_path: PathBuf,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_secs(
            crate::config::defaults().config_poll_seconds.get(),
        ));
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let mut last_mtime = get_max_mtime(&server_path, &catalog_path);

        loop {
            interval.tick().await;
            let current_mtime = get_max_mtime(&server_path, &catalog_path);
            if current_mtime.is_some() && current_mtime != last_mtime {
                last_mtime = current_mtime;
                match ModelRegistry::from_worker_files(&server_path, &catalog_path) {
                    Ok(new_config) => {
                        state.reload_catalog(new_config);
                        tracing::info!(
                            "Configuration hot-reloaded successfully from {} and {}",
                            server_path.display(),
                            catalog_path.display()
                        );
                    }
                    Err(err) => {
                        tracing::error!("Failed to reload configuration: {err:#}");
                    }
                }
            }
        }
    })
}

pub(crate) fn spawn_idle_reaper(
    inference: Arc<InferenceAppState>,
    idle_secs: u64,
) -> Option<tokio::task::JoinHandle<()>> {
    if idle_secs == 0 {
        return None;
    }
    let idle = Duration::from_secs(idle_secs);
    let tick = Duration::from_secs((idle_secs / 4).clamp(5, 30));
    Some(tokio::spawn(async move {
        let mut interval = tokio::time::interval(tick);
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            interval.tick().await;
            let state = inference.clone();
            if let Ok(unloaded) = tokio::task::spawn_blocking(move || state.evict_idle(idle)).await
            {
                for id in unloaded {
                    tracing::info!("Unloaded idle model '{id}' (no requests for {idle_secs}s)");
                }
            }
        }
    }))
}

#[cfg(test)]
mod management_tests {
    use super::*;

    #[tokio::test]
    async fn embedded_management_uses_ephemeral_server_credential() {
        let root = std::env::temp_dir().join(format!(
            "infer-embedded-management-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&root).unwrap();
        let server_path = root.join("server.json");
        let catalog_path = root.join("catalog.json");
        std::fs::write(&server_path, r#"{"schema_version":3,"server":{"host":"127.0.0.1","port":8080,"api_key":null,"max_loaded_models":1,"idle_unload_seconds":300}}"#).unwrap();
        std::fs::write(&catalog_path, r#"{"schema_version":3,"models":[]}"#).unwrap();
        let mut config = ModelRegistry::new();
        config.server.api_key = Some("ephemeral-key".into());
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let (stop, stopped) = tokio::sync::oneshot::channel();
        let task = tokio::spawn(serve_embedded_with_management(
            config,
            server_path.clone(),
            catalog_path.clone(),
            listener,
            async {
                let _ = stopped.await;
            },
        ));
        let url = format!("http://{address}/v1/management/catalog");
        let client = reqwest::Client::new();
        assert_eq!(
            client.get(&url).send().await.unwrap().status(),
            reqwest::StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            client
                .get(&url)
                .bearer_auth("ephemeral-key")
                .send()
                .await
                .unwrap()
                .status(),
            reqwest::StatusCode::OK
        );
        let _ = stop.send(());
        task.await.unwrap().unwrap();
        std::fs::remove_file(server_path).unwrap();
        std::fs::remove_file(catalog_path).unwrap();
        std::fs::remove_dir(root).unwrap();
    }
}
