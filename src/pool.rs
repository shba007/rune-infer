use crate::types::EmbeddingResponse;
use anyhow::{Context, Result, ensure};
use axum::{Json, extract::State, response::IntoResponse};
use serde::{Deserialize, Serialize};
use std::{fs::OpenOptions, path::Path, sync::Arc, time::Duration};

mod startup;
pub use startup::{start_worker, stop_worker};

pub(crate) const PATH: &str = "/v1/pool";
pub(crate) const MAX_TEXT_BYTES: usize = 8192;
pub(crate) const MAX_DIMENSIONS: usize = 4096;
#[cfg(feature = "master")]
pub(crate) const MAX_ATTEMPTS: u32 = 3;
#[cfg(feature = "master")]
pub(crate) const VALID_LEASE: Duration = Duration::from_secs(120);
const POLL_INTERVAL: Duration = Duration::from_secs(3);

struct IdleReaper(tokio::task::JoinHandle<()>);

impl Drop for IdleReaper {
    fn drop(&mut self) {
        self.0.abort();
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct JobInput {
    pub(crate) model: String,
    pub(crate) text: String,
    pub(crate) shareable: bool,
}

impl JobInput {
    pub(crate) fn valid(&self) -> bool {
        self.shareable
            && !self.text.trim().is_empty()
            && self.text.len() <= MAX_TEXT_BYTES
            && !self.model.is_empty()
            && self.model.len() <= 160
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Enrollment {
    pub(crate) invite: String,
    pub(crate) device_key: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Claim {
    pub(crate) model: String,
}

#[derive(Serialize, Deserialize)]
pub(crate) struct Assignment {
    pub(crate) id: String,
    pub(crate) lease: String,
    pub(crate) input: JobInput,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Completion {
    pub(crate) lease: String,
    pub(crate) embedding: Vec<f32>,
}

pub(crate) fn secret_file(path: &Path) -> std::io::Result<std::fs::File> {
    let mut config = OpenOptions::new();
    config.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        config.mode(0o600);
    }
    config.open(path)
}

#[derive(Serialize, Deserialize)]
struct Device {
    master: String,
    key: String,
}

#[derive(Serialize, Deserialize, PartialEq, Eq)]
struct Profile {
    master: String,
    model: String,
}

fn profile_path(root: &Path) -> std::path::PathBuf {
    root.join("pool-profile.json")
}

fn pool_master(master: &str) -> Result<reqwest::Url> {
    let master = crate::routing::endpoint(master)?;
    ensure!(
        master.scheme() == "https" || matches!(master.host_str(), Some("127.0.0.1" | "[::1]")),
        "The pool master must use HTTPS for remote workers"
    );
    Ok(master)
}

fn pool_model(config: &crate::ModelRegistry, model: &str) -> Result<()> {
    let selected = config
        .models
        .iter()
        .find(|entry| entry.id == model && entry.is_local())
        .context("The pool model is not configured. Install it with 'rune-infer-worker download <model-id>'")?;
    ensure!(
        selected
            .tasks
            .iter()
            .any(|task| task == "text-to-embedding")
            && Path::new(&selected.model_path).is_file(),
        "Pool mode needs an installed text embedding model"
    );
    Ok(())
}

fn client() -> Result<reqwest::Client> {
    Ok(reqwest::Client::builder()
        .timeout(Duration::from_secs(15))
        .redirect(reqwest::redirect::Policy::none())
        .build()?)
}

#[doc(hidden)]
pub async fn setup_worker(
    workspace: &crate::home::Workspace,
    master: &str,
    model: &str,
    sign_in: bool,
    offer_model_download: bool,
) -> Result<()> {
    use std::io::Write;
    let master = pool_master(master)?;
    let path = profile_path(&workspace.root);
    let profile = Profile {
        master: master.to_string(),
        model: model.into(),
    };
    if path.exists() {
        let saved: Profile = serde_json::from_reader(std::fs::File::open(&path)?)?;
        ensure!(
            saved == profile,
            "A different pool profile already exists in this Rune Infer workspace"
        );
    }
    let config =
        crate::ModelRegistry::from_worker_files(&workspace.server_path, &workspace.catalog_path)?;
    if offer_model_download && pool_model(&config, model).is_err() {
        let workspace = workspace.clone();
        let model = model.to_string();
        tokio::task::spawn_blocking(move || install_pool_model(&workspace, &model)).await??;
    } else {
        pool_model(&config, model)?;
    }
    let client = client()?;
    let device_path = workspace.root.join("pool-device.json");
    let existing = device_path.exists();
    let device = enroll(&client, &master, &device_path).await?;
    if existing && let Ok(invite) = std::env::var("RUNE_POOL_INVITE") {
        enroll_device(&client, &master, &device, invite).await?;
    }
    if !path.exists() {
        let mut file = secret_file(&path)?;
        file.write_all(&serde_json::to_vec_pretty(&profile)?)?;
        file.sync_all()?;
    }
    if sign_in {
        startup::register(workspace)?;
    }
    println!("Saved the Rune Infer pool profile for {model}.");
    Ok(())
}

fn install_pool_model(workspace: &crate::home::Workspace, model: &str) -> Result<()> {
    use std::io::{IsTerminal, Write};
    let registry = crate::model_registry::bundled()?;
    let entry = crate::model_registry::resolve_installable_model(&registry, model)
        .filter(|entry| entry.id == model)
        .filter(|entry| {
            entry
                .catalog
                .as_ref()
                .is_some_and(|catalog| catalog.tasks.iter().any(|task| task == "text-to-embedding"))
        })
        .context("Choose a reviewed text embedding model from 'rune-infer-worker download'")?;
    let files = &entry
        .versions
        .get(&entry.latest)
        .context("Missing reviewed model version")?
        .files;
    ensure!(
        std::io::stdin().is_terminal(),
        "Install the pool model before running noninteractive setup"
    );
    println!("Model files for {}:", entry.name);
    for file in files {
        println!("  {} ({} bytes)", file.filename, file.size_bytes);
    }
    print!("Install these files and the required engine? [y/N] ");
    std::io::stdout().flush()?;
    let mut reply = String::new();
    std::io::stdin().read_line(&mut reply)?;
    ensure!(
        reply.trim().eq_ignore_ascii_case("y"),
        "Model download declined"
    );
    crate::model_registry::download_for_cli(
        &workspace.root,
        &workspace.server_path,
        &workspace.catalog_path,
        Some(model),
    )?;
    let config =
        crate::ModelRegistry::from_worker_files(&workspace.server_path, &workspace.catalog_path)?;
    pool_model(&config, model)
}

async fn enroll(client: &reqwest::Client, master: &reqwest::Url, path: &Path) -> Result<Device> {
    use std::io::Write;
    if path.exists() {
        let device: Device = serde_json::from_reader(std::fs::File::open(path)?)?;
        ensure!(
            device.master == master.as_str(),
            "The saved device credential belongs to a different master"
        );
        return Ok(device);
    }
    let invite = std::env::var("RUNE_POOL_INVITE")
        .context("Set RUNE_POOL_INVITE to a one-time invitation")?;
    let device = Device {
        master: master.to_string(),
        key: crate::setup::generate_api_key(),
    };
    // Persist before enrolling so a lost HTTP response can be retried with the same device key.
    let data = serde_json::to_vec(&device)?;
    let mut file = secret_file(path).context("Could not create the pool device credential")?;
    file.write_all(&data)?;
    file.sync_all()?;
    enroll_device(client, master, &device, invite).await?;
    Ok(device)
}

async fn enroll_device(
    client: &reqwest::Client,
    master: &reqwest::Url,
    device: &Device,
    invite: String,
) -> Result<()> {
    client
        .post(master.join(&format!("{PATH}/join"))?)
        .json(&Enrollment {
            invite,
            device_key: device.key.clone(),
        })
        .send()
        .await?
        .error_for_status()?;
    Ok(())
}

async fn execute(state: &Arc<crate::AppState>, assignment: &Assignment) -> Result<Vec<f32>> {
    let request = crate::types::CreateEmbeddingRequest {
        model: Some(assignment.input.model.clone()),
        input: Some(serde_json::Value::String(assignment.input.text.clone())),
        encoding_format: None,
        dimensions: None,
    };
    // Pool mode owns this runtime and has no interactive traffic to protect from a cold load.
    let headers = axum::http::HeaderMap::new();
    let response =
        crate::api::embeddings::embeddings_handler(State(state.clone()), headers, Json(request))
            .await
            .into_response();
    ensure!(
        response.status().is_success(),
        "Local embeddings request failed ({})",
        response.status()
    );
    let body = axum::body::to_bytes(response.into_body(), MAX_DIMENSIONS * 32).await?;
    let response: EmbeddingResponse = serde_json::from_slice(&body)?;
    ensure!(
        response.model == assignment.input.model,
        "Worker served a different embedding model"
    );
    let mut results = response.data.into_iter();
    let result = results.next().context("Worker returned no embedding")?;
    ensure!(
        result.index == 0 && results.next().is_none(),
        "Worker returned an unexpected batch"
    );
    Ok(result.embedding)
}

#[doc(hidden)]
pub async fn run_worker(
    config: crate::ModelRegistry,
    root: &Path,
    master: Option<&str>,
    model: Option<&str>,
) -> Result<()> {
    if startup::paused(root)? {
        return Ok(());
    }
    let _lock = startup::lock(root)?;
    let saved;
    let (master, model) = match (master, model) {
        (Some(master), Some(model)) => (master, model),
        (None, None) => {
            saved = serde_json::from_reader::<_, Profile>(
                std::fs::File::open(profile_path(root))
                    .context("Run 'rune-infer-worker pool-setup' first")?,
            )?;
            (saved.master.as_str(), saved.model.as_str())
        }
        _ => anyhow::bail!("Supply both --master and --model, or use the saved pool profile"),
    };
    let master = pool_master(master)?;
    let config = config.into_worker();
    pool_model(&config, model)?;
    let inference = Arc::new(crate::inference::AppState::new(&config));
    let _idle_reaper =
        crate::server::spawn_idle_reaper(inference.clone(), config.server.idle_unload_seconds)
            .map(IdleReaper);
    let state = Arc::new(crate::AppState::worker(inference, config));
    let client = client()?;
    let device = enroll(&client, &master, &root.join("pool-device.json")).await?;
    let claim_url = master.join(&format!("{PATH}/claim"))?;
    let mut retried_invite = false;
    let mut previous_lease = None;
    let mut claim_failed = false;
    println!("Polling the Rune Infer pool for {model}.");
    while !startup::paused(root)? {
        let response = client
            .post(claim_url.clone())
            .bearer_auth(&device.key)
            .json(&Claim {
                model: model.to_string(),
            })
            .send()
            .await;
        let unavailable = !response.as_ref().is_ok_and(|response| {
            let status = response.status();
            status.is_success() || status == reqwest::StatusCode::UNAUTHORIZED
        });
        if unavailable && !claim_failed {
            match &response {
                Ok(response) => eprintln!("Pool claim failed ({}); retrying.", response.status()),
                Err(_) => eprintln!("Pool is unreachable; retrying."),
            }
        }
        claim_failed = unavailable;
        match response {
            Ok(response) if response.status() == reqwest::StatusCode::UNAUTHORIZED => {
                ensure!(!retried_invite, "Pool device was not authorized");
                let invite = std::env::var("RUNE_POOL_INVITE")
                    .context("This pool device was revoked or was not enrolled")?;
                enroll_device(&client, &master, &device, invite).await?;
                retried_invite = true;
            }
            Ok(response) if response.status() == reqwest::StatusCode::OK => {
                let assignment: Assignment = response.json().await?;
                ensure!(
                    assignment.input.valid() && assignment.input.model == model,
                    "Pool sent a job outside this worker's configuration"
                );
                if previous_lease.as_deref() == Some(assignment.lease.as_str()) {
                    tokio::time::sleep(POLL_INTERVAL).await;
                    continue;
                }
                previous_lease = Some(assignment.lease.clone());
                match execute(&state, &assignment).await {
                    Ok(embedding) => {
                        let mut url = master.join(&format!("{PATH}/jobs"))?;
                        url.path_segments_mut()
                            .map_err(|_| anyhow::anyhow!("Invalid pool result URL"))?
                            .push(&assignment.id)
                            .push("result");
                        let result = client
                            .post(url)
                            .bearer_auth(&device.key)
                            .json(&Completion {
                                lease: assignment.lease,
                                embedding,
                            })
                            .send()
                            .await;
                        if !result.is_ok_and(|response| response.status().is_success()) {
                            eprintln!(
                                "Pool did not acknowledge the result; the job may be retried."
                            );
                        }
                    }
                    Err(error) => eprintln!("Pool job could not run: {error}"),
                }
            }
            _ => {}
        }
        tokio::time::sleep(POLL_INTERVAL).await;
    }
    Ok(())
}
