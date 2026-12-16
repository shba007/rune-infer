use crate::types::{ChatCompletionResponse, ChatMessage, EmbeddingResponse, MessageContent};
use anyhow::{Context, Result, ensure};
use axum::{Json, extract::State, response::IntoResponse};
use serde::{Deserialize, Serialize};
use std::{
    fs::OpenOptions,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

mod startup;
pub use startup::{start_worker, stop_worker};

pub(crate) const PATH: &str = "/v1/pool";
pub(crate) const MAX_TEXT_BYTES: usize = 8192;
pub(crate) const MAX_CONTENT_BYTES: usize = 65_536;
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) task: Option<String>,
    #[serde(default)]
    pub(crate) text: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) messages: Vec<ChatMessage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) max_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) temperature: Option<f32>,
    pub(crate) shareable: bool,
}

impl JobInput {
    pub(crate) fn is_chat(&self) -> bool {
        self.task.as_deref() == Some("chat")
    }

    pub(crate) fn valid(&self) -> bool {
        if !self.shareable || self.model.is_empty() || self.model.len() > 160 {
            return false;
        }
        match self.task.as_deref() {
            None | Some("embedding") => {
                !self.text.trim().is_empty()
                    && self.text.len() <= MAX_TEXT_BYTES
                    && self.messages.is_empty()
            }
            Some("chat") => {
                (!self.messages.is_empty() || !self.text.trim().is_empty())
                    && self.text.len() <= MAX_TEXT_BYTES
                    && self.messages.len() <= 64
                    && self
                        .messages
                        .iter()
                        .map(|m| m.text_content().len())
                        .sum::<usize>()
                        <= MAX_CONTENT_BYTES
            }
            Some(_) => false,
        }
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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) embedding: Vec<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) content: Option<String>,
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

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct WorkerConfig {
    master: String,
    model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    invite: Option<String>,
}

fn profile_path(root: &Path) -> PathBuf {
    root.join("worker-profile.json")
}

fn legacy_profile_path(root: &Path) -> PathBuf {
    root.join("pool-profile.json")
}

pub(crate) fn config_json_path(server_path: &Path) -> PathBuf {
    server_path.with_file_name("config.json")
}

pub(crate) fn has_worker_config(root: &Path, server_path: &Path) -> bool {
    profile_path(root).is_file()
        || legacy_profile_path(root).is_file()
        || config_json_path(server_path).is_file()
}

fn load_worker_config(server_path: &Path) -> Result<Option<WorkerConfig>> {
    let path = config_json_path(server_path);
    match std::fs::read(&path) {
        Ok(bytes) => {
            let parsed: WorkerConfig = serde_json::from_slice(&bytes)
                .with_context(|| format!("Invalid worker config at {}", path.display()))?;
            Ok(Some(parsed))
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error.into()),
    }
}

fn worker_master(master: &str) -> Result<reqwest::Url> {
    let master = crate::routing::endpoint(master)?;
    ensure!(
        master.scheme() == "https" || matches!(master.host_str(), Some("127.0.0.1" | "[::1]")),
        "The master must use HTTPS for remote workers"
    );
    Ok(master)
}

fn supports_worker_task(task: &str) -> bool {
    matches!(
        task,
        "text-to-embedding" | "text-to-text" | "text-image-to-text"
    )
}

fn validate_worker_model(config: &crate::ModelRegistry, model: &str) -> Result<()> {
    let selected = config
        .models
        .iter()
        .find(|entry| entry.id == model && entry.is_local())
        .with_context(|| {
            format!(
                "Worker model '{model}' is not configured in catalog.json. Install a reviewed model with 'rune-infer-worker download {model}' or configure it in catalog.json"
            )
        })?;
    ensure!(
        selected.tasks.iter().any(|task| supports_worker_task(task))
            && Path::new(&selected.model_path).is_file(),
        "Worker model '{model}' must support chat or embeddings and have an existing local model file"
    );
    Ok(())
}

fn client() -> Result<reqwest::Client> {
    Ok(reqwest::Client::builder()
        .timeout(Duration::from_secs(15))
        .redirect(reqwest::redirect::Policy::none())
        .build()?)
}

fn resolve_invite(file_config: Option<&WorkerConfig>) -> Result<String> {
    if let Ok(invite) = std::env::var("RUNE_POOL_INVITE")
        && !invite.trim().is_empty()
    {
        return Ok(invite);
    }
    if let Some(invite) = file_config
        .and_then(|cfg| cfg.invite.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return Ok(invite.to_string());
    }
    anyhow::bail!("Set RUNE_POOL_INVITE to a one-time invitation or set 'invite' in config.json")
}

#[doc(hidden)]
pub async fn setup_worker(
    workspace: &crate::home::Workspace,
    master: Option<&str>,
    model: Option<&str>,
    sign_in: bool,
    offer_model_download: bool,
) -> Result<()> {
    use std::io::Write;
    let file_cfg = load_worker_config(&workspace.server_path)?;
    let cfg_path = config_json_path(&workspace.server_path);
    let master_str = master
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            file_cfg
                .as_ref()
                .map(|c| c.master.trim())
                .filter(|s| !s.is_empty())
        })
        .with_context(|| {
            format!(
                "Worker master URL missing; set \"master\" in {} or pass --master",
                cfg_path.display()
            )
        })?;
    let model = model
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            file_cfg
                .as_ref()
                .map(|c| c.model.trim())
                .filter(|s| !s.is_empty())
        })
        .with_context(|| {
            format!(
                "Worker model ID missing; set \"model\" in {} or pass --model",
                cfg_path.display()
            )
        })?;

    let master = worker_master(master_str)?;
    let path = profile_path(&workspace.root);
    let legacy_path = legacy_profile_path(&workspace.root);
    let profile = Profile {
        master: master.to_string(),
        model: model.into(),
    };
    let existing_profile_path = if path.exists() {
        Some(&path)
    } else if legacy_path.exists() {
        Some(&legacy_path)
    } else {
        None
    };
    if let Some(existing_path) = existing_profile_path {
        let saved: Profile = serde_json::from_reader(std::fs::File::open(existing_path)?)?;
        ensure!(
            saved == profile,
            "A different worker profile already exists in this Rune Infer workspace"
        );
    }
    let config =
        crate::ModelRegistry::from_worker_files(&workspace.server_path, &workspace.catalog_path)?;
    if offer_model_download && validate_worker_model(&config, model).is_err() {
        let workspace = workspace.clone();
        let model = model.to_string();
        tokio::task::spawn_blocking(move || install_worker_model(&workspace, &model)).await??;
    } else {
        validate_worker_model(&config, model)?;
    }
    let client = client()?;
    let device_path = workspace.root.join("worker-device.json");
    let legacy_device_path = workspace.root.join("pool-device.json");
    let active_device_path = if device_path.exists() || !legacy_device_path.exists() {
        &device_path
    } else {
        &legacy_device_path
    };
    let existing = active_device_path.exists();
    let device = enroll(&client, &master, active_device_path, file_cfg.as_ref()).await?;
    if existing && let Ok(invite) = resolve_invite(file_cfg.as_ref()) {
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
    println!("Saved the Rune Infer worker profile for {model}.");
    Ok(())
}

fn install_worker_model(workspace: &crate::home::Workspace, model: &str) -> Result<()> {
    use std::io::{IsTerminal, Write};
    let registry = crate::model_registry::bundled()?;
    let entry = crate::model_registry::resolve_installable_model(&registry, model)
        .filter(|entry| entry.id == model)
        .filter(|entry| {
            entry
                .catalog
                .as_ref()
                .is_some_and(|catalog| catalog.tasks.iter().any(|task| supports_worker_task(task)))
        })
        .with_context(|| {
            format!(
                "Model '{model}' is not configured in {} and is not a reviewed chat/embedding model in 'rune-infer-worker download'",
                workspace.catalog_path.display()
            )
        })?;
    let files = &entry
        .versions
        .get(&entry.latest)
        .context("Missing reviewed model version")?
        .files;
    ensure!(
        std::io::stdin().is_terminal(),
        "Install the worker model before running noninteractive setup"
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
    validate_worker_model(&config, model)
}

async fn enroll(
    client: &reqwest::Client,
    master: &reqwest::Url,
    path: &Path,
    file_config: Option<&WorkerConfig>,
) -> Result<Device> {
    use std::io::Write;
    if path.exists() {
        let device: Device = serde_json::from_reader(std::fs::File::open(path)?)?;
        ensure!(
            device.master == master.as_str(),
            "The saved device credential belongs to a different master"
        );
        return Ok(device);
    }
    let invite = resolve_invite(file_config)?;
    let device = Device {
        master: master.to_string(),
        key: crate::setup::generate_api_key(),
    };
    // Persist before enrolling so a lost HTTP response can be retried with the same device key.
    let data = serde_json::to_vec(&device)?;
    let mut file = secret_file(path).context("Could not create the worker device credential")?;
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

enum JobOutput {
    Embedding(Vec<f32>),
    Chat(String),
}

async fn execute(state: &Arc<crate::AppState>, assignment: &Assignment) -> Result<JobOutput> {
    if assignment.input.is_chat() {
        let messages = if !assignment.input.messages.is_empty() {
            assignment.input.messages.clone()
        } else {
            vec![ChatMessage {
                role: "user".to_string(),
                content: Some(MessageContent::Text(assignment.input.text.clone())),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            }]
        };
        let payload = serde_json::json!({
            "model": assignment.input.model,
            "stream": false,
            "messages": messages,
            "max_tokens": assignment.input.max_tokens,
            "temperature": assignment.input.temperature,
        });
        let headers = axum::http::HeaderMap::new();
        let response = crate::api::chat::chat_completions_handler(
            State(state.clone()),
            headers,
            axum::body::Bytes::from(serde_json::to_vec(&payload)?),
        )
        .await
        .into_response();
        ensure!(
            response.status().is_success(),
            "Local chat request failed ({})",
            response.status()
        );
        let body = axum::body::to_bytes(response.into_body(), MAX_CONTENT_BYTES * 4).await?;
        let response: ChatCompletionResponse = serde_json::from_slice(&body)?;
        let choice = response
            .choices
            .into_iter()
            .next()
            .context("Worker returned no chat choices")?;
        let content = choice
            .message
            .and_then(|msg| msg.content)
            .unwrap_or_default();
        ensure!(
            content.len() <= MAX_CONTENT_BYTES,
            "Worker chat response exceeds maximum allowed size"
        );
        return Ok(JobOutput::Chat(content));
    }

    let request = crate::types::CreateEmbeddingRequest {
        model: Some(assignment.input.model.clone()),
        input: Some(serde_json::Value::String(assignment.input.text.clone())),
        encoding_format: None,
        dimensions: None,
    };
    // Worker mode owns this runtime and has no interactive traffic to protect from a cold load.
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
    Ok(JobOutput::Embedding(result.embedding))
}

#[doc(hidden)]
pub async fn run_worker(
    config: crate::ModelRegistry,
    root: &Path,
    server_path: &Path,
    master: Option<&str>,
    model: Option<&str>,
) -> Result<()> {
    if startup::paused(root)? {
        return Ok(());
    }
    let _lock = startup::lock(root)?;
    let file_cfg = load_worker_config(server_path)?;
    let saved;
    let (master, model) = match (master, model) {
        (Some(master), Some(model)) => (master.to_string(), model.to_string()),
        (None, None) => {
            let p_path = if profile_path(root).is_file() {
                Some(profile_path(root))
            } else if legacy_profile_path(root).is_file() {
                Some(legacy_profile_path(root))
            } else {
                None
            };
            if let Some(path) = p_path {
                saved = serde_json::from_reader::<_, Profile>(std::fs::File::open(path)?)?;
                (saved.master, saved.model)
            } else if let Some(cfg) = &file_cfg {
                (cfg.master.clone(), cfg.model.clone())
            } else {
                anyhow::bail!(
                    "Configure config.json next to server.json or run 'rune-infer-worker worker-setup' first"
                );
            }
        }
        _ => anyhow::bail!("Supply both --master and --model, or use config.json / saved profile"),
    };
    let master = worker_master(&master)?;
    let config = config.into_worker();
    validate_worker_model(&config, &model)?;
    let inference = Arc::new(crate::inference::AppState::new(&config));
    let _idle_reaper =
        crate::server::spawn_idle_reaper(inference.clone(), config.server.idle_unload_seconds)
            .map(IdleReaper);
    let state = Arc::new(crate::AppState::worker(inference, config));
    let client = client()?;
    let device_path = root.join("worker-device.json");
    let legacy_device = root.join("pool-device.json");
    let active_device = if device_path.exists() || !legacy_device.exists() {
        &device_path
    } else {
        &legacy_device
    };
    let device = enroll(&client, &master, active_device, file_cfg.as_ref()).await?;
    let claim_url = master.join(&format!("{PATH}/claim"))?;
    let mut retried_invite = false;
    let mut previous_lease = None;
    let mut claim_failed = false;
    println!("Polling the Rune Infer master for {model}.");
    while !startup::paused(root)? {
        let response = client
            .post(claim_url.clone())
            .bearer_auth(&device.key)
            .json(&Claim {
                model: model.clone(),
            })
            .send()
            .await;
        let unavailable = !response.as_ref().is_ok_and(|response| {
            let status = response.status();
            status.is_success() || status == reqwest::StatusCode::UNAUTHORIZED
        });
        if unavailable && !claim_failed {
            match &response {
                Ok(response) => eprintln!("Worker claim failed ({}); retrying.", response.status()),
                Err(_) => eprintln!("Master is unreachable; retrying."),
            }
        }
        claim_failed = unavailable;
        match response {
            Ok(response) if response.status() == reqwest::StatusCode::UNAUTHORIZED => {
                ensure!(!retried_invite, "Worker device was not authorized");
                let invite = resolve_invite(file_cfg.as_ref())
                    .context("This worker device was revoked or was not enrolled")?;
                enroll_device(&client, &master, &device, invite).await?;
                retried_invite = true;
            }
            Ok(response) if response.status() == reqwest::StatusCode::OK => {
                let assignment: Assignment = response.json().await?;
                ensure!(
                    assignment.input.valid() && assignment.input.model == model,
                    "Master sent a job outside this worker's configuration"
                );
                if previous_lease.as_deref() == Some(assignment.lease.as_str()) {
                    tokio::time::sleep(POLL_INTERVAL).await;
                    continue;
                }
                previous_lease = Some(assignment.lease.clone());
                match execute(&state, &assignment).await {
                    Ok(output) => {
                        let completion = match output {
                            JobOutput::Embedding(embedding) => Completion {
                                lease: assignment.lease,
                                embedding,
                                content: None,
                            },
                            JobOutput::Chat(content) => Completion {
                                lease: assignment.lease,
                                embedding: Vec::new(),
                                content: Some(content),
                            },
                        };
                        let mut url = master.join(&format!("{PATH}/jobs"))?;
                        url.path_segments_mut()
                            .map_err(|_| anyhow::anyhow!("Invalid worker result URL"))?
                            .push(&assignment.id)
                            .push("result");
                        let result = client
                            .post(url)
                            .bearer_auth(&device.key)
                            .json(&completion)
                            .send()
                            .await;
                        if !result.is_ok_and(|response| response.status().is_success()) {
                            eprintln!(
                                "Master did not acknowledge the result; the job may be retried."
                            );
                        }
                    }
                    Err(error) => eprintln!("Worker job could not run: {error}"),
                }
            }
            _ => {}
        }
        tokio::time::sleep(POLL_INTERVAL).await;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worker_config_loads_from_sibling_of_server_json() {
        let dir = std::env::temp_dir().join(format!(
            "rune-worker-cfg-{}",
            crate::setup::generate_api_key()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let server_path = dir.join("server.json");
        let cfg_path = config_json_path(&server_path);
        assert_eq!(cfg_path, dir.join("config.json"));
        std::fs::write(
            &cfg_path,
            r#"{"master":"https://infer.example","model":"qwen4-unbound-35b-a3b-nvfp4","invite":"abc"}"#,
        )
        .unwrap();
        let loaded = load_worker_config(&server_path).unwrap().unwrap();
        assert_eq!(loaded.master, "https://infer.example");
        assert_eq!(loaded.model, "qwen4-unbound-35b-a3b-nvfp4");
        assert_eq!(loaded.invite.as_deref(), Some("abc"));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn job_input_validates_both_embedding_and_chat_requests() {
        let embed = JobInput {
            model: "bge".into(),
            task: None,
            text: "hello".into(),
            messages: Vec::new(),
            max_tokens: None,
            temperature: None,
            shareable: true,
        };
        assert!(embed.valid());

        let chat = JobInput {
            model: "qwen4-unbound-35b-a3b-nvfp4".into(),
            task: Some("chat".into()),
            text: "Hi there".into(),
            messages: Vec::new(),
            max_tokens: Some(128),
            temperature: Some(0.7),
            shareable: true,
        };
        assert!(chat.valid());

        let bad_task = JobInput {
            task: Some("unknown".into()),
            ..chat
        };
        assert!(!bad_task.valid());
    }
}
