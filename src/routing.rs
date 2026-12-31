use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use reqwest::Url;
use serde::{Deserialize, Serialize};

use crate::api::{AppState, model_config_to_info};
use crate::config::defaults;
use crate::types::ModelInfo;

pub(crate) const REGISTRATION_PATH: &str = "/v1/workers/register";
pub(crate) const REGISTRATION_KEY: &str = "RUNE_REGISTRATION_KEY";

fn default_vram_ratio() -> f64 {
    0.95
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub(crate) struct WorkerCapacity {
    #[serde(default)]
    pub(crate) max_loaded_models: usize,
    #[serde(default)]
    pub(crate) loaded_count: usize,
    #[serde(default)]
    pub(crate) loading_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) vram_total_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) vram_free_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) vram_used_bytes: Option<u64>,
    #[serde(default = "default_vram_ratio")]
    pub(crate) vram_budget_ratio: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) max_idle_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) locality_hint: Option<String>,
}

#[derive(Serialize, Deserialize)]
pub(crate) struct Registration {
    pub(crate) url: String,
    pub(crate) api_key: String,
    pub(crate) models: Vec<ModelInfo>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) capacity: Option<WorkerCapacity>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct MasterTarget {
    pub(crate) master_url: Url,
    /// Where the master can call this worker. Without it the worker connects to the master.
    pub(crate) worker_url: Option<Url>,
    pub(crate) registration_key: String,
    pub(crate) locality_hint: Option<String>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum MasterConfigEntry {
    Url(String),
    Object(MasterConfigObject),
}

#[derive(Deserialize)]
struct MasterConfigObject {
    master: String,
    #[serde(default)]
    worker_url: Option<String>,
    #[serde(default)]
    registration_key: Option<String>,
    #[serde(default)]
    locality: Option<String>,
}

#[derive(Deserialize)]
struct WorkerRoutingFile {
    #[serde(default)]
    masters: Vec<MasterConfigEntry>,
    #[serde(default)]
    worker_url: Option<String>,
    #[serde(default)]
    registration_key: Option<String>,
    #[serde(default)]
    locality: Option<String>,
}

pub(crate) fn endpoint(value: &str) -> Result<Url> {
    let mut url = Url::parse(value.trim()).context("Expected an absolute HTTP(S) server URL")?;
    ensure!(
        matches!(url.scheme(), "http" | "https")
            && url.host().is_some()
            && url.username().is_empty()
            && url.password().is_none()
            && url.query().is_none()
            && url.fragment().is_none()
            && url.path() == "/",
        "Expected an HTTP(S) origin without a path or credentials"
    );
    url.set_path("/");
    Ok(url)
}

fn split_list(raw: &str) -> Vec<String> {
    raw.split([',', ';', '\n', ' '])
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

fn pick_paired<'a>(list: &'a [String], index: usize, total: usize, name: &str) -> Result<&'a str> {
    ensure!(!list.is_empty(), "Set {name}");
    if list.len() == 1 {
        return Ok(list[0].as_str());
    }
    ensure!(
        list.len() == total,
        "{name} must provide either 1 shared value or {total} comma-separated values to match the configured masters"
    );
    Ok(list[index].as_str())
}

fn resolve_master_targets(server_path: Option<&Path>) -> Result<Vec<MasterTarget>> {
    let env_get = |name: &str| std::env::var(name).ok().filter(|v| !v.trim().is_empty());

    let default_worker_url = env_get("RUNE_WORKER_URLS").or_else(|| env_get("RUNE_WORKER_URL"));
    let default_reg_key = env_get("RUNE_REGISTRATION_KEYS").or_else(|| env_get(REGISTRATION_KEY));
    let default_locality = env_get("RUNE_LOCALITY");

    if let Some(json_raw) = env_get("RUNE_MASTERS") {
        let entries: Vec<MasterConfigEntry> = serde_json::from_str(&json_raw)
            .context("RUNE_MASTERS must be a JSON array of master URLs or objects")?;
        return build_targets_from_entries(
            entries,
            default_worker_url.as_deref(),
            default_reg_key.as_deref(),
            default_locality.as_deref(),
        );
    }

    let raw_masters = env_get("RUNE_MASTER_URLS").or_else(|| env_get("RUNE_MASTER_URL"));
    if let Some(raw_masters) = raw_masters {
        let masters = split_list(&raw_masters);
        if masters.is_empty() {
            return Ok(Vec::new());
        }
        let workers = split_list(default_worker_url.as_deref().unwrap_or_default());
        let key_raw = default_reg_key.context("Set RUNE_REGISTRATION_KEY")?;
        let keys = split_list(&key_raw);
        let localities = default_locality.as_deref().map(split_list);

        let total = masters.len();
        let mut resolved = Vec::with_capacity(total);
        for (i, master) in masters.iter().enumerate() {
            let worker = (!workers.is_empty())
                .then(|| pick_paired(&workers, i, total, "RUNE_WORKER_URL"))
                .transpose()?;
            let key = pick_paired(&keys, i, total, REGISTRATION_KEY)?;
            ensure!(!key.trim().is_empty(), "RUNE_REGISTRATION_KEY is empty");
            let locality = match localities.as_deref() {
                Some(items) => Some(pick_paired(items, i, total, "RUNE_LOCALITY")?.to_string()),
                None => None,
            };
            resolved.push(MasterTarget {
                master_url: endpoint(master)?,
                worker_url: worker.map(endpoint).transpose()?,
                registration_key: key.to_string(),
                locality_hint: locality,
            });
        }
        return Ok(dedupe_targets(resolved));
    }

    if let Some(server_path) = server_path {
        let cfg_path = server_path.with_file_name("config.json");
        if cfg_path.is_file() {
            let bytes = std::fs::read(&cfg_path)
                .with_context(|| format!("Could not read {}", cfg_path.display()))?;
            let parsed: WorkerRoutingFile = serde_json::from_slice(&bytes)
                .with_context(|| format!("Invalid JSON in {}", cfg_path.display()))?;
            if !parsed.masters.is_empty() {
                return build_targets_from_entries(
                    parsed.masters,
                    parsed
                        .worker_url
                        .as_deref()
                        .or(default_worker_url.as_deref()),
                    parsed
                        .registration_key
                        .as_deref()
                        .or(default_reg_key.as_deref()),
                    parsed.locality.as_deref().or(default_locality.as_deref()),
                );
            }
        }
    }

    Ok(Vec::new())
}

fn build_targets_from_entries(
    entries: Vec<MasterConfigEntry>,
    default_worker_url: Option<&str>,
    default_reg_key: Option<&str>,
    default_locality: Option<&str>,
) -> Result<Vec<MasterTarget>> {
    let mut targets = Vec::with_capacity(entries.len());
    for entry in entries {
        match entry {
            MasterConfigEntry::Url(master) => {
                let key = default_reg_key.context("Set RUNE_REGISTRATION_KEY")?;
                ensure!(!key.trim().is_empty(), "RUNE_REGISTRATION_KEY is empty");
                targets.push(MasterTarget {
                    master_url: endpoint(&master)?,
                    worker_url: default_worker_url.map(endpoint).transpose()?,
                    registration_key: key.trim().to_string(),
                    locality_hint: default_locality.map(|v| v.trim().to_string()),
                });
            }
            MasterConfigEntry::Object(obj) => {
                let worker = obj.worker_url.as_deref().or(default_worker_url);
                let key = obj
                    .registration_key
                    .as_deref()
                    .or(default_reg_key)
                    .context("Set RUNE_REGISTRATION_KEY or registration_key for master target")?;
                ensure!(!key.trim().is_empty(), "RUNE_REGISTRATION_KEY is empty");
                targets.push(MasterTarget {
                    master_url: endpoint(&obj.master)?,
                    worker_url: worker.map(endpoint).transpose()?,
                    registration_key: key.trim().to_string(),
                    locality_hint: obj
                        .locality
                        .as_deref()
                        .or(default_locality)
                        .map(|v| v.trim().to_string()),
                });
            }
        }
    }
    Ok(dedupe_targets(targets))
}

fn dedupe_targets(targets: Vec<MasterTarget>) -> Vec<MasterTarget> {
    let mut seen = HashSet::new();
    targets
        .into_iter()
        .filter(|target| seen.insert((target.master_url.to_string(), target.worker_url.clone())))
        .collect()
}

pub(crate) fn build_registration(
    state: &AppState,
    worker_url: &str,
    api_key: String,
    locality_hint: Option<String>,
    vram: (Option<u64>, Option<u64>),
) -> Registration {
    let config = state.config();
    let now = Instant::now();
    let (loaded_models, loading_models, load_durations, selected_engines, max_idle_ms) = {
        let reg = state
            .inference
            .registry
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let loaded = reg.loaded_models();
        let loading = reg.loading_models();
        let durations = reg.load_durations.clone();
        let mut selected = HashMap::new();
        for id in &loaded {
            if let Some(kind) = reg.selected_engine_kind(id) {
                selected.insert(id.clone(), kind);
            }
        }
        let max_idle_ms = loaded
            .iter()
            .filter_map(|id| reg.last_used.get(id))
            .map(|ts| now.duration_since(*ts).as_millis() as u64)
            .max();
        (loaded, loading, durations, selected, max_idle_ms)
    };

    let (vram_total_bytes, vram_used_bytes) = vram;
    let vram_free_bytes = match (vram_total_bytes, vram_used_bytes) {
        (Some(total), Some(used)) => Some(total.saturating_sub(used)),
        _ => None,
    };

    let models = config
        .models
        .iter()
        // Blocked models are sent too, so the master can tell them from unknown ones.
        .map(|model| {
            model_config_to_info(
                model,
                &loaded_models,
                &loading_models,
                load_durations.get(&model.id).copied(),
                selected_engines.get(&model.id).copied(),
            )
        })
        .collect();

    Registration {
        url: worker_url.to_string(),
        api_key,
        models,
        capacity: Some(WorkerCapacity {
            max_loaded_models: config.server.max_loaded_models,
            loaded_count: loaded_models.len(),
            loading_count: loading_models.len(),
            vram_total_bytes,
            vram_free_bytes,
            vram_used_bytes,
            vram_budget_ratio: config.server.vram_budget_ratio,
            max_idle_ms,
            locality_hint,
        }),
    }
}

/// What a master that cannot call this worker knows it by.
fn worker_name() -> String {
    let given = std::env::var("RUNE_WORKER_NAME")
        .ok()
        .filter(|name| !name.trim().is_empty())
        .or_else(|| std::env::var("COMPUTERNAME").ok())
        .or_else(|| std::fs::read_to_string("/etc/hostname").ok())
        .unwrap_or_default();
    host_label(&given)
}

fn host_label(name: &str) -> String {
    let label: String = name
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .take(63)
        .collect();
    match label.trim_matches('-') {
        "" => "worker".to_string(),
        label => label.to_string(),
    }
}

/// The registration as it is now, with the graphics memory measured at this moment.
pub(crate) async fn current_registration(
    state: &AppState,
    url: &str,
    token: Option<&str>,
    locality_hint: Option<String>,
) -> Option<Registration> {
    let vram = tokio::task::spawn_blocking(|| {
        let total = crate::inference::budget::detect_total_gpu_vram();
        (
            total,
            total.and_then(|_| crate::inference::budget::detect_used_gpu_vram()),
        )
    })
    .await
    .unwrap_or_default();
    // Without its own key a worker does not register, whatever stands in for the key.
    let key = state.config().server.effective_api_key()?;
    let key = token.map_or(key, str::to_owned);
    Some(build_registration(state, url, key, locality_hint, vram))
}

pub(crate) const INSTANCE_HEADER: &str = "x-rune-worker-instance";

#[derive(Serialize, Deserialize)]
pub(crate) struct Departure {
    pub(crate) url: String,
}

pub(crate) struct RegistrationTasks {
    stop: tokio::sync::watch::Sender<()>,
    tasks: tokio::task::JoinSet<()>,
}

pub(crate) async fn drain_on_shutdown(
    shutdown: impl std::future::Future<Output = ()>,
    registration: Option<RegistrationTasks>,
) {
    shutdown.await;
    if let Some(mut registration) = registration {
        let _ = registration.stop.send(());
        // Bound the entire drain, even if one master is offline or a heartbeat is stuck.
        let limit = Duration::from_secs(defaults().registry.connect_timeout_seconds);
        let _ = tokio::time::timeout(limit, async {
            while registration.tasks.join_next().await.is_some() {}
        })
        .await;
    }
}

pub(crate) fn spawn_worker_registration(
    state: AppState,
    server_path: Option<&Path>,
) -> Result<Option<RegistrationTasks>> {
    let targets = resolve_master_targets(server_path)?;
    if targets.is_empty() {
        return Ok(None);
    }
    ensure!(
        state.config().server.effective_api_key().is_some(),
        "Worker registration requires a worker API key"
    );
    let client = Arc::new(
        reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .no_proxy()
            .connect_timeout(Duration::from_secs(
                defaults().registry.connect_timeout_seconds,
            ))
            .timeout(Duration::from_secs(
                defaults().registry.request_timeout_seconds,
            ))
            .build()?,
    );

    let heartbeat_secs = defaults().worker_heartbeat_seconds.get();
    let (stop, _) = tokio::sync::watch::channel(());
    let mut tasks = tokio::task::JoinSet::new();
    for target in targets {
        let Some(worker_url) = target.worker_url.clone() else {
            tasks.spawn(crate::tunnel::stay_connected(
                target,
                worker_name(),
                state.clone(),
                stop.subscribe(),
            ));
            continue;
        };
        let state = state.clone();
        let client = client.clone();
        let mut stopping = stop.subscribe();
        tasks.spawn(async move {
            let instance = crate::setup::generate_api_key();
            let Ok(post_url) = target.master_url.join(REGISTRATION_PATH) else {
                return;
            };
            let notify = state.inference.residency_changed.clone();
            let mut ticks = tokio::time::interval(Duration::from_secs(heartbeat_secs));
            ticks.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                tokio::select! {
                    biased;
                    _ = stopping.changed() => break,
                    _ = ticks.tick() => {}
                    _ = notify.notified() => {
                        // Coalesce back-to-back state changes within the same frame cleanly.
                        tokio::time::sleep(Duration::from_millis(10)).await;
                    }
                }
                let registration = current_registration(
                    &state,
                    worker_url.as_str(),
                    None,
                    target.locality_hint.clone(),
                )
                .await;
                if let Some(registration) = registration {
                    match client
                        .post(post_url.clone())
                        .header(INSTANCE_HEADER, &instance)
                        .bearer_auth(&target.registration_key)
                        .json(&registration)
                        .send()
                        .await
                    {
                        Ok(response) if response.status().is_success() => {}
                        Ok(response) => {
                            tracing::warn!(
                                master = %target.master_url,
                                status = %response.status(),
                                "Master rejected worker registration"
                            );
                        }
                        Err(error) => {
                            tracing::warn!(
                                master = %target.master_url,
                                %error,
                                "Could not reach configured Rune Infer master"
                            );
                        }
                    }
                }
            }
            let result = client.delete(post_url)
                .bearer_auth(&target.registration_key)
                .header(INSTANCE_HEADER, &instance)
                .json(&Departure { url: worker_url.to_string() })
                .send().await.and_then(reqwest::Response::error_for_status);
            if let Err(error) = result {
                tracing::warn!(master = %target.master_url, %error, "Deregistration failed; lease will expire");
            }
        });
    }
    Ok(Some(RegistrationTasks { stop, tasks }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    fn clear_env() {
        for name in [
            "RUNE_MASTERS",
            "RUNE_MASTER_URLS",
            "RUNE_MASTER_URL",
            "RUNE_WORKER_URLS",
            "RUNE_WORKER_URL",
            "RUNE_REGISTRATION_KEYS",
            "RUNE_REGISTRATION_KEY",
            "RUNE_LOCALITY",
        ] {
            unsafe { std::env::remove_var(name) };
        }
    }

    #[test]
    fn resolves_multiple_masters_with_split_urls_and_shared_key() {
        let _guard = ENV_LOCK.lock().unwrap();
        clear_env();
        unsafe {
            std::env::set_var(
                "RUNE_MASTER_URL",
                "http://local-master:8080, https://cloud-master.example.com",
            );
            std::env::set_var(
                "RUNE_WORKER_URL",
                "http://local-worker:8080, http://198.51.100.10:8080",
            );
            std::env::set_var("RUNE_REGISTRATION_KEY", "shared-secret");
            std::env::set_var("RUNE_LOCALITY", "local, vpn");
        }
        let targets = resolve_master_targets(None).unwrap();
        assert_eq!(targets.len(), 2);
        assert_eq!(targets[0].master_url.as_str(), "http://local-master:8080/");
        assert_eq!(
            targets[0].worker_url.as_ref().unwrap().as_str(),
            "http://local-worker:8080/"
        );
        assert_eq!(targets[0].locality_hint.as_deref(), Some("local"));
        assert_eq!(
            targets[1].master_url.as_str(),
            "https://cloud-master.example.com/"
        );
        assert_eq!(
            targets[1].worker_url.as_ref().unwrap().as_str(),
            "http://198.51.100.10:8080/"
        );
        assert_eq!(targets[1].locality_hint.as_deref(), Some("vpn"));
        assert_eq!(targets[0].registration_key, "shared-secret");
        assert_eq!(targets[1].registration_key, "shared-secret");
        clear_env();
    }

    #[test]
    fn a_master_without_a_worker_url_is_connected_to() {
        let _guard = ENV_LOCK.lock().unwrap();
        clear_env();
        unsafe {
            std::env::set_var("RUNE_MASTER_URL", "https://cloud-master.example.com");
            std::env::set_var("RUNE_REGISTRATION_KEY", "shared-secret");
        }
        let targets = resolve_master_targets(None).unwrap();
        assert_eq!(targets.len(), 1);
        assert!(targets[0].worker_url.is_none());
        assert_eq!(host_label("My_PC.local\n"), "my-pc-local");
        assert_eq!(host_label("___"), "worker");
        clear_env();
    }

    #[test]
    fn resolves_masters_from_config_json_next_to_server_json() {
        let _guard = ENV_LOCK.lock().unwrap();
        clear_env();
        let dir = std::env::temp_dir().join(format!(
            "rune-routing-config-{}",
            crate::setup::generate_api_key()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let server_path = dir.join("server.json");
        std::fs::write(
            dir.join("config.json"),
            serde_json::json!({
                "masters": [
                    {
                        "master": "http://192.0.2.10:8081",
                        "worker_url": "http://192.0.2.20:8080",
                        "registration_key": "local-reg",
                        "locality": "lan"
                    },
                    {
                        "master": "https://cloud-master.example.com",
                        "worker_url": "http://198.51.100.10:8080",
                        "registration_key": "cloud-reg",
                        "locality": "vpn"
                    }
                ]
            })
            .to_string(),
        )
        .unwrap();

        let targets = resolve_master_targets(Some(&server_path)).unwrap();
        assert_eq!(targets.len(), 2);
        assert_eq!(targets[0].master_url.as_str(), "http://192.0.2.10:8081/");
        assert_eq!(
            targets[0].worker_url.as_ref().unwrap().as_str(),
            "http://192.0.2.20:8080/"
        );
        assert_eq!(targets[0].registration_key, "local-reg");
        assert_eq!(
            targets[1].master_url.as_str(),
            "https://cloud-master.example.com/"
        );
        assert_eq!(targets[1].locality_hint.as_deref(), Some("vpn"));

        std::fs::remove_dir_all(&dir).unwrap();
    }
}
