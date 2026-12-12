use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use reqwest::Url;
use serde::{Deserialize, Serialize};

use crate::api::{AppState, local_model_files_present, model_config_to_info};
use crate::config::defaults;
use crate::types::ModelInfo;

pub(crate) const REGISTRATION_PATH: &str = "/v1/workers/register";
pub(crate) const REGISTRATION_KEY: &str = "RUNE_REGISTRATION_KEY";

#[derive(Serialize, Deserialize)]
pub(crate) struct Registration {
    pub(crate) url: String,
    pub(crate) api_key: String,
    pub(crate) models: Vec<ModelInfo>,
}

pub(crate) fn endpoint(value: &str) -> Result<Url> {
    let mut url = Url::parse(value).context("Expected an absolute HTTP(S) server URL")?;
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

pub(crate) fn spawn_worker_registration(
    state: AppState,
) -> Result<Option<tokio::task::JoinHandle<()>>> {
    let Some(master) = std::env::var("RUNE_MASTER_URL")
        .ok()
        .filter(|v| !v.is_empty())
    else {
        return Ok(None);
    };
    let target = endpoint(&master)?.join(REGISTRATION_PATH)?;
    let url = endpoint(&std::env::var("RUNE_WORKER_URL").context("Set RUNE_WORKER_URL")?)?;
    let secret = std::env::var(REGISTRATION_KEY).context("Set RUNE_REGISTRATION_KEY")?;
    ensure!(!secret.trim().is_empty(), "RUNE_REGISTRATION_KEY is empty");
    ensure!(
        state.config().server.effective_api_key().is_some(),
        "Worker registration requires a worker API key"
    );
    let client = Arc::new(
        reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .no_proxy()
            .timeout(Duration::from_secs(
                defaults().registry.connect_timeout_seconds,
            ))
            .build()?,
    );

    Ok(Some(tokio::spawn(async move {
        let mut ticks = tokio::time::interval(Duration::from_secs(
            defaults().worker_heartbeat_seconds.get(),
        ));
        ticks.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            ticks.tick().await;
            let registration = {
                let config = state.config();
                config
                    .server
                    .effective_api_key()
                    .map(|api_key| Registration {
                        url: url.to_string(),
                        api_key,
                        models: config
                            .models
                            .iter()
                            .filter(|model| local_model_files_present(model))
                            .map(|model| model_config_to_info(model, &[], &[], None, None))
                            .collect(),
                    })
            };
            if let Some(registration) = registration {
                match client
                    .post(target.clone())
                    .bearer_auth(&secret)
                    .json(&registration)
                    .send()
                    .await
                {
                    Ok(response) if response.status().is_success() => {}
                    Ok(response) => {
                        tracing::warn!(status = %response.status(), "Master rejected worker registration")
                    }
                    Err(_) => tracing::warn!("Could not reach the configured Rune Infer master"),
                }
            }
        }
    })))
}
