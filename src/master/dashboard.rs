use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Result, ensure};
use ratatui::crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use ratatui::layout::{Constraint, Layout};
use ratatui::widgets::{Block, Borders, List, ListState, Paragraph, Wrap};
use reqwest::{Method, Url};
use serde_json::{Value, json};

use super::{Master, available_models, remove_expired};
use crate::config::defaults;

const MODELS: &str = "/v1/management/model-candidates";
const DOWNLOAD: &str = "/v1/management/model-download";
const ENGINES: &str = "/v1/management/engines";

#[derive(Clone, Copy, PartialEq)]
enum Page {
    Workers,
    Models,
    Engines,
}

struct Row {
    label: String,
    operation: Option<String>,
    body: Option<Value>,
}

struct Dashboard {
    page: Page,
    target: Option<Url>,
    selected: usize,
    worker_index: usize,
    rows: Vec<Row>,
    note: String,
    confirm: bool,
}

impl Dashboard {
    fn new() -> Self {
        Self {
            page: Page::Workers,
            target: None,
            selected: 0,
            worker_index: 0,
            rows: Vec::new(),
            note: String::new(),
            confirm: false,
        }
    }

    async fn open(&mut self, master: &Master, target: Url, page: Page) -> Result<()> {
        let path = if page == Page::Models {
            MODELS
        } else {
            ENGINES
        };
        let response = request(master, &target, Method::GET, path, None).await?;
        let data: Value = response.json().await?;
        let items = if page == Page::Models {
            data.as_array()
        } else {
            data["engines"].as_array()
        };
        self.rows = items
            .into_iter()
            .flatten()
            .filter_map(|item| {
                if page == Page::Models {
                    let id = item.get("id")?.as_str()?;
                    let bytes = item.get("bytes")?.as_u64()?;
                    let name = item["name"].as_str().unwrap_or(id);
                    let revision = item.get("revision")?;
                    let manifest = item.get("manifest")?;
                    Some(Row {
                        label: format!("{name} [{id}] - {:.2} GiB", bytes as f64 / 1_073_741_824.0),
                        operation: Some(DOWNLOAD.into()),
                        body: Some(json!({"id":id,"revision":revision,"manifest":manifest})),
                    })
                } else {
                    let id = item.get("name")?.as_str()?;
                    let action = if item["installation_available"] == true {
                        Some("installation")
                    } else if item["update_available"] == true {
                        Some("update")
                    } else {
                        None
                    };
                    let name = item["display_name"].as_str().unwrap_or(id);
                    let version = item["version"]
                        .as_str()
                        .filter(|s| !s.is_empty())
                        .unwrap_or("unavailable");
                    Some(Row {
                        label: format!("{name} - {version}"),
                        operation: action.and_then(|action| engine_path(id, action)),
                        body: None,
                    })
                }
            })
            .collect();
        self.page = page;
        self.target = Some(target);
        self.selected = 0;
        self.note.clear();
        Ok(())
    }

    async fn operate(&mut self, master: &Master, method: Method) -> Result<()> {
        let Some(target) = self.target.as_ref() else {
            return Ok(());
        };
        let Some(choice) = self.rows.get(self.selected) else {
            return Ok(());
        };
        let Some(path) = choice.operation.as_deref() else {
            self.note = "This selection has no install or update action.".into();
            return Ok(());
        };
        let body = if method == Method::POST {
            choice.body.as_ref()
        } else {
            None
        };
        let response = request(master, target, method, path, body).await?;
        self.note = "Worker accepted the request".to_owned();
        if let Ok(status) = response.json::<Value>().await {
            self.note = status["error"]
                .as_str()
                .or_else(|| status["message"].as_str())
                .or_else(|| status["phase"].as_str())
                .unwrap_or("Worker accepted the request")
                .to_owned();
            if let Some(downloaded) = status["downloaded"].as_u64() {
                self.note
                    .push_str(&format!(" · {:.1} MiB", downloaded as f64 / 1_048_576.0));
            }
        }
        Ok(())
    }
}

fn engine_path(id: &str, action: &str) -> Option<String> {
    id.bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_')
        .then(|| format!("{ENGINES}/{id}/{action}"))
}

async fn request(
    master: &Master,
    target: &Url,
    method: Method,
    path: &str,
    body: Option<&Value>,
) -> Result<reqwest::Response> {
    let key = {
        let mut pool = master
            .workers
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        remove_expired(&mut pool);
        pool.get(target.as_str())
            .map(|worker| worker.api_key.clone())
            .ok_or_else(|| anyhow::anyhow!("This worker is no longer registered"))?
    };
    let mut request = master
        .client
        .request(method, target.join(path)?)
        .bearer_auth(key)
        .timeout(Duration::from_secs(
            defaults().registry.request_timeout_seconds,
        ));
    if let Some(body) = body {
        request = request.json(body);
    }
    let response = request.send().await?;
    ensure!(
        response.status().is_success(),
        "Worker returned {}",
        response.status()
    );
    Ok(response)
}

fn workers(master: &Master) -> Vec<(Url, String)> {
    let mut pool = master
        .workers
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    remove_expired(&mut pool);
    let mut rows: Vec<_> = pool
        .values()
        .map(|worker| {
            let target = worker.url.clone();
            let description = format!(
                "{}  ·  {} models  ·  {} active",
                worker.url,
                worker.models.len(),
                worker.active.load(std::sync::atomic::Ordering::Relaxed)
            );
            (target, description)
        })
        .collect();
    rows.sort_unstable_by(|a, b| a.0.as_str().cmp(b.0.as_str()));
    rows
}

pub(super) async fn run(master: Arc<Master>, address: SocketAddr) -> Result<()> {
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            ratatui::restore();
        }
    }
    let mut terminal = ratatui::init();
    let _restore = Restore;
    let mut ui = Dashboard::new();
    let mut ticks = tokio::time::interval(Duration::from_millis(150));
    loop {
        let entries = workers(&master);
        let labels: Vec<_> = if ui.page == Page::Workers {
            entries
                .iter()
                .map(|(_, description)| description.as_str())
                .collect()
        } else {
            ui.rows.iter().map(|row| row.label.as_str()).collect()
        };
        let selected = if ui.page == Page::Workers {
            &mut ui.worker_index
        } else {
            &mut ui.selected
        };
        *selected = (*selected).min(labels.len().saturating_sub(1));
        let title = match ui.page {
            Page::Workers => "Registered workers",
            Page::Models => "Worker model registry",
            Page::Engines => "Worker engines",
        };
        let help = if ui.confirm {
            "Enter confirms this operation on the selected worker · Esc cancels"
        } else {
            "↑↓ select · w workers · m models · e engines · i install/update · p progress · c cancel · q quit"
        };
        let models = available_models(&master);
        terminal.draw(|frame| {
            let areas = Layout::vertical([
                Constraint::Length(3),
                Constraint::Min(3),
                Constraint::Length(5),
            ])
            .split(frame.area());
            frame.render_widget(
                Paragraph::new(format!(
                    "Rune Infer Master  ·  {address}  ·  {} models",
                    models.len()
                ))
                .block(Block::default().borders(Borders::ALL)),
                areas[0],
            );
            let list_area = if ui.page == Page::Workers {
                let [workers_area, models_area] =
                    Layout::horizontal([Constraint::Percentage(50), Constraint::Percentage(50)])
                        .areas(areas[1]);
                let model_labels = models.values().map(|model| {
                    format!(
                        "{} · {}",
                        model.id,
                        model.locality.as_deref().unwrap_or("unknown")
                    )
                });
                frame.render_widget(
                    List::new(model_labels).block(Block::bordered().title("Routable models")),
                    models_area,
                );
                workers_area
            } else {
                areas[1]
            };
            let mut selection =
                ListState::default().with_selected((!labels.is_empty()).then_some(*selected));
            frame.render_stateful_widget(
                List::new(labels).highlight_symbol("› ").block(
                    Block::default()
                        .title(if ui.page == Page::Workers {
                            title.into()
                        } else {
                            format!("{title} · {}", ui.target.as_ref().unwrap())
                        })
                        .borders(Borders::ALL),
                ),
                list_area,
                &mut selection,
            );
            frame.render_widget(
                Paragraph::new(format!("{help}\n{}", ui.note))
                    .wrap(Wrap { trim: true })
                    .block(Block::default().borders(Borders::ALL)),
                areas[2],
            );
        })?;
        ticks.tick().await;
        if !event::poll(Duration::ZERO)? {
            continue;
        }
        let Event::Key(key) = event::read()? else {
            continue;
        };
        if key.kind != KeyEventKind::Press {
            continue;
        }
        if key.code == KeyCode::Char('q')
            || (key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL))
        {
            return Ok(());
        }
        let result = match key.code {
            KeyCode::Esc => {
                ui.confirm = false;
                Ok(())
            }
            KeyCode::Up if !ui.confirm => {
                *selected = selected.saturating_sub(1);
                Ok(())
            }
            KeyCode::Down if !ui.confirm => {
                *selected = selected.saturating_add(1);
                Ok(())
            }
            KeyCode::Char('w') if !ui.confirm => {
                ui.page = Page::Workers;
                ui.note.clear();
                Ok(())
            }
            KeyCode::Char('m' | 'e') if !ui.confirm => {
                if let Some((target, _)) = entries.into_iter().nth(ui.worker_index) {
                    ui.open(
                        &master,
                        target,
                        if key.code == KeyCode::Char('m') {
                            Page::Models
                        } else {
                            Page::Engines
                        },
                    )
                    .await
                } else {
                    ui.note = "Select a registered worker first.".into();
                    Ok(())
                }
            }
            KeyCode::Char('i') if ui.page != Page::Workers => {
                ui.confirm = true;
                Ok(())
            }
            KeyCode::Enter if ui.confirm => {
                ui.confirm = false;
                ui.operate(&master, Method::POST).await
            }
            KeyCode::Char('p') if !ui.confirm => ui.operate(&master, Method::GET).await,
            KeyCode::Char('c') if !ui.confirm => ui.operate(&master, Method::DELETE).await,
            _ => Ok(()),
        };
        if let Err(error) = result {
            ui.note = error.to_string();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::extract::Request;
    use axum::http::header;
    use axum::routing::any;
    use axum::{Json, Router};

    #[tokio::test]
    async fn controls_use_the_selected_workers_lease_and_reviewed_manifest() {
        let mut catalog = crate::ModelRegistry::default();
        catalog.server.api_key = Some("test-master".into());
        let master =
            super::super::create_master(catalog, Some("test-registration".into())).unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin = Url::parse(&format!("http://{}/", listener.local_addr().unwrap())).unwrap();
        let stub = Router::new().fallback(any(|request: Request| async move {
            assert_eq!(request.headers()[header::AUTHORIZATION], "Bearer test-worker");
            match (request.method().clone(), request.uri().path()) {
                (Method::GET, MODELS) => Json(json!([{
                    "id":"test-model", "name":"Test", "bytes":128, "revision":"rev", "manifest":"checked"
                }])),
                (Method::POST, DOWNLOAD) => {
                    let body = axum::body::to_bytes(request.into_body(), 4096).await.unwrap();
                    assert_eq!(serde_json::from_slice::<Value>(&body).unwrap(),
                        json!({"id":"test-model","revision":"rev","manifest":"checked"}));
                    Json(json!({"phase":"downloading"}))
                }
                (Method::GET, ENGINES) => Json(json!({
                    "engines":[{"name":"llama-cpp","installation_available":true}]
                })),
                (Method::POST, "/v1/management/engines/llama-cpp/installation") =>
                    Json(json!({"message":"installing"})),
                (Method::GET, "/v1/management/engines/llama-cpp/installation") =>
                    Json(json!({"message":"verifying"})),
                (Method::DELETE, "/v1/management/engines/llama-cpp/installation") =>
                    Json(json!({"message":"cancelled"})),
                _ => panic!("unexpected management request"),
            }
        }));
        let task = tokio::spawn(async move { axum::serve(listener, stub).await.unwrap() });
        master.workers.lock().unwrap().insert(
            origin.to_string(),
            super::super::Worker {
                url: origin.clone(),
                api_key: "test-worker".into(),
                models: Vec::new(),
                active: Arc::default(),
                expires: std::time::Instant::now() + Duration::from_secs(60),
            },
        );
        let mut dashboard = Dashboard::new();
        dashboard
            .open(&master, origin.clone(), Page::Models)
            .await
            .unwrap();
        dashboard.operate(&master, Method::POST).await.unwrap();
        assert_eq!(dashboard.note, "downloading");
        dashboard
            .open(&master, origin, Page::Engines)
            .await
            .unwrap();
        for (method, message) in [
            (Method::POST, "installing"),
            (Method::GET, "verifying"),
            (Method::DELETE, "cancelled"),
        ] {
            dashboard.operate(&master, method).await.unwrap();
            assert_eq!(dashboard.note, message);
        }
        master.workers.lock().unwrap().clear();
        assert!(
            dashboard
                .operate(&master, Method::POST)
                .await
                .unwrap_err()
                .to_string()
                .contains("no longer registered")
        );
        task.abort();
    }
}
