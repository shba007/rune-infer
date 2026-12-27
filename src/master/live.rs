use std::sync::Arc;
use std::time::Duration;

use anyhow::{Result, ensure};
use axum::extract::State;
use axum::extract::ws::{CloseFrame, Message, WebSocket, WebSocketUpgrade};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::Response;
use futures_util::SinkExt;
use serde_json::json;
use tokio::time::timeout;
use tokio_stream::StreamExt;
use tokio_tungstenite::{WebSocketStream, tungstenite as ws};

use super::{Master, RELAY_HEADER, Relay, api_error, has_key, unauthorized, worker_for};
use crate::config::defaults;

pub(super) async fn upgrade(
    State(master): State<Arc<Master>>,
    headers: HeaderMap,
    upgrade: WebSocketUpgrade,
) -> Response {
    if !has_key(&headers, &master.api_key) {
        return unauthorized();
    }
    if headers.contains_key(RELAY_HEADER) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "relay_loop",
            "A master cannot relay to another master",
        );
    }
    if headers.contains_key("x-rune-local-only") {
        return api_error(
            StatusCode::BAD_REQUEST,
            "local_only_unavailable",
            "A master cannot run models on this device",
        );
    }
    let sensitive = match super::route::sensitive(&headers) {
        Ok(sensitive) => sensitive,
        Err(response) => return *response,
    };
    let limit = crate::api::live::message_limit();
    upgrade
        .max_message_size(limit)
        .max_frame_size(limit)
        .max_write_buffer_size(limit * 2)
        .on_upgrade(move |socket| relay(master, socket, sensitive))
}

async fn relay(master: Arc<Master>, mut socket: WebSocket, sensitive: bool) {
    let limits = &defaults().speech_dialogue;
    let idle = Duration::from_secs(limits.idle_timeout_seconds);
    let io = Duration::from_secs(limits.io_timeout_seconds);
    let Ok(Some(Ok(Message::Text(start)))) = timeout(idle, socket.recv()).await else {
        return;
    };
    let event = serde_json::from_str::<serde_json::Value>(&start).unwrap_or_default();
    let selected = event
        .get("type")
        .filter(|kind| *kind == "session.start")
        .and_then(|_| event.pointer("/session/model"))
        .and_then(serde_json::Value::as_str)
        .and_then(|model| {
            worker_for(&master, model, true, &|url| {
                !sensitive || master.is_private(url)
            })
        });
    let Some(worker) = selected else {
        emit_error(
            &mut socket,
            io,
            "model_unavailable",
            "Send session.start with a model available on a worker",
        )
        .await;
        return;
    };
    let opened = timeout(io, open_worker(&master.client, &worker, true)).await;
    let Ok(Ok(mut upstream)) = opened else {
        if let Ok(Err(error)) = opened
            && error
                .downcast_ref::<reqwest::Error>()
                .is_some_and(reqwest::Error::is_connect)
        {
            super::disconnect(&master, &worker);
        }
        emit_error(
            &mut socket,
            io,
            "worker_unavailable",
            "Could not open the selected worker's live session",
        )
        .await;
        return;
    };
    if !matches!(
        timeout(
            io,
            upstream.send(ws::Message::Text(start.to_string().into()))
        )
        .await,
        Ok(Ok(()))
    ) {
        return;
    }
    loop {
        tokio::select! {
            client = socket.recv() => {
                let Some(Ok(client)) = client else { break };
                let (message, closing) = match client {
                    Message::Text(text) => (ws::Message::Text(text.to_string().into()), false),
                    Message::Binary(data) => (ws::Message::Binary(data), false),
                    Message::Close(frame) => (ws::Message::Close(frame.map(|frame| ws::protocol::CloseFrame {
                        code: frame.code.into(), reason: frame.reason.to_string().into(),
                    })), true),
                    Message::Ping(_) | Message::Pong(_) => continue,
                };
                if !matches!(timeout(io, upstream.send(message)).await, Ok(Ok(()))) || closing {
                    break;
                }
            }
            upstream = upstream.next() => {
                // Ending without a close frame means the worker was lost. Nothing is replayed.
                let Some(Ok(upstream)) = upstream else {
                    emit_error(
                        &mut socket,
                        io,
                        "worker_disconnected",
                        "The worker disconnected during the live session",
                    )
                    .await;
                    break;
                };
                let (message, closing) = match upstream {
                    ws::Message::Text(text) => (Message::Text(text.to_string().into()), false),
                    ws::Message::Binary(data) => (Message::Binary(data), false),
                    ws::Message::Close(frame) => (Message::Close(frame.map(|frame| CloseFrame {
                        code: frame.code.into(), reason: frame.reason.to_string().into(),
                    })), true),
                    ws::Message::Ping(_) | ws::Message::Pong(_) | ws::Message::Frame(_) => continue,
                };
                if !matches!(timeout(io, socket.send(message)).await, Ok(Ok(()))) || closing {
                    break;
                }
            }
        }
    }
}

pub(super) async fn open_worker(
    client: &reqwest::Client,
    worker: &Relay,
    relay: bool,
) -> Result<WebSocketStream<reqwest::Upgraded>> {
    let url = worker.url.join("/v1/live/sessions")?;
    let key = ws::handshake::client::generate_key();
    let accept = ws::handshake::derive_accept_key(key.as_bytes());
    let mut request = client
        .get(url)
        .version(reqwest::Version::HTTP_11)
        .bearer_auth(&worker.api_key)
        .header(header::CONNECTION, "Upgrade")
        .header(header::UPGRADE, "websocket")
        .header("sec-websocket-version", "13")
        .header("sec-websocket-key", key);
    if relay {
        request = request.header(RELAY_HEADER, "1");
    }
    let response = request.send().await?;
    ensure!(
        response.status() == StatusCode::SWITCHING_PROTOCOLS
            && response
                .headers()
                .get("sec-websocket-accept")
                .and_then(|v| v.to_str().ok())
                == Some(accept.as_str()),
        "Worker rejected WebSocket upgrade"
    );
    Ok(WebSocketStream::from_raw_socket(
        response.upgrade().await?,
        ws::protocol::Role::Client,
        None,
    )
    .await)
}

async fn emit_error(socket: &mut WebSocket, io: Duration, code: &str, message: &str) {
    let text = json!({"type":"error","error":{"type":"invalid_request_error","code":code,"message":message}});
    let _ = timeout(io, socket.send(Message::Text(text.to_string().into()))).await;
}
