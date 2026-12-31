use super::{AppState, ModelExecutionGate, local_execution, provenance::ModelProvenance};
use crate::config::{EngineKind, ModelConfig, SpeechDialogueDefaults, defaults};
use crate::inference::{budget, engines::speech};
use anyhow::{Context, Result, bail, ensure};
use axum::extract::{
    State,
    ws::{Message, WebSocket, WebSocketUpgrade},
};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{process::Stdio, sync::Arc, time::Duration};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::time::{Instant, timeout};

const SAMPLE_RATE: u64 = 24_000;
const FRAME_SAMPLES: u64 = 3_200;
const SAMPLE_BYTES: usize = size_of::<i16>();
const FRAME_BYTES: usize = FRAME_SAMPLES as usize * SAMPLE_BYTES;
const WORKER_PROTOCOL: u64 = 4;

pub(crate) fn message_limit() -> usize {
    defaults().speech_dialogue.max_pending_frames * FRAME_BYTES * 2
}

pub(super) fn supports_model(model: &ModelConfig) -> bool {
    speech::requires_live_session(model)
        && model.tasks.iter().any(|task| task == speech::DIALOGUE_TASK)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SessionConfig {
    model: String,
    audio: Option<AudioConfig>,
    instructions: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AudioConfig {
    format: PcmFormat,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PcmFormat {
    #[serde(rename = "type")]
    kind: String,
    rate: u64,
}

#[derive(Deserialize)]
#[serde(tag = "type", deny_unknown_fields)]
enum ClientEvent {
    #[serde(rename = "session.start")]
    Start {
        event_id: Option<String>,
        session: SessionConfig,
    },
    #[serde(rename = "session.input_audio.append")]
    Append {
        #[serde(rename = "event_id")]
        _event_id: Option<String>,
        audio: String,
    },
    #[serde(rename = "session.close")]
    Close { event_id: Option<String> },
}

pub(super) async fn upgrade(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    ws: WebSocketUpgrade,
) -> Response {
    if state.config().server.effective_api_key().is_none()
        && headers.get(header::ORIGIN).is_some_and(|origin| {
            let authority = origin
                .to_str()
                .ok()
                .and_then(|value| value.parse::<axum::http::Uri>().ok());
            !authority
                .as_ref()
                .and_then(|uri| uri.authority())
                .is_some_and(|authority| {
                    headers
                        .get(header::HOST)
                        .and_then(|host| host.to_str().ok())
                        .is_some_and(|host| authority.as_str().eq_ignore_ascii_case(host))
                })
        })
    {
        return local_execution::error(
            StatusCode::FORBIDDEN,
            "origin_not_allowed",
            "Live dialogue WebSockets require the same origin for browser requests.",
        );
    }
    let limits = &defaults().speech_dialogue;
    let message_limit = message_limit();
    ws.max_message_size(message_limit)
        .max_frame_size(message_limit)
        .max_write_buffer_size(message_limit * 2)
        .on_upgrade(move |mut socket| async move {
            if let Err(error) = run(&mut socket, state, headers, limits).await {
                tracing::warn!(%error, "Live dialogue ended");
            }
        })
        .into_response()
}

async fn receive(socket: &mut WebSocket) -> Result<Option<ClientEvent>> {
    while let Some(message) = socket.recv().await {
        match message? {
            Message::Text(text) => return Ok(Some(serde_json::from_str(&text)?)),
            Message::Close(_) => return Ok(None),
            Message::Ping(_) | Message::Pong(_) => {}
            Message::Binary(_) => bail!("Live dialogue expects JSON text events"),
        }
    }
    Ok(None)
}

async fn emit(socket: &mut WebSocket, event: Value, limits: &SpeechDialogueDefaults) -> Result<()> {
    timeout(
        Duration::from_secs(limits.io_timeout_seconds),
        socket.send(Message::Text(event.to_string().into())),
    )
    .await??;
    Ok(())
}

async fn reject(
    socket: &mut WebSocket,
    kind: &str,
    code: &str,
    message: &str,
    limits: &SpeechDialogueDefaults,
) -> Result<()> {
    emit(
        socket,
        json!({
            "type": "error", "event_id": event_id(),
            "error": { "type": kind, "code": code, "message": message }
        }),
        limits,
    )
    .await
}

fn event_id() -> String {
    format!("evt_{}", crate::setup::generate_api_key())
}

async fn run(
    socket: &mut WebSocket,
    state: Arc<AppState>,
    headers: HeaderMap,
    limits: &SpeechDialogueDefaults,
) -> Result<()> {
    let incoming = timeout(
        Duration::from_secs(limits.idle_timeout_seconds),
        receive(socket),
    )
    .await;
    let Ok(Ok(Some(ClientEvent::Start {
        event_id: start_id,
        session,
    }))) = incoming
    else {
        return reject(
            socket,
            "invalid_request_error",
            "invalid_session_start",
            "Send session.start with the model and optional 24 kHz PCM format.",
            limits,
        )
        .await;
    };
    if session
        .audio
        .as_ref()
        .is_some_and(|audio| audio.format.kind != "audio/pcm" || audio.format.rate != SAMPLE_RATE)
    {
        return reject(
            socket,
            "invalid_request_error",
            "unsupported_audio_format",
            "Dialogue requires 24 kHz mono PCM16 little-endian audio.",
            limits,
        )
        .await;
    }
    let Ok(gate) = ModelExecutionGate::enter(&state, &headers, &session.model) else {
        return reject(
            socket,
            "invalid_request_error",
            "model_unavailable",
            "The requested model cannot be selected.",
            limits,
        )
        .await;
    };
    let model = &gate.model_config;
    if !supports_model(model) {
        return reject(
            socket,
            "invalid_request_error",
            "model_not_supported",
            "Select a configured local speech.cpp dialogue model.",
            limits,
        )
        .await;
    }
    if gate.is_background || headers.contains_key("x-no-swap") {
        return reject(
            socket,
            "invalid_request_error",
            "live_requires_foreground_load",
            "Live dialogue starts a dedicated foreground worker.",
            limits,
        )
        .await;
    }
    let Some(reservation) = state
        .inference
        .try_reserve_engine_update(EngineKind::SpeechCpp)
    else {
        return reject(
            socket,
            "server_error",
            "dialogue_busy",
            "The speech.cpp engine or model loader is already busy.",
            limits,
        )
        .await;
    };
    let model_path = model.model_path.clone();
    let ratio = state.config().server.vram_budget_ratio;
    let headroom = limits.vram_headroom_mib * 1024 * 1024;
    let check = tokio::task::spawn_blocking(move || -> Result<_> {
        let path = std::fs::canonicalize(model_path)?;
        ensure!(
            path.is_absolute()
                && path.is_file()
                && path
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf")),
            "Installed dialogue GGUF is missing"
        );
        let available = if cfg!(target_os = "linux") {
            budget::detect_available_system_ram()
                .context("Cannot measure available system memory")?
        } else {
            let (total, used) = budget::detect_total_gpu_vram()
                .zip(budget::detect_used_gpu_vram())
                .context("Cannot measure available GPU memory")?;
            ((total as f64 * ratio.clamp(0.0, 1.0)) as u64).saturating_sub(used)
        };
        ensure!(
            std::fs::metadata(&path)?.len().saturating_add(headroom) <= available,
            "Insufficient memory for dialogue"
        );
        Ok((speech::dialogue_binary()?, path))
    })
    .await?;
    let (binary, path) = match check {
        Ok(paths) => paths,
        Err(error) => {
            tracing::warn!(%error, "Dialogue preflight failed");
            return reject(
                socket,
                "server_error",
                "dialogue_unavailable",
                "Check the installed model, speech.cpp engine, and available GPU memory.",
                limits,
            )
            .await;
        }
    };
    let mut command = Command::new(binary);
    command
        .arg("worker")
        .arg(path)
        .args([
            "--device",
            if cfg!(target_os = "linux") {
                "cpu"
            } else {
                "gpu"
            },
        ])
        .env("SPEECH_NO_UPDATE_CHECK", "1")
        .kill_on_drop(true)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    #[cfg(windows)]
    command.creation_flags(0x08000000);
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(error) => {
            tracing::warn!(%error, "Failed to start speech.cpp");
            return reject(
                socket,
                "server_error",
                "dialogue_unavailable",
                "Failed to start the installed speech.cpp engine.",
                limits,
            )
            .await;
        }
    };
    let result = drive(
        socket,
        &mut child,
        session,
        ModelProvenance::from(model),
        start_id,
        limits,
    )
    .await;
    let _ = child.kill().await;
    drop(reservation);
    match result {
        Ok(Some(event)) => {
            emit(socket, event, limits).await?;
            let _ = timeout(
                Duration::from_secs(limits.io_timeout_seconds),
                socket.send(Message::Close(None)),
            )
            .await;
            Ok(())
        }
        Ok(None) => Ok(()),
        Err(error) => {
            let _ = reject(
                socket,
                "server_error",
                "dialogue_interrupted",
                "The live dialogue ended before it finished.",
                limits,
            )
            .await;
            Err(error)
        }
    }
}

type WorkerOutput = Lines<BufReader<ChildStdout>>;

async fn worker_event(output: &mut WorkerOutput) -> Result<Value> {
    let line = output
        .next_line()
        .await?
        .context("speech.cpp closed its output")?;
    Ok(serde_json::from_str(&line)?)
}

async fn worker_send(
    input: &mut ChildStdin,
    message: Value,
    limits: &SpeechDialogueDefaults,
) -> Result<()> {
    let mut line = serde_json::to_vec(&message)?;
    line.push(b'\n');
    timeout(
        Duration::from_secs(limits.io_timeout_seconds),
        input.write_all(&line),
    )
    .await??;
    Ok(())
}

async fn drive(
    socket: &mut WebSocket,
    child: &mut Child,
    session: SessionConfig,
    provenance: ModelProvenance<'_>,
    start_id: Option<String>,
    limits: &SpeechDialogueDefaults,
) -> Result<Option<Value>> {
    let mut input = child.stdin.take().context("Missing speech.cpp stdin")?;
    let mut output =
        BufReader::new(child.stdout.take().context("Missing speech.cpp stdout")?).lines();
    let ready = tokio::select! {
        result = timeout(Duration::from_secs(limits.startup_timeout_seconds), worker_event(&mut output)) => result??,
        incoming = receive(socket) => {
            if incoming?.is_none() { return Ok(None); }
            bail!("Wait for session.started before sending audio");
        }
    };
    ensure!(
        ready["type"] == "ready"
            && ready["protocol"] == WORKER_PROTOCOL
            && ready["model"]["task"] == "dialogue"
            && ready["model"]["sample_rate"] == SAMPLE_RATE
            && ready["model"]["frame_samples"] == FRAME_SAMPLES,
        "Unexpected speech.cpp worker profile"
    );
    let id = format!("live_{}", crate::setup::generate_api_key());
    let mut start = json!({"type":"dialogue","id":id,"sample_rate":SAMPLE_RATE,
        "max_seconds":limits.session_seconds,"language":limits.language});
    if let Some(instructions) = &session.instructions {
        start["persona"] = json!(instructions);
    }
    worker_send(&mut input, start, limits).await?;
    let expires_at = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_secs()
        + limits.session_seconds;
    let config = active_session(&id, session, provenance, expires_at);
    emit(socket, json!({"type":"session.started","event_id":event_id(),"client_event_id":start_id,"session":config}), limits).await?;
    let expires = Instant::now() + Duration::from_secs(limits.session_seconds);
    let mut idle = Instant::now() + Duration::from_secs(limits.idle_timeout_seconds);
    let mut submitted = 0usize;
    let mut frames = 0u64;
    let mut sequence = 0;
    let mut closing = None;
    loop {
        tokio::select! {
            incoming = receive(socket), if closing.is_none() => match incoming {
                Ok(Some(ClientEvent::Append { audio, .. })) => {
                    let acknowledged = frames.saturating_sub(1u64) as usize * FRAME_BYTES;
                    let decoded = STANDARD.decode(&audio);
                    if let Ok(bytes) = decoded
                        && !bytes.is_empty() && bytes.len() % SAMPLE_BYTES == 0
                    {
                        if submitted.saturating_sub(acknowledged) + bytes.len() > limits.max_pending_frames * FRAME_BYTES {
                            reject(socket, "invalid_request_error", "audio_backpressure",
                                "The live audio queue is full. Send audio at the playback rate.", limits).await?;
                        } else {
                            worker_send(&mut input, json!({"type":"chunk","id":id,"seq":sequence,"pcm":audio}), limits).await?;
                            sequence += 1;
                            submitted += bytes.len();
                            idle = Instant::now() + Duration::from_secs(limits.idle_timeout_seconds);
                        }
                    } else {
                        reject(socket, "invalid_request_error", "invalid_audio_chunk",
                            "Send nonempty base64 PCM16 audio.", limits).await?;
                    }
                }
                Ok(Some(ClientEvent::Close { event_id })) => {
                    worker_send(&mut input, json!({"type":"hang_up","id":id}), limits).await?;
                    idle = Instant::now() + Duration::from_secs(limits.io_timeout_seconds);
                    closing = Some(event_id);
                }
                Ok(None) => return Ok(None),
                _ => reject(socket, "invalid_request_error", "unsupported_live_event",
                    "Use session.input_audio.append or session.close.", limits).await?,
            },
            event = worker_event(&mut output) => {
                let event = event?;
                ensure!(event["id"] == id, "Unexpected speech.cpp conversation ID");
                match event["type"].as_str() {
                    Some("chunk") => {
                        ensure!(event["seq"] == frames, "Unexpected speech.cpp frame index");
                        let pcm = event["pcm"].as_str().context("Missing dialogue audio")?;
                        emit(socket, json!({"type":"session.output_audio.delta","delta":pcm}), limits).await?;
                        if let Some(text) = event["text"].as_str().filter(|text| !text.is_empty()) {
                            let time = |frame| frame * FRAME_SAMPLES * 1000 / SAMPLE_RATE;
                            emit(socket, json!({"type":"session.output_transcript.delta","event_id":event_id(),
                                "delta":text,"start_ms":time(frames),"end_ms":time(frames+1)}), limits).await?;
                        }
                        frames += 1;
                    }
                    Some("end") => return Ok(Some(closed_event(config, "close_requested", closing.flatten(), frames))),
                    Some("progress") => {}
                    _ => bail!("speech.cpp reported a dialogue error"),
                }
            }
            _ = tokio::time::sleep_until(expires.min(idle)) => {
                let reason = if Instant::now() >= expires { "expired" } else { "connection_lost" };
                return Ok(Some(closed_event(config, reason, closing.flatten(), frames)));
            }
        }
    }
}

fn active_session(
    id: &str,
    session: SessionConfig,
    provenance: ModelProvenance<'_>,
    expires_at: u64,
) -> Value {
    json!({
        "id": id, "model": session.model, "status": "active", "provenance": provenance,
        "instructions": session.instructions, "audio": {"format": {"type": "audio/pcm", "rate": SAMPLE_RATE}},
        "expires_at": expires_at
    })
}

fn closed_event(
    mut session: Value,
    reason: &str,
    client_event_id: Option<String>,
    frames: u64,
) -> Value {
    session["status"] = json!("closed");
    json!({"type":"session.closed","event_id":event_id(),"client_event_id":client_event_id,
        "reason":reason,"session":session,"usage":{"seconds":frames as f64 * FRAME_SAMPLES as f64 / SAMPLE_RATE as f64}})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_session_attributes_the_resolved_model_through_close() {
        let entry: crate::schema::ModelEntry = serde_json::from_value(json!({
            "id": "fixture", "name": "Fixture", "local": {"path": "fixture.gguf"},
            "engine": ["speech-cpp"], "tasks": ["audio-to-audio"]
        }))
        .unwrap();
        let model = ModelConfig::try_from(entry).unwrap();
        let request = SessionConfig {
            model: "voice-role".into(),
            audio: None,
            instructions: None,
        };
        let open = active_session("live_test", request, ModelProvenance::from(&model), 42);
        assert_eq!(open["model"], "voice-role");
        assert_eq!(
            open["provenance"],
            json!({"model":"fixture","execution":"local","provider":"local"})
        );
        let closed = closed_event(open.clone(), "close_requested", None, 2);
        assert_eq!(closed["session"]["provenance"], open["provenance"]);
        assert_eq!(closed["session"]["status"], "closed");
    }
}
