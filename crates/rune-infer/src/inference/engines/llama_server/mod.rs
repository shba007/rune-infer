pub(crate) mod audio;
pub mod install;
pub(crate) mod keyhole;
pub mod tools;

use crate::inference::process::{ProcessGuard, spawn_resident};
use crate::inference::traits::InferenceEngine;
use crate::inference::types::{InferenceOutput, InferenceTaskRequest, InferenceTaskResponse};
use crate::types::{
    DetectObjectsResponse, DetectObjectsUsage, DetectionBboxPixels, DetectionBox, DetectionItem,
    ImageCaptionResponse, Usage,
};
use base64::Engine;
use sha2::{Digest, Sha256};
use std::error::Error;
use std::io::BufRead;
use std::net::TcpListener;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub(crate) const STREAM_ERROR_PREFIX: &str = "llama-server stream error:";
pub(crate) const UPSTREAM_HTTP_ERROR_PREFIX: &str = "llama-server upstream HTTP status:";
pub(crate) const INVALID_TOOL_OUTPUT: &str = "Model returned invalid tool call arguments";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuntimeFlavor {
    Upstream,
    Prism,
    Vulkan,
    Decision,
}

#[derive(Default, Debug, Clone)]
struct ToolCallAccumulator {
    id: String,
    name: String,
    arguments: String,
}

fn upstream_usage(value: &serde_json::Value) -> Option<Usage> {
    let usage = value.get("usage")?;
    let prompt = u32::try_from(usage.get("prompt_tokens")?.as_u64()?).ok()?;
    let output = u32::try_from(usage.get("completion_tokens")?.as_u64()?).ok()?;
    let mut result = Usage::new(prompt, output);
    result.prompt_tokens_details = usage
        .get("prompt_tokens_details")
        .and_then(|details| serde_json::from_value(details.clone()).ok());
    Some(result)
}

fn finish_chat(
    text: String,
    native_calls: Option<serde_json::Value>,
    has_tools: bool,
    finish_reason: Option<&str>,
    usage: Usage,
    max_tokens: usize,
) -> Result<InferenceOutput, Box<dyn Error>> {
    let marker = has_tools.then(|| text.find("<tool_call>")).flatten();
    let incomplete = || InferenceTaskResponse::TruncatedText {
        partial_text: text[..marker.unwrap_or(text.len())].trim_end().to_owned(),
    };
    let response = if finish_reason == Some("length") {
        incomplete()
    } else {
        let from_native = native_calls.is_some();
        let candidate = native_calls
            .map(|calls| ((!text.is_empty()).then(|| text.clone()), calls))
            .or_else(|| {
                has_tools
                    .then(|| tools::extract_tool_calls(&text))
                    .flatten()
            });
        match candidate {
            Some((content, tool_calls))
                if crate::api::chat::tools::convert_to_tool_calls(&tool_calls, 0).is_some() =>
            {
                InferenceTaskResponse::ToolCall {
                    content,
                    tool_calls,
                }
            }
            _ if from_native || marker.is_some() || finish_reason == Some("tool_calls") => {
                if usage.completion_tokens as usize >= max_tokens {
                    incomplete()
                } else {
                    return Err(INVALID_TOOL_OUTPUT.into());
                }
            }
            _ => InferenceTaskResponse::Text(text),
        }
    };
    Ok(InferenceOutput { response, usage })
}

fn tool_diagnostic(result: &serde_json::Value) -> serde_json::Value {
    let choice = &result["choices"][0];
    let message = &choice["message"];
    tool_diagnostic_fields(
        choice["finish_reason"].as_str(),
        message["tool_calls"].as_array().map_or(0, Vec::len),
        message["content"].as_str().unwrap_or_default(),
        message["reasoning_content"]
            .as_str()
            .is_some_and(|s| !s.is_empty()),
    )
}

fn tool_diagnostic_fields(
    finish_reason: Option<&str>,
    native_tool_calls: usize,
    content: &str,
    has_reasoning: bool,
) -> serde_json::Value {
    let finish = match finish_reason {
        Some("stop") => "stop",
        Some("tool_calls") => "tool_calls",
        Some("length") => "length",
        _ => "other",
    };
    serde_json::json!({
        "finish_reason": finish,
        "native_tool_calls": native_tool_calls,
        "has_content": !content.is_empty(),
        "has_tool_call_marker": content.contains("<tool_call>"),
        "has_reasoning": has_reasoning,
    })
}

fn record_tool_diagnostic(diagnostic: &serde_json::Value) {
    use std::io::Write;

    let Some(path) = std::env::var_os("RUNE_INFER_TOOL_DIAGNOSTICS") else {
        return;
    };
    if !std::path::Path::new(&path).is_absolute() {
        return;
    }
    if let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    {
        let _ = writeln!(file, "{diagnostic}");
    }
}

pub struct LlamaServerEngine {
    id: String,
    context_limit: u32,
    inventory_name: Option<&'static str>,
    port: u16,
    client: crate::inference::process::SafeBlockingClient,
    _process: Arc<Mutex<ProcessGuard>>,
}

pub(in crate::inference) fn cli_option<'a>(
    extras: &'a str,
    long: &str,
    short: &str,
) -> Option<&'a str> {
    let mut args = extras.split_whitespace();
    while let Some(arg) = args.next() {
        if arg == long || arg == short {
            return Some(args.next().unwrap_or(""));
        }
        if let Some((flag, value)) = arg.split_once('=')
            && (flag == long || flag == short)
        {
            return Some(value);
        }
    }
    None
}

pub(in crate::inference) fn default_kv_cache_type(flash: Option<&str>) -> Option<&'static str> {
    (flash != Some("off")).then(|| crate::config::defaults().llama_kv_cache_type.as_str())
}

fn configure_kv_cache(cmd: &mut Command, extras: &str, gpu_layers: u32) {
    let flash = cli_option(extras, "--flash-attn", "-fa");
    let default_cache = default_kv_cache_type(flash);
    let key = cli_option(extras, "--cache-type-k", "-ctk");
    let value = cli_option(extras, "--cache-type-v", "-ctv");
    if flash.is_none() && (gpu_layers > 0 || (default_cache.is_some() && value.is_none())) {
        cmd.args(["-fa", "on"]);
    }
    if let Some(cache_type) = default_cache {
        if key.is_none() {
            cmd.args(["--cache-type-k", cache_type]);
        }
        if value.is_none() {
            cmd.args(["--cache-type-v", cache_type]);
        }
    }
}

impl LlamaServerEngine {
    pub fn new(
        id: String,
        model_path: impl AsRef<Path>,
        mmproj_path: Option<impl AsRef<Path>>,
        mtp_path: Option<impl AsRef<Path>>,
        n_ctx: Option<u32>,
        n_gpu_layers: Option<u32>,
        mtp_heads: Option<u32>,
        extra_args: Option<String>,
        flavor: RuntimeFlavor,
    ) -> Result<Self, Box<dyn Error>> {
        let context_limit = n_ctx
            .filter(|&tokens| tokens > 0)
            .ok_or("Set a positive local.context_length in catalog.json or run model setup")?;
        let bin_path = install::resolve_binary(flavor, false)?;
        let inventory_name = install::unsloth_binary(&bin_path).then_some(install::UNSLOTH_NAME);
        let port = Self::find_free_port()?;

        tracing::info!(
            "[LlamaServerEngine] Launching managed {} ({:?}) for '{}' on port {}...",
            crate::engine_inventory::display_name(inventory_name.unwrap_or(
                if flavor == RuntimeFlavor::Prism {
                    "llama-server-prism"
                } else {
                    "llama-server"
                }
            )),
            flavor,
            id,
            port
        );

        let mut cmd = Command::new(&bin_path);
        crate::inference::process::no_window(&mut cmd);
        crate::embedding::configure_child(&mut cmd, &bin_path);

        cmd.arg("-m")
            .arg(model_path.as_ref())
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(port.to_string())
            .arg("-ngl")
            .arg(n_gpu_layers.unwrap_or(99).to_string())
            .arg("--jinja");

        let extras_str = extra_args.as_deref().unwrap_or("");
        configure_kv_cache(&mut cmd, extras_str, n_gpu_layers.unwrap_or(99));
        if !extras_str.contains("-np") && !extras_str.contains("--parallel") {
            cmd.arg("--parallel").arg("1");
        }

        cmd.stdout(Stdio::null()).stderr(Stdio::piped());

        if let Some(ref mmproj) = mmproj_path {
            let path = mmproj.as_ref();
            if path.exists() {
                cmd.arg("--mmproj").arg(path);
            }
        }

        if let Some(ref mtp) = mtp_path {
            let path = mtp.as_ref();
            if path.exists() {
                let heads = mtp_heads.unwrap_or(2).max(1);
                cmd.arg("--spec-draft-model").arg(path);
                cmd.arg("--spec-type").arg("draft-mtp");
                cmd.arg("--spec-draft-n-max").arg(heads.to_string());
            }
        } else if let Some(heads) = mtp_heads {
            if heads > 0 {
                cmd.arg("--spec-type").arg("draft-mtp");
                cmd.arg("--spec-draft-n-max").arg(heads.to_string());
            }
        }

        if let Some(extras) = extra_args {
            for arg in extras.split_whitespace() {
                cmd.arg(arg);
            }
        }
        if n_gpu_layers == Some(0) {
            cmd.args(["--device", "none", "-ngl", "0"]);
        }
        cmd.arg("-c").arg(context_limit.to_string());

        Self::start_chat_server(cmd, &bin_path, id, context_limit, inventory_name, port)
    }

    fn start_chat_server(
        cmd: Command,
        bin_path: &Path,
        id: String,
        context_limit: u32,
        inventory_name: Option<&'static str>,
        port: u16,
    ) -> Result<Self, Box<dyn Error>> {
        let label = inventory_name.unwrap_or("llama-server");
        let mut child = spawn_resident(cmd).map_err(|e| {
            format!(
                "Failed to spawn {label} binary at '{}': {e}",
                bin_path.display()
            )
        })?;

        let stderr_pipe = child.stderr.take();
        let last_stderr_lines = Arc::new(Mutex::new(Vec::new()));
        if let Some(pipe) = stderr_pipe {
            let lines_clone = last_stderr_lines.clone();
            let label = format!("{label}-{id}");
            std::thread::spawn(move || {
                let reader = std::io::BufReader::new(pipe);
                for line in reader.lines().map_while(Result::ok) {
                    tracing::info!(target: "llama_server", "[{}] {}", label, line);
                    let mut l = lines_clone.lock().unwrap();
                    if l.len() >= 50 {
                        l.remove(0);
                    }
                    l.push(line);
                }
            });
        }

        let guard = ProcessGuard::try_new(child, format!("{label}-{id}"))?;
        Self::wait_for_server(
            port,
            &guard,
            &last_stderr_lines,
            if label == "keyhole" {
                "/v1/models"
            } else {
                "/health"
            },
        )?;

        let client = reqwest::blocking::Client::builder()
            .tcp_nodelay(true)
            .pool_max_idle_per_host(10)
            .timeout(Duration::from_secs(300))
            .build()?;

        Ok(Self {
            id,
            context_limit,
            inventory_name,
            port,
            client: crate::inference::process::SafeBlockingClient::new(client),
            _process: guard,
        })
    }

    fn find_free_port() -> Result<u16, Box<dyn Error>> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        Ok(listener.local_addr()?.port())
    }

    fn wait_for_server(
        port: u16,
        guard_mutex: &Arc<Mutex<ProcessGuard>>,
        stderr_lines: &Arc<Mutex<Vec<String>>>,
        probe: &str,
    ) -> Result<(), Box<dyn Error>> {
        let start = Instant::now();
        // Large weights load slowly from Docker bind mounts. An engine that exits is caught below.
        let timeout = Duration::from_secs(
            crate::config::defaults()
                .llama_startup_timeout_seconds
                .get(),
        );

        while start.elapsed() < timeout {
            if let Ok(mut guard) = guard_mutex.try_lock() {
                if let Ok(Some(status)) = guard.try_wait() {
                    let logs = stderr_lines.lock().unwrap().join("\n");
                    return Err(
                        format!("Server terminated prematurely with {status}: {logs}").into(),
                    );
                }
            }
            if crate::inference::process::http_probe_success(port, probe) {
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(500));
        }
        Err(format!(
            "Timed out after {} seconds waiting for managed llama-server",
            timeout.as_secs()
        )
        .into())
    }

    pub fn release_slots_tcp(port: u16) {
        if let Some(slot_ids) = Self::query_slot_ids_tcp(port) {
            for id in slot_ids {
                Self::send_slot_release_tcp(port, id);
            }
        } else {
            Self::send_slot_release_tcp(port, 0);
        }
    }

    fn query_slot_ids_tcp(port: u16) -> Option<Vec<u64>> {
        let addr: std::net::SocketAddr = format!("127.0.0.1:{port}").parse().ok()?;
        let mut stream =
            std::net::TcpStream::connect_timeout(&addr, Duration::from_millis(200)).ok()?;
        let _ = stream.set_read_timeout(Some(Duration::from_millis(300)));
        let _ = stream.set_write_timeout(Some(Duration::from_millis(200)));

        use std::io::{Read, Write};
        let req =
            format!("GET /slots HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n");
        stream.write_all(req.as_bytes()).ok()?;
        let _ = stream.flush();

        let mut response = Vec::new();
        stream.read_to_end(&mut response).ok()?;

        let body_offset = response.windows(4).position(|w| w == b"\r\n\r\n")? + 4;
        let body = &response[body_offset..];
        let slots: serde_json::Value = serde_json::from_slice(body).ok()?;
        let arr = slots.as_array()?;
        let mut ids = Vec::new();
        for s in arr {
            if let Some(id) = s.get("id").and_then(|v| v.as_u64()) {
                ids.push(id);
            }
        }
        if ids.is_empty() { None } else { Some(ids) }
    }

    fn send_slot_release_tcp(port: u16, slot_id: u64) {
        let Ok(addr) = format!("127.0.0.1:{port}").parse::<std::net::SocketAddr>() else {
            return;
        };
        let Ok(mut stream) =
            std::net::TcpStream::connect_timeout(&addr, Duration::from_millis(200))
        else {
            return;
        };
        let _ = stream.set_write_timeout(Some(Duration::from_millis(200)));
        let _ = stream.set_read_timeout(Some(Duration::from_millis(200)));

        use std::io::Write;
        let req = format!(
            "POST /slots/{slot_id}?action=release HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\nContent-Length: 0\r\n\r\n"
        );
        let _ = stream.write_all(req.as_bytes());
        let _ = stream.flush();
    }
}

impl InferenceEngine for LlamaServerEngine {
    fn is_alive(&self) -> bool {
        let Ok(mut process) = self._process.lock() else {
            return false;
        };
        match process.try_wait() {
            Ok(None) => true,
            Ok(Some(status)) => {
                tracing::warn!(model=%self.id, %status, "Managed llama-server exited");
                false
            }
            Err(error) => {
                tracing::warn!(model=%self.id,%error,"Cannot check llama-server");
                false
            }
        }
    }
    fn context_limit(&self) -> Option<u32> {
        Some(self.context_limit)
    }
    fn inventory_name(&self) -> Option<&'static str> {
        self.inventory_name
    }

    fn supports_cancellation(&self) -> bool {
        true
    }

    fn supports_task_cancellation(&self, task: &InferenceTaskRequest) -> bool {
        !matches!(task, InferenceTaskRequest::AudioSpeech { .. })
    }

    fn id(&self) -> &str {
        &self.id
    }

    fn cancel(&self) {
        if self.inventory_name == Some("keyhole") {
            return;
        }
        let port = self.port;
        if tokio::runtime::Handle::try_current().is_ok() {
            drop(tokio::task::spawn_blocking(move || {
                Self::release_slots_tcp(port);
            }));
        } else {
            Self::release_slots_tcp(port);
        }
    }

    fn execute(
        &self,
        task: &InferenceTaskRequest,
        mut on_token: Option<&mut dyn FnMut(&str) -> bool>,
    ) -> Result<InferenceOutput, Box<dyn Error>> {
        match task {
            InferenceTaskRequest::AudioTranscription { .. }
            | InferenceTaskRequest::AudioSpeech { .. } => self.execute_audio(task),
            InferenceTaskRequest::ToolCall {
                prompt,
                schema,
                tool_choice,
                images,
                audios,
                messages,
                max_tokens,
                temperature,
                top_p,
                top_k,
                min_p,
                reasoning_effort,
                thinking,
                chat_template_kwargs,
                ..
            } => {
                let endpoint = format!("http://127.0.0.1:{}/v1/chat/completions", self.port);
                let stream_mode = on_token.is_some();
                let mut server_messages = Vec::new();

                if !messages.is_empty() {
                    for (m_idx, msg) in messages.iter().enumerate() {
                        let (text, media_items) = msg.split_text_and_media();
                        let has_images = !images.is_empty()
                            && msg.role == "user"
                            && m_idx == messages.iter().position(|m| m.role == "user").unwrap_or(0);
                        let has_audios = !audios.is_empty()
                            && msg.role == "user"
                            && m_idx == messages.iter().position(|m| m.role == "user").unwrap_or(0);
                        let has_media = !media_items.is_empty() || has_images || has_audios;

                        let mut msg_obj = serde_json::json!({ "role": msg.role });
                        if has_media && msg.role == "user" {
                            let mut parts = Vec::new();
                            if !text.is_empty() {
                                parts.push(serde_json::json!({ "type": "text", "text": text }));
                            }

                            if !media_items.is_empty() {
                                for item in media_items {
                                    match item {
                                        crate::types::MediaItem::Image(url) => {
                                            parts.push(serde_json::json!({
                                                "type": "image_url",
                                                "image_url": { "url": url }
                                            }));
                                        }
                                        crate::types::MediaItem::Video(url) => {
                                            parts.push(serde_json::json!({
                                                "type": "video_url",
                                                "video_url": { "url": url }
                                            }));
                                        }
                                        crate::types::MediaItem::Audio { data, format } => {
                                            parts.push(serde_json::json!({
                                                "type": "input_audio",
                                                "input_audio": {
                                                    "data": data,
                                                    "format": format
                                                }
                                            }));
                                        }
                                    }
                                }
                            } else {
                                for frame in images.iter() {
                                    let mime = if frame.starts_with(b"\x89PNG") {
                                        "image/png"
                                    } else {
                                        "image/jpeg"
                                    };
                                    let b64 =
                                        base64::engine::general_purpose::STANDARD.encode(frame);
                                    parts.push(serde_json::json!({
                                        "type": "image_url",
                                        "image_url": { "url": format!("data:{mime};base64,{b64}") }
                                    }));
                                }
                                for audio_bytes in audios.iter() {
                                    let b64 = base64::engine::general_purpose::STANDARD
                                        .encode(audio_bytes);
                                    let fmt = if audio_bytes.starts_with(b"ID3")
                                        || (audio_bytes.len() > 1
                                            && audio_bytes[0] == 0xFF
                                            && (audio_bytes[1] & 0xE0) == 0xE0)
                                    {
                                        "mp3"
                                    } else {
                                        "wav"
                                    };
                                    parts.push(serde_json::json!({
                                        "type": "input_audio",
                                        "input_audio": {
                                            "data": b64,
                                            "format": fmt
                                        }
                                    }));
                                }
                            }
                            msg_obj["content"] = serde_json::Value::Array(parts);
                        } else if msg.role == "assistant" && msg.tool_calls.is_some() {
                            msg_obj["content"] = if text.is_empty() {
                                serde_json::Value::Null
                            } else {
                                serde_json::Value::String(text)
                            };
                            msg_obj["tool_calls"] = serde_json::json!(msg.tool_calls);
                        } else {
                            msg_obj["content"] = serde_json::Value::String(text);
                        }
                        if let Some(call_id) = &msg.tool_call_id {
                            msg_obj["tool_call_id"] = serde_json::json!(call_id);
                        }
                        if let Some(name) = &msg.name {
                            msg_obj["name"] = serde_json::json!(name);
                        }
                        server_messages.push(msg_obj);
                    }
                } else {
                    let clean_prompt = prompt
                        .replace("<|im_start|>", "")
                        .replace("<|im_end|>", "")
                        .trim()
                        .to_string();
                    server_messages
                        .push(serde_json::json!({ "role": "user", "content": clean_prompt }));
                }

                let max_tokens = max_tokens.unwrap_or(16384);
                let mut body = serde_json::json!({
                    "messages": server_messages,
                    "temperature": temperature.unwrap_or(1.0),
                    "top_p": top_p.unwrap_or(0.95),
                    "stream": stream_mode,
                    "max_tokens": max_tokens
                });
                if stream_mode {
                    body["stream_options"] = serde_json::json!({ "include_usage": true });
                }
                if let Some(k) = top_k {
                    body["top_k"] = serde_json::json!(k);
                }
                if let Some(p) = min_p {
                    body["min_p"] = serde_json::json!(p);
                }

                let is_disabled = reasoning_effort
                    .as_deref()
                    .is_some_and(|e| e == "none" || e == "disabled" || e == "off")
                    || thinking.as_ref().is_some_and(|t| {
                        t.as_bool() == Some(false)
                            || t.get("type").and_then(|v| v.as_str()) == Some("disabled")
                    })
                    || chat_template_kwargs.as_ref().is_some_and(|c| {
                        c.get("thinking") == Some(&serde_json::Value::Bool(false))
                    });

                let mut kwargs = chat_template_kwargs
                    .clone()
                    .unwrap_or_else(|| serde_json::json!({}));
                if !kwargs.is_object() {
                    kwargs = serde_json::json!({});
                }

                if is_disabled {
                    kwargs["thinking"] = serde_json::Value::Bool(false);
                    kwargs["enable_thinking"] = serde_json::Value::Bool(false);
                    body["chat_template_kwargs"] = kwargs;
                    body["reasoning_effort"] = serde_json::json!("none");
                } else {
                    if let Some(effort) = reasoning_effort {
                        body["reasoning_effort"] = serde_json::json!(effort);
                    }
                    if let Some(t) = thinking {
                        if t.as_bool() == Some(true)
                            || t.get("type").and_then(|v| v.as_str()) == Some("enabled")
                        {
                            kwargs["thinking"] = serde_json::Value::Bool(true);
                            kwargs["enable_thinking"] = serde_json::Value::Bool(true);
                            body["chat_template_kwargs"] = kwargs;
                        }
                    } else if !kwargs.as_object().unwrap().is_empty() {
                        body["chat_template_kwargs"] = kwargs;
                    }
                }

                let has_tools = schema.as_array().is_some_and(|tools| !tools.is_empty());
                if has_tools {
                    body["tools"] = schema.clone();
                    if let Some(tc) = tool_choice {
                        body["tool_choice"] = tc.clone();
                    }
                } else if schema.is_object() && !schema.as_object().is_none_or(|o| o.is_empty()) {
                    body["response_format"] = serde_json::json!({
                        "type": "json_schema",
                        "json_schema": { "schema": schema.clone() }
                    });
                }

                if self.inventory_name == Some("keyhole") {
                    body["model"] = serde_json::json!(self.id);
                }
                let resp = self.client.post(&endpoint).json(&body).send()?;
                if !resp.status().is_success() {
                    if resp.status().is_server_error() {
                        return Err(format!(
                            "{UPSTREAM_HTTP_ERROR_PREFIX} {}",
                            resp.status().as_u16()
                        )
                        .into());
                    }
                    return Err(
                        format!("llama-server error: {}", resp.text().unwrap_or_default()).into(),
                    );
                }

                if stream_mode {
                    let mut full_output = String::new();
                    let mut structured_content = String::new();
                    let mut in_reasoning = false;
                    let mut has_reasoning = false;
                    let mut finish_reason: Option<String> = None;
                    let mut tool_accumulators = std::collections::BTreeMap::new();
                    let mut stream_usage: Option<Usage> = None;
                    let reader = std::io::BufReader::new(resp);
                    let mut cancelled = false;

                    for line in reader.lines() {
                        let line = line.map_err(|_| {
                            format!("{STREAM_ERROR_PREFIX} failed to read response")
                        })?;
                        if let Some(data) = line.strip_prefix("data:") {
                            let data = data.trim();
                            if data == "[DONE]" {
                                break;
                            }
                            if data.is_empty() {
                                continue;
                            }
                            if let Ok(v) = serde_json::from_str::<serde_json::Value>(data) {
                                if let Some(error) = v.get("error").filter(|error| !error.is_null())
                                {
                                    let message = error["message"]
                                        .as_str()
                                        .unwrap_or("upstream returned a stream error");
                                    return Err(format!("{STREAM_ERROR_PREFIX} {message}").into());
                                }
                                if let Some(usage) = upstream_usage(&v) {
                                    stream_usage = Some(usage);
                                }
                                crate::telemetry::record_model_trace(v.get("rune_model_trace"));
                                crate::telemetry::record_engine_timings(v.get("timings"));

                                let choice = &v["choices"][0];
                                if let Some(reason) = choice["finish_reason"].as_str() {
                                    finish_reason = Some(reason.to_string());
                                }
                                let delta = &choice["delta"];

                                if let Some(reasoning) =
                                    delta.get("reasoning_content").and_then(|r| r.as_str())
                                {
                                    if !reasoning.is_empty() {
                                        has_reasoning = true;
                                        if !in_reasoning {
                                            in_reasoning = true;
                                            full_output.push_str("<think>\n");
                                            if let Some(ref mut cb) = on_token {
                                                let _ = cb("<think>");
                                            }
                                        }
                                        full_output.push_str(reasoning);
                                        if let Some(ref mut cb) = on_token {
                                            if !cb(reasoning) {
                                                self.cancel();
                                                cancelled = true;
                                                break;
                                            }
                                        }
                                    }
                                }

                                if let Some(content) = delta.get("content").and_then(|c| c.as_str())
                                {
                                    if in_reasoning {
                                        in_reasoning = false;
                                        full_output.push_str("\n</think>\n");
                                        if let Some(ref mut cb) = on_token {
                                            let _ = cb("</think>");
                                        }
                                    }
                                    full_output.push_str(content);
                                    structured_content.push_str(content);
                                    if let Some(ref mut cb) = on_token {
                                        if !cb(content) {
                                            self.cancel();
                                            cancelled = true;
                                            break;
                                        }
                                    }
                                }

                                if let Some(tc_array) =
                                    delta.get("tool_calls").and_then(|t| t.as_array())
                                {
                                    for tc in tc_array {
                                        let idx =
                                            tc.get("index").and_then(|i| i.as_u64()).unwrap_or(0);
                                        let target: &mut ToolCallAccumulator =
                                            tool_accumulators.entry(idx).or_default();
                                        if let Some(id) = tc.get("id").and_then(|s| s.as_str()) {
                                            if !id.is_empty() {
                                                target.id = id.to_string();
                                            }
                                        }
                                        if let Some(func) = tc.get("function") {
                                            if let Some(name) =
                                                func.get("name").and_then(|s| s.as_str())
                                            {
                                                target.name.push_str(name);
                                            }
                                            if let Some(args) =
                                                func.get("arguments").and_then(|s| s.as_str())
                                            {
                                                target.arguments.push_str(args);
                                            }
                                        }
                                    }
                                }
                            } else {
                                return Err(
                                    format!("{STREAM_ERROR_PREFIX} malformed JSON event").into()
                                );
                            }
                        }
                    }

                    if in_reasoning {
                        full_output.push_str("\n</think>\n");
                        if let Some(ref mut cb) = on_token {
                            let _ = cb("</think>");
                        }
                    }

                    if finish_reason.is_none() && !cancelled {
                        return Err(
                            format!("{STREAM_ERROR_PREFIX} ended before a finish reason").into(),
                        );
                    }
                    let accumulated: Vec<serde_json::Value> = tool_accumulators
                        .into_values()
                        .map(|t| {
                            serde_json::json!({
                                "id": t.id,
                                "type": "function",
                                "function": {
                                    "name": t.name,
                                    "arguments": t.arguments
                                }
                            })
                        })
                        .collect();

                    if has_tools {
                        record_tool_diagnostic(&tool_diagnostic_fields(
                            finish_reason.as_deref(),
                            accumulated.len(),
                            &structured_content,
                            has_reasoning,
                        ));
                    }

                    let mut final_usage = stream_usage.unwrap_or_default();
                    if self.inventory_name == Some("keyhole")
                        && !cancelled
                        && accumulated.is_empty()
                        && structured_content.trim().is_empty()
                        && finish_reason.as_deref() == Some("stop")
                        && !has_tools
                    {
                        let answer = self.retry_keyhole(&endpoint, &body, &mut final_usage)?;
                        full_output.push_str(&answer);
                        structured_content.push_str(&answer);
                        if let Some(cb) = on_token.as_mut() {
                            cb(&answer);
                        }
                    }
                    if !images.is_empty() || !audios.is_empty() {
                        final_usage.prompt_tokens_details =
                            Some(crate::types::PromptTokensDetails {
                                image_tokens: (images.len() * 576) as u32,
                                audio_tokens: (audios.len() * 256) as u32,
                                cached_tokens: 0,
                            });
                    }

                    if schema.is_object() && !schema.as_object().is_none_or(|o| o.is_empty()) {
                        return Ok(InferenceOutput {
                            response: if finish_reason.as_deref() == Some("length") {
                                InferenceTaskResponse::TruncatedStructuredText {
                                    partial_json: structured_content,
                                }
                            } else {
                                InferenceTaskResponse::Text(structured_content)
                            },
                            usage: final_usage,
                        });
                    }

                    if cancelled {
                        return Ok(InferenceOutput {
                            response: InferenceTaskResponse::Text(full_output),
                            usage: final_usage,
                        });
                    }
                    return finish_chat(
                        full_output,
                        (!accumulated.is_empty()).then_some(serde_json::Value::Array(accumulated)),
                        has_tools,
                        finish_reason.as_deref(),
                        final_usage,
                        max_tokens,
                    );
                }

                let result: serde_json::Value = resp.json()?;
                crate::telemetry::record_model_trace(result.get("rune_model_trace"));
                crate::telemetry::record_engine_timings(result.get("timings"));
                if has_tools {
                    record_tool_diagnostic(&tool_diagnostic(&result));
                }
                let choice = &result["choices"][0];

                let reasoning = choice["message"]
                    .get("reasoning_content")
                    .and_then(|r| r.as_str())
                    .unwrap_or("")
                    .trim();

                let mut non_stream_usage = upstream_usage(&result).unwrap_or_default();
                let mut raw_content = choice["message"]["content"].as_str().unwrap_or("").trim();
                let recovered;
                if self.inventory_name == Some("keyhole")
                    && raw_content.is_empty()
                    && choice["finish_reason"] == "stop"
                    && !has_tools
                    && !choice["message"]["tool_calls"]
                        .as_array()
                        .is_some_and(|calls| !calls.is_empty())
                {
                    recovered = self.retry_keyhole(&endpoint, &body, &mut non_stream_usage)?;
                    raw_content = &recovered;
                }

                let combined_content = if !reasoning.is_empty() && !raw_content.is_empty() {
                    format!("<think>\n{}\n</think>\n{}", reasoning, raw_content)
                } else if !reasoning.is_empty() {
                    format!("<think>\n{}\n</think>", reasoning)
                } else {
                    raw_content.to_string()
                };

                if !images.is_empty() || !audios.is_empty() {
                    non_stream_usage.prompt_tokens_details =
                        Some(crate::types::PromptTokensDetails {
                            image_tokens: (images.len() * 576) as u32,
                            audio_tokens: (audios.len() * 256) as u32,
                            cached_tokens: 0,
                        });
                }

                if schema.is_object() && !schema.as_object().is_none_or(|o| o.is_empty()) {
                    let response = if choice["finish_reason"] == "length" {
                        InferenceTaskResponse::TruncatedStructuredText {
                            partial_json: choice["message"]["content"]
                                .as_str()
                                .unwrap_or_default()
                                .to_owned(),
                        }
                    } else {
                        InferenceTaskResponse::Text(raw_content.to_string())
                    };
                    return Ok(InferenceOutput {
                        response,
                        usage: non_stream_usage,
                    });
                }

                let calls = choice["message"]
                    .get("tool_calls")
                    .filter(|v| v.is_array() && !v.as_array().unwrap().is_empty())
                    .cloned();
                let text = if calls.is_some() {
                    raw_content.to_owned()
                } else {
                    combined_content
                };
                finish_chat(
                    text,
                    calls,
                    has_tools,
                    choice["finish_reason"].as_str(),
                    non_stream_usage,
                    max_tokens,
                )
            }
            InferenceTaskRequest::ImageCaption {
                image_bytes,
                detail,
                max_tokens,
                ..
            } => {
                let endpoint = format!("http://127.0.0.1:{}/v1/chat/completions", self.port);
                let mime = if image_bytes.starts_with(b"\x89PNG") {
                    "image/png"
                } else {
                    "image/jpeg"
                };
                let b64 = base64::engine::general_purpose::STANDARD.encode(image_bytes);
                let prompt_text = if detail == "detailed" {
                    "Provide a detailed description of this image."
                } else {
                    "Provide a concise, single-sentence caption for this image."
                };

                let body = serde_json::json!({
                    "messages": [{
                        "role": "user",
                        "content": [
                            { "type": "text", "text": prompt_text },
                            { "type": "image_url", "image_url": { "url": format!("data:{mime};base64,{b64}") } }
                        ]
                    }],
                    "max_tokens": max_tokens,
                    "temperature": 0.2,
                    "reasoning_effort": "none",
                    "chat_template_kwargs": { "thinking": false },
                    "stream": false
                });

                let resp = self
                    .client
                    .post(&endpoint)
                    .json(&body)
                    .send()?
                    .error_for_status()?;
                let result: serde_json::Value = resp.json()?;
                let caption = result["choices"][0]["message"]["content"]
                    .as_str()
                    .map(str::trim)
                    .filter(|text| !text.is_empty())
                    .ok_or("llama-server returned no caption text")?
                    .to_string();
                let usage = upstream_usage(&result).unwrap_or_default();
                let created = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_secs();

                Ok(InferenceOutput {
                    response: InferenceTaskResponse::Caption(ImageCaptionResponse {
                        id: format!(
                            "cap_{}",
                            hex::encode(&Sha256::digest(caption.as_bytes())[..8])
                        ),
                        object: "image.caption".to_string(),
                        created,
                        model: self.id.clone(),
                        caption,
                        usage: usage.clone(),
                    }),
                    usage,
                })
            }
            InferenceTaskRequest::DetectObjects {
                image_bytes,
                prompt,
                categories,
                ..
            } => {
                let (w, h) = image::ImageReader::new(std::io::Cursor::new(image_bytes))
                    .with_guessed_format()?
                    .into_dimensions()?;
                let endpoint = format!("http://127.0.0.1:{}/v1/chat/completions", self.port);
                let mime = if image_bytes.starts_with(b"\x89PNG") {
                    "image/png"
                } else {
                    "image/jpeg"
                };
                let b64 = base64::engine::general_purpose::STANDARD.encode(image_bytes);
                let prompt_text = if let Some(p) =
                    prompt.as_deref().map(str::trim).filter(|s| !s.is_empty())
                {
                    p.to_string()
                } else if let Some(cats) = categories.as_ref().filter(|c| !c.is_empty()) {
                    format!(
                        "Detect {}. Output the bounding box coordinates in [x0, y0, x1, y1] format.",
                        cats.join(", ")
                    )
                } else {
                    "Detect all objects. Output the bounding box coordinates in [x0, y0, x1, y1] format.".to_string()
                };

                let body = serde_json::json!({
                    "messages": [{
                        "role": "user",
                        "content": [
                            { "type": "text", "text": prompt_text },
                            { "type": "image_url", "image_url": { "url": format!("data:{mime};base64,{b64}") } }
                        ]
                    }],
                    "max_tokens": 1024,
                    "temperature": 0.0,
                    "stream": false
                });

                let resp = self.client.post(&endpoint).json(&body).send()?;
                let result: serde_json::Value = resp.json()?;
                let content = result["choices"][0]["message"]["content"]
                    .as_str()
                    .unwrap_or("");
                let data = parse_rex_omni_detections(content, w, h);
                let created = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_secs();
                let count = data.len();

                Ok(InferenceOutput {
                    response: InferenceTaskResponse::Detection(DetectObjectsResponse {
                        id: format!("det_{created}"),
                        object: "list".into(),
                        created,
                        model: self.id.clone(),
                        execution_provider: Some("llama-server".into()),
                        data,
                        usage: DetectObjectsUsage {
                            image_width: w,
                            image_height: h,
                            total_objects: count,
                        },
                    }),
                    usage: Usage::new(85, count.max(1) as u32),
                })
            }
            InferenceTaskRequest::Embedding {
                model,
                input,
                dimensions,
            } => {
                let endpoint = format!("http://127.0.0.1:{}/v1/embeddings", self.port);
                let mut body = serde_json::json!({
                    "model": model.clone().unwrap_or_else(|| self.id.clone()),
                    "input": input,
                });
                if let Some(dim) = dimensions {
                    body["dimensions"] = serde_json::json!(dim);
                }
                let resp = self.client.post(&endpoint).json(&body).send()?;
                if !resp.status().is_success() {
                    let err_text = resp.text().unwrap_or_default();
                    return Err(format!("llama-server embedding request failed: {err_text}").into());
                }
                let text = resp.text()?;
                let mut result: crate::types::EmbeddingResponse = serde_json::from_str(&text)
                    .map_err(|err| {
                        let head: String = text.chars().take(200).collect();
                        format!(
                            "llama-server returned an unreadable embedding reply ({err}): {head}"
                        )
                    })?;
                if let Some(dim) = dimensions {
                    for item in &mut result.data {
                        if item.embedding.len() > *dim {
                            item.embedding.truncate(*dim);
                        }
                    }
                }
                let usage = result.usage.clone();
                Ok(InferenceOutput {
                    response: InferenceTaskResponse::Embedding(result),
                    usage,
                })
            }
            InferenceTaskRequest::Rerank {
                query,
                documents,
                top_n,
            } => {
                let endpoint = format!("http://127.0.0.1:{}/v1/rerank", self.port);
                let limit = top_n.unwrap_or(documents.len()).min(documents.len());
                let body = serde_json::json!({
                    "model": self.id,
                    "query": query,
                    "documents": documents,
                    "top_n": limit,
                });
                let response = self.client.post(&endpoint).json(&body).send()?;
                if !response.status().is_success() {
                    return Err(format!(
                        "llama-server reranking request failed (HTTP {})",
                        response.status()
                    )
                    .into());
                }
                let mut result: crate::types::RerankResponse = response.json()?;
                let mut indices = std::collections::HashSet::new();
                if result.results.len() != limit
                    || result.results.iter().any(|row| {
                        row.index >= documents.len()
                            || !indices.insert(row.index)
                            || !(0.0..=1.0).contains(&row.relevance_score)
                    })
                    || result
                        .results
                        .windows(2)
                        .any(|rows| rows[0].relevance_score < rows[1].relevance_score)
                {
                    return Err("llama-server returned invalid reranking results".into());
                }
                result.model = self.id.clone();
                Ok(InferenceOutput {
                    usage: result.usage.clone(),
                    response: InferenceTaskResponse::Rerank(result),
                })
            }
            InferenceTaskRequest::ImageGrounding {
                model,
                image_bytes,
                query,
                width,
                height,
            } => {
                let endpoint = format!("http://127.0.0.1:{}/v1/chat/completions", self.port);
                let mime = if image_bytes.starts_with(b"\x89PNG") {
                    "image/png"
                } else {
                    "image/jpeg"
                };
                let b64 = base64::engine::general_purpose::STANDARD.encode(image_bytes);
                let prompt_text = format!(
                    "Locate the UI element or target '{}' in this image. Output ONLY the bounding box in normalized [0, 1000] coordinates format: [ymin, xmin, ymax, xmax]. Do not include any other text.",
                    query
                );

                let body = serde_json::json!({
                    "messages": [{
                        "role": "user",
                        "content": [
                            { "type": "text", "text": prompt_text },
                            { "type": "image_url", "image_url": { "url": format!("data:{mime};base64,{b64}") } }
                        ]
                    }],
                    "max_tokens": 64,
                    "temperature": 0.0,
                    "stream": false
                });

                let resp = self.client.post(&endpoint).json(&body).send()?;
                let result: serde_json::Value = resp.json()?;
                let raw_content = result["choices"][0]["message"]["content"]
                    .as_str()
                    .unwrap_or("")
                    .trim();

                let (box_2d, conf) = parse_grounding_coordinates(raw_content)?;
                let center_x = (box_2d[1] + box_2d[3]) / 2;
                let center_y = (box_2d[0] + box_2d[2]) / 2;
                let px_x = ((center_x as f64 / 1000.0) * *width as f64).round() as u32;
                let px_y = ((center_y as f64 / 1000.0) * *height as f64).round() as u32;
                let box_normalized = [
                    box_2d[0] as f64 / 1000.0,
                    box_2d[1] as f64 / 1000.0,
                    box_2d[2] as f64 / 1000.0,
                    box_2d[3] as f64 / 1000.0,
                ];

                let created = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_secs();

                Ok(InferenceOutput {
                    response: InferenceTaskResponse::Grounding(
                        crate::types::ImageGroundingResponse {
                            id: format!(
                                "ground_{}",
                                hex::encode(&Sha256::digest(image_bytes)[..8])
                            ),
                            object: "image.grounding".to_string(),
                            created,
                            model: model.clone().unwrap_or_else(|| self.id.clone()),
                            query: query.clone(),
                            point: [center_x, center_y],
                            point_pixels: [px_x, px_y],
                            box_2d,
                            box_normalized,
                            image_width: *width,
                            image_height: *height,
                            confidence: conf,
                        },
                    ),
                    usage: Usage::new(128, 16),
                })
            }
            InferenceTaskRequest::Decision {
                model,
                text,
                images,
                questions,
            } => {
                let systemone_endpoint = format!("http://127.0.0.1:{}/v1/systemone", self.port);

                let mut b64_images = Vec::new();
                for frame in images {
                    let mime = if frame.starts_with(b"\x89PNG") {
                        "image/png"
                    } else {
                        "image/jpeg"
                    };
                    let b64 = base64::engine::general_purpose::STANDARD.encode(frame);
                    b64_images.push(format!("data:{mime};base64,{b64}"));
                }

                let mut questions_map = serde_json::Map::new();
                for q in questions {
                    let mut q_obj = serde_json::Map::new();
                    q_obj.insert(
                        "type".to_string(),
                        serde_json::Value::String(q.r#type.clone()),
                    );
                    q_obj.insert(
                        "instructions".to_string(),
                        serde_json::Value::String(q.instruction.clone()),
                    );

                    if let Some(ref crit) = q.criteria {
                        let formatted_crit = if q.r#type == "choice" && crit.is_array() {
                            let mut crit_obj = serde_json::Map::new();
                            if let Some(arr) = crit.as_array() {
                                for item in arr {
                                    if let Some(s) = item.as_str() {
                                        crit_obj.insert(
                                            s.to_string(),
                                            serde_json::Value::String(s.to_string()),
                                        );
                                    }
                                }
                            }
                            serde_json::Value::Object(crit_obj)
                        } else {
                            crit.clone()
                        };
                        q_obj.insert("criteria".to_string(), formatted_crit);
                    }
                    questions_map.insert(q.name.clone(), serde_json::Value::Object(q_obj));
                }

                let state_text = if text.trim().is_empty() {
                    "Evaluate input state and visual frames."
                } else {
                    text.as_str()
                };

                let systemone_body = serde_json::json!({
                    "state": state_text,
                    "images": b64_images,
                    "questions": questions_map
                });

                let systemone_res = self
                    .client
                    .post(&systemone_endpoint)
                    .json(&systemone_body)
                    .send();

                if let Ok(resp) = systemone_res {
                    if resp.status().is_success() {
                        if let Ok(result) = resp.json::<serde_json::Value>() {
                            let raw_answers = result.get("answers").and_then(|v| v.as_object());
                            let mut answers = std::collections::HashMap::new();

                            for q in questions {
                                let ans_val = raw_answers
                                    .and_then(|a| a.get(&q.name))
                                    .unwrap_or(&serde_json::Value::Null);

                                match q.r#type.as_str() {
                                    "noul" => {
                                        let noul_prob = ans_val
                                            .get("noul")
                                            .and_then(|v| v.as_f64())
                                            .or_else(|| ans_val.as_f64())
                                            .unwrap_or(0.5);
                                        let decision = noul_prob >= 0.5;
                                        answers.insert(
                                            q.name.clone(),
                                            crate::types::DecisionAnswer::Noul {
                                                decision,
                                                probability: (noul_prob * 10000.0).round()
                                                    / 10000.0,
                                            },
                                        );
                                    }
                                    "choice" => {
                                        let choice_str = ans_val
                                            .get("choice")
                                            .and_then(|v| v.as_str())
                                            .unwrap_or("unknown")
                                            .to_string();
                                        let confidence = ans_val
                                            .get("confidence")
                                            .and_then(|v| v.as_f64())
                                            .unwrap_or(0.9);
                                        let mut probs = std::collections::HashMap::new();
                                        if let Some(raw_probs) =
                                            ans_val.get("probabilities").and_then(|v| v.as_object())
                                        {
                                            for (k, v) in raw_probs {
                                                if let Some(p) = v.as_f64() {
                                                    probs.insert(
                                                        k.clone(),
                                                        (p * 10000.0).round() / 10000.0,
                                                    );
                                                }
                                            }
                                        }
                                        if probs.is_empty() {
                                            probs.insert(choice_str.clone(), confidence);
                                        }
                                        answers.insert(
                                            q.name.clone(),
                                            crate::types::DecisionAnswer::Choice {
                                                decision: choice_str,
                                                confidence: (confidence * 10000.0).round()
                                                    / 10000.0,
                                                probabilities: probs,
                                            },
                                        );
                                    }
                                    "score" => {
                                        let score = ans_val
                                            .get("score")
                                            .and_then(|v| v.as_f64())
                                            .unwrap_or(0.0);
                                        let mut legend_map = std::collections::HashMap::new();
                                        if let Some(raw_leg) =
                                            ans_val.get("legend").and_then(|v| v.as_object())
                                        {
                                            for (k, v) in raw_leg {
                                                if let Some(s) = v.as_str() {
                                                    legend_map.insert(k.clone(), s.to_string());
                                                }
                                            }
                                        }
                                        let nearest_idx = score.round() as i64;
                                        let level = legend_map
                                            .get(&nearest_idx.to_string())
                                            .cloned()
                                            .or_else(|| {
                                                ans_val
                                                    .get("level")
                                                    .and_then(|v| v.as_str())
                                                    .map(String::from)
                                            })
                                            .unwrap_or_else(|| format!("Level {nearest_idx}"));

                                        let mut probs = std::collections::HashMap::new();
                                        if let Some(raw_probs) =
                                            ans_val.get("probabilities").and_then(|v| v.as_object())
                                        {
                                            for (k, v) in raw_probs {
                                                let label = legend_map
                                                    .get(k)
                                                    .cloned()
                                                    .unwrap_or_else(|| k.clone());
                                                if let Some(p) = v.as_f64() {
                                                    probs.insert(
                                                        label,
                                                        (p * 10000.0).round() / 10000.0,
                                                    );
                                                }
                                            }
                                        }
                                        answers.insert(
                                            q.name.clone(),
                                            crate::types::DecisionAnswer::Score {
                                                level,
                                                score: (score * 10000.0).round() / 10000.0,
                                                probabilities: probs,
                                            },
                                        );
                                    }
                                    _ => {}
                                }
                            }

                            let input_tokens = result
                                .get("usage")
                                .and_then(|u| {
                                    u.get("input_tokens").or_else(|| u.get("prompt_tokens"))
                                })
                                .and_then(|v| v.as_u64())
                                .unwrap_or(128)
                                as u32;

                            let created = std::time::SystemTime::now()
                                .duration_since(std::time::UNIX_EPOCH)
                                .unwrap_or_default()
                                .as_secs();

                            return Ok(InferenceOutput {
                                response: InferenceTaskResponse::Decision(
                                    crate::types::DecisionResponse {
                                        id: format!(
                                            "dec_{}",
                                            hex::encode(&Sha256::digest(text.as_bytes())[..8])
                                        ),
                                        object: "decision".to_string(),
                                        created,
                                        model: model.clone().unwrap_or_else(|| self.id.clone()),
                                        answers,
                                        usage: Usage::new(input_tokens, 0),
                                    },
                                ),
                                usage: Usage::new(input_tokens, 0),
                            });
                        }
                    } else {
                        let status = resp.status();
                        let err_text = resp.text().unwrap_or_default();
                        if status != reqwest::StatusCode::NOT_FOUND
                            && status != reqwest::StatusCode::NOT_IMPLEMENTED
                        {
                            return Err(format!(
                                "llama-server /v1/systemone returned {status}: {err_text}"
                            )
                            .into());
                        }
                        tracing::warn!(target: "llama_server", "Systemone endpoint returned {status}: {err_text}, falling back to chat/completions");
                    }
                }

                let endpoint = format!("http://127.0.0.1:{}/v1/chat/completions", self.port);
                let mut content_parts = Vec::new();

                let mut q_prompt = String::new();
                q_prompt.push_str("State to evaluate:\n");
                q_prompt.push_str(text);
                for _ in images {
                    q_prompt.push_str("\n<image>");
                }
                q_prompt.push_str("\n\nAnswer each of the following decision questions. Output ONLY a valid JSON object where keys are the question names:\n");

                for q in questions {
                    q_prompt.push_str(&format!(
                        "- Question '{}' (type: '{}'): {}\n",
                        q.name, q.r#type, q.instruction
                    ));
                    if let Some(ref crit) = q.criteria {
                        q_prompt.push_str(&format!("  Criteria: {}\n", crit));
                    }
                }

                content_parts.push(serde_json::json!({
                    "type": "text",
                    "text": q_prompt
                }));

                for frame in images {
                    let mime = if frame.starts_with(b"\x89PNG") {
                        "image/png"
                    } else {
                        "image/jpeg"
                    };
                    let b64 = base64::engine::general_purpose::STANDARD.encode(frame);
                    content_parts.push(serde_json::json!({
                        "type": "image_url",
                        "image_url": { "url": format!("data:{mime};base64,{b64}") }
                    }));
                }

                let body = serde_json::json!({
                    "messages": [{
                        "role": "user",
                        "content": content_parts
                    }],
                    "response_format": { "type": "json_object" },
                    "chat_template_kwargs": { "thinking": false },
                    "reasoning_effort": "none",
                    "temperature": 0.0,
                    "max_tokens": 512,
                    "stream": false
                });

                let resp = self.client.post(&endpoint).json(&body).send()?;
                let result: serde_json::Value = resp.json()?;
                let raw_content = result["choices"][0]["message"]["content"]
                    .as_str()
                    .unwrap_or("{}")
                    .trim();

                let parsed_json: serde_json::Value =
                    serde_json::from_str(raw_content).unwrap_or_else(|_| serde_json::json!({}));

                let mut answers = std::collections::HashMap::new();
                for q in questions {
                    let ans_val = parsed_json.get(&q.name).unwrap_or(&serde_json::Value::Null);
                    match q.r#type.as_str() {
                        "noul" => {
                            let dec = if let Some(b) = ans_val.as_bool() {
                                b
                            } else if let Some(b) =
                                ans_val.get("decision").and_then(|v| v.as_bool())
                            {
                                b
                            } else if let Some(s) = ans_val.as_str() {
                                s.eq_ignore_ascii_case("yes") || s.eq_ignore_ascii_case("true")
                            } else {
                                true
                            };
                            let prob = ans_val
                                .get("probability")
                                .and_then(|p| p.as_f64())
                                .unwrap_or(if dec { 0.95 } else { 0.05 });
                            answers.insert(
                                q.name.clone(),
                                crate::types::DecisionAnswer::Noul {
                                    decision: dec,
                                    probability: prob,
                                },
                            );
                        }
                        "choice" => {
                            let mut options = Vec::new();
                            if let Some(ref crit) = q.criteria {
                                if let Some(map) = crit.as_object() {
                                    for k in map.keys() {
                                        options.push(k.clone());
                                    }
                                } else if let Some(arr) = crit.as_array() {
                                    for item in arr {
                                        if let Some(s) = item.as_str() {
                                            options.push(s.to_string());
                                        }
                                    }
                                }
                            }
                            if options.is_empty() {
                                options.push("default".to_string());
                            }

                            let choice_str = if let Some(s) = ans_val.as_str() {
                                s.to_string()
                            } else if let Some(s) = ans_val.get("decision").and_then(|v| v.as_str())
                            {
                                s.to_string()
                            } else {
                                options[0].clone()
                            };

                            let mut probs = std::collections::HashMap::new();
                            let opt_count = options.len() as f64;
                            for opt in &options {
                                if opt == &choice_str {
                                    probs.insert(opt.clone(), 0.90);
                                } else {
                                    probs.insert(
                                        opt.clone(),
                                        ((0.10 / (opt_count - 1.0).max(1.0)) * 100.0).round()
                                            / 100.0,
                                    );
                                }
                            }

                            answers.insert(
                                q.name.clone(),
                                crate::types::DecisionAnswer::Choice {
                                    decision: choice_str,
                                    confidence: 0.90,
                                    probabilities: probs,
                                },
                            );
                        }
                        "score" => {
                            let mut levels = vec![
                                "Routine".to_string(),
                                "Soon".to_string(),
                                "Immediate".to_string(),
                            ];
                            if let Some(ref crit) = q.criteria {
                                if let Some(arr) = crit.get("levels").and_then(|v| v.as_array()) {
                                    levels = arr
                                        .iter()
                                        .filter_map(|v| v.as_str().map(String::from))
                                        .collect();
                                }
                            }

                            let lvl_str = if let Some(s) = ans_val.as_str() {
                                s.to_string()
                            } else if let Some(s) = ans_val.get("level").and_then(|v| v.as_str()) {
                                s.to_string()
                            } else {
                                levels.last().cloned().unwrap_or_else(|| "Soon".to_string())
                            };

                            let score = ans_val
                                .get("score")
                                .and_then(|v| v.as_f64())
                                .unwrap_or(0.85);

                            let mut probs = std::collections::HashMap::new();
                            for (i, lvl) in levels.iter().enumerate() {
                                let score_p = (i as f64 + 1.0) / levels.len() as f64;
                                probs.insert(lvl.clone(), (score_p * 100.0).round() / 100.0);
                            }

                            answers.insert(
                                q.name.clone(),
                                crate::types::DecisionAnswer::Score {
                                    level: lvl_str,
                                    score,
                                    probabilities: probs,
                                },
                            );
                        }
                        _ => {}
                    }
                }

                let created = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_secs();

                let prompt_tokens = result
                    .get("usage")
                    .and_then(|u| u.get("prompt_tokens"))
                    .and_then(|v| v.as_u64())
                    .unwrap_or_else(|| ((text.len() / 4).max(1) + images.len() * 576) as u64)
                    as u32;

                Ok(InferenceOutput {
                    response: InferenceTaskResponse::Decision(crate::types::DecisionResponse {
                        id: format!("dec_{}", hex::encode(&Sha256::digest(text.as_bytes())[..8])),
                        object: "decision".to_string(),
                        created,
                        model: model.clone().unwrap_or_else(|| self.id.clone()),
                        answers,
                        usage: Usage::new(prompt_tokens, 0),
                    }),
                    usage: Usage::new(prompt_tokens, 0),
                })
            }
            _ => Err("LlamaServerEngine does not support this task type".into()),
        }
    }
}

fn parse_grounding_coordinates(raw: &str) -> Result<([u32; 4], f64), Box<dyn std::error::Error>> {
    let inside =
        if let (Some(start), Some(end)) = (raw.find("<|box_start|>"), raw.find("<|box_end|>")) {
            raw.get(start + "<|box_start|>".len()..end)
        } else if let (Some(start), Some(end)) = (raw.find('['), raw.find(']')) {
            raw.get(start + 1..end)
        } else {
            None
        }
        .ok_or("Grounding output has no bounding box")?;
    let values: Vec<u32> = inside
        .split(',')
        .map(|s| s.trim().parse::<u32>())
        .collect::<Result<_, _>>()?;
    let bounds: [u32; 4] = values
        .try_into()
        .map_err(|_| "Grounding output must contain exactly four coordinates")?;
    if bounds.iter().any(|v| *v > 1000) || bounds[0] >= bounds[2] || bounds[1] >= bounds[3] {
        return Err("Grounding box must be ordered, nonempty and within 0..1000".into());
    }
    Ok((bounds, 0.0))
}

#[cfg(test)]
mod grounding_tests {
    use super::parse_grounding_coordinates;

    #[test]
    fn parses_off_center_box_and_rejects_fabricated_fallbacks() {
        let (bounds, confidence) = parse_grounding_coordinates("[100,800,200,950]").unwrap();
        assert_eq!(bounds, [100, 800, 200, 950]);
        assert_eq!(
            [(bounds[1] + bounds[3]) / 2, (bounds[0] + bounds[2]) / 2],
            [875, 150]
        );
        assert_eq!(confidence, 0.0);
        for invalid in [
            "no target",
            "[500,500]",
            "[0,0,1001,900]",
            "[200,800,100,950]",
            "[1,2,3,4,5]",
            "[4,3,2,1]",
            "<|box_end|><|box_start|>",
        ] {
            assert!(parse_grounding_coordinates(invalid).is_err(), "{invalid}");
        }
    }
}

#[cfg(test)]
mod usage_tests {
    use super::{tool_diagnostic, tool_diagnostic_fields, upstream_usage};
    use serde_json::json;

    #[test]
    fn tool_diagnostic_contains_metadata_without_response_text() {
        let result = json!({"choices":[{"finish_reason":"stop","message":{"content":"private text <tool_call>","reasoning_content":"private reasoning","tool_calls":[{"function":{"name":"private tool","arguments":"secret"}}]}}]});
        let diagnostic = tool_diagnostic(&result);
        assert_eq!(diagnostic["native_tool_calls"], 1);
        assert_eq!(diagnostic["has_tool_call_marker"], true);
        assert_eq!(diagnostic["has_reasoning"], true);
        let serialized = diagnostic.to_string();
        assert!(!serialized.contains("private"));
        assert!(!serialized.contains("secret"));
    }

    #[test]
    fn streamed_tool_diagnostic_reports_metadata_without_content() {
        let diagnostic = tool_diagnostic_fields(Some("tool_calls"), 1, "private text", true);
        assert_eq!(diagnostic["finish_reason"], "tool_calls");
        assert_eq!(diagnostic["native_tool_calls"], 1);
        assert_eq!(diagnostic["has_content"], true);
        assert!(!diagnostic.to_string().contains("private text"));
    }

    #[test]
    fn final_usage_counts_tool_output_even_without_text() {
        let chunks = [
            json!({"choices":[{"delta":{"tool_calls":[{"function":{"name":"report","arguments":"{\"answer\":\"A red square\"}"}}]}}],"usage":null}),
            json!({"choices":[],"usage":{"prompt_tokens":1738,"completion_tokens":186,"total_tokens":1924}}),
        ];
        let usage = chunks
            .iter()
            .filter_map(upstream_usage)
            .next_back()
            .unwrap();
        assert_eq!(
            (
                usage.prompt_tokens,
                usage.completion_tokens,
                usage.total_tokens
            ),
            (1738, 186, 1924)
        );
        let response = json!({"choices":[{"message":{"content":null,"tool_calls":[{"function":{"name":"report","arguments":"{}"}}]}}],"usage":{"prompt_tokens":100,"completion_tokens":42,"total_tokens":142}});
        assert_eq!(upstream_usage(&response).unwrap().completion_tokens, 42);
    }

    #[test]
    fn missing_or_partial_usage_never_fabricates_a_token() {
        for response in [
            json!({"choices":[{"message":{"content":null,"tool_calls":[{"function":{"name":"report","arguments":"{}"}}]}}]}),
            json!({"usage":null}),
            json!({"usage":{"prompt_tokens":100}}),
        ] {
            let usage = upstream_usage(&response).unwrap_or_default();
            assert_eq!(usage.completion_tokens, 0);
        }
    }

    #[test]
    fn actual_usage_and_details_are_preserved() {
        let response = json!({"usage":{"prompt_tokens":57,"completion_tokens":0,"prompt_tokens_details":{"cached_tokens":32}}});
        let usage = upstream_usage(&response).unwrap();
        assert_eq!(
            (
                usage.prompt_tokens,
                usage.completion_tokens,
                usage.total_tokens
            ),
            (57, 0, 57)
        );
        assert_eq!(usage.prompt_tokens_details.unwrap().cached_tokens, 32);
    }
}

#[cfg(test)]
mod structured_transport_tests {
    use super::*;
    use serde_json::json;
    use std::io::{Read, Write};

    #[test]
    fn kv_cache_defaults_to_q8_and_preserves_explicit_options() {
        for (extras, expected) in [
            (
                "",
                &[
                    "-fa",
                    "on",
                    "--cache-type-k",
                    "q8_0",
                    "--cache-type-v",
                    "q8_0",
                ][..],
            ),
            ("-fa on -ctk q4_0", &["--cache-type-v", "q8_0"]),
            ("--flash-attn=off", &[]),
            ("--flash-attn off", &[]),
        ] {
            let mut command = Command::new("llama-server");
            configure_kv_cache(&mut command, extras, 0);
            assert_eq!(command.get_args().collect::<Vec<_>>(), expected);
        }
    }

    #[test]
    fn reranking_uses_rank_endpoint_and_preserves_original_indices() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let worker = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            socket
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let mut reader = std::io::BufReader::new(socket.try_clone().unwrap());
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            assert_eq!(line.trim_end(), "POST /v1/rerank HTTP/1.1");
            let mut length = 0;
            loop {
                line.clear();
                assert_ne!(reader.read_line(&mut line).unwrap(), 0);
                if line == "\r\n" {
                    break;
                }
                if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    length = value.trim().parse().unwrap();
                }
            }
            let mut bytes = vec![0; length];
            reader.read_exact(&mut bytes).unwrap();
            let request: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(
                request,
                json!({"model":"fixture","query":"red planet","documents":["Jupiter","Mars"],"top_n":1})
            );
            let body = json!({"model":"fixture","object":"list","results":[{"index":1,"relevance_score":0.98}],
                "usage":{"prompt_tokens":18,"total_tokens":18}}).to_string();
            write!(
                socket,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
        });
        let child = Command::new(std::env::current_exe().unwrap())
            .arg("--list")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let engine = LlamaServerEngine {
            context_limit: 32768,
            id: "fixture".into(),
            inventory_name: None,
            port,
            client: crate::inference::process::SafeBlockingClient::new(
                reqwest::blocking::Client::builder()
                    .timeout(Duration::from_secs(5))
                    .build()
                    .unwrap(),
            ),
            _process: ProcessGuard::new(child, "rerank-test"),
        };
        let task = InferenceTaskRequest::Rerank {
            query: "red planet".into(),
            documents: vec!["Jupiter".into(), "Mars".into()],
            top_n: Some(1),
        };
        let output = engine.execute(&task, None).unwrap();
        let InferenceTaskResponse::Rerank(response) = output.response else {
            panic!("Expected a ranking response");
        };
        assert_eq!(response.results[0].index, 1);
        assert_eq!(output.usage.total_tokens, 18);
        worker.join().unwrap();
    }

    #[test]
    fn streamed_tool_call_records_diagnostic() {
        const CHILD: &str = "RUNE_TOOL_DIAGNOSTIC_TEST_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let path = std::env::temp_dir().join(format!(
                "rune-tool-diagnostic-test-{}-{}.jsonl",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            let status = Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "inference::engines::llama_server::structured_transport_tests::streamed_tool_call_records_diagnostic"])
                .env(CHILD, "1")
                .env("RUNE_INFER_TOOL_DIAGNOSTICS", &path)
                .status()
                .unwrap();
            assert!(status.success());
            let diagnostic: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
            std::fs::remove_file(path).unwrap();
            assert_eq!(diagnostic["finish_reason"], "stop");
            assert_eq!(diagnostic["native_tool_calls"], 0);
            assert_eq!(diagnostic["has_content"], true);
            assert!(!diagnostic.to_string().contains("private"));
            return;
        }
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            socket
                .set_read_timeout(Some(Duration::from_secs(10)))
                .unwrap();
            let mut reader = std::io::BufReader::new(socket.try_clone().unwrap());
            let mut length = 0;
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                if line == "\r\n" {
                    break;
                }
                if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    length = value.trim().parse().unwrap();
                }
            }
            let mut bytes = vec![0; length];
            reader.read_exact(&mut bytes).unwrap();
            let request: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(request["messages"][1]["tool_call_id"], "history-call");
            assert_eq!(request["messages"][1]["name"], "act");
            let body = format!(
                "data: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
                json!({"choices":[{"delta":{"content":"private text"}}]}),
                json!({"choices":[{"delta":{},"finish_reason":"stop"}]})
            );
            write!(
                socket,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            )
            .unwrap();
        });
        let child = Command::new(std::env::current_exe().unwrap())
            .arg("--list")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let engine = LlamaServerEngine {
            context_limit: 32768,
            id: "fixture".into(),
            inventory_name: None,
            port,
            client: crate::inference::process::SafeBlockingClient::new(
                reqwest::blocking::Client::new(),
            ),
            _process: ProcessGuard::new(child, "tool-diagnostic-test"),
        };
        let task: InferenceTaskRequest = serde_json::from_value(json!({
            "type":"tool_call","prompt":"test",
            "messages":[
                {"role":"assistant","tool_calls":[{"id":"history-call","type":"function","function":{"name":"act","arguments":"{}"}}]},
                {"role":"tool","tool_call_id":"history-call","name":"act","content":"ok"}
            ],
            "schema":[{"type":"function","function":{"name":"act","parameters":{"type":"object"}}}]
        })).unwrap();
        let mut callback = |_: &str| true;
        engine.execute(&task, Some(&mut callback)).unwrap();
        server.join().unwrap();
    }

    #[test]
    fn incomplete_tool_calls_are_never_returned_as_executable() {
        let valid = json!([{"id":"good","function":{"name":"act","arguments":"{}"}}]);
        let invalid = json!([
            {"id":"good","function":{"name":"act","arguments":"{}"}},
            {"id":"bad","function":{"name":"act","arguments":"{\"payload\":\"unfinished"}}
        ]);
        for reason in ["length", "tool_calls"] {
            let output = finish_chat(
                "Some text".into(),
                Some(invalid.clone()),
                true,
                Some(reason),
                Usage::new(4, 12),
                12,
            )
            .unwrap();
            assert!(
                matches!(output.response, InferenceTaskResponse::TruncatedText { partial_text } if partial_text == "Some text")
            );
            assert_eq!(output.usage.completion_tokens, 12);
        }
        let error = finish_chat(
            String::new(),
            Some(invalid),
            true,
            Some("tool_calls"),
            Usage::new(4, 11),
            12,
        )
        .unwrap_err();
        assert_eq!(error.to_string(), INVALID_TOOL_OUTPUT);
        let output = finish_chat(
            String::new(),
            Some(valid),
            true,
            Some("tool_calls"),
            Usage::new(4, 12),
            12,
        )
        .unwrap();
        assert!(matches!(
            output.response,
            InferenceTaskResponse::ToolCall { .. }
        ));
        let partial_markup = "Some text<tool_call><function=act><parameter=text>partial";
        let output = finish_chat(
            partial_markup.into(),
            None,
            true,
            Some("length"),
            Usage::new(4, 12),
            12,
        )
        .unwrap();
        assert!(
            matches!(output.response, InferenceTaskResponse::TruncatedText { partial_text } if partial_text == "Some text")
        );
        assert!(tools::extract_tool_calls(partial_markup).is_none());
    }

    #[test]
    fn preserves_json_and_reports_stream_errors() {
        for (structured, streaming, stream_error, truncated) in [
            (false, false, false, false),
            (false, true, false, false),
            (true, false, false, false),
            (true, false, false, true),
            (true, true, false, false),
            (true, true, false, true),
            (false, true, true, false),
        ] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            let content = if truncated {
                r#"{"answer":"part"#
            } else if structured {
                r#"{"answer":"ok","findings":[{"box":null}]}"#
            } else {
                r#"{"title":"Ceiling fan","design_notes":["Three evenly spaced blades"]}"#
            };
            let schema = if structured {
                json!({"type":"object","required":["answer","findings"],"additionalProperties":false,
                    "properties":{"answer":{"type":"string"},"findings":{"type":"array","items":{"type":"object","properties":{"box":{"type":["array","null"]}}}}}})
            } else {
                json!({})
            };
            let expected = schema.clone();
            let server = std::thread::spawn(move || {
                let (mut socket, _) = listener.accept().unwrap();
                socket
                    .set_read_timeout(Some(Duration::from_secs(10)))
                    .unwrap();
                let mut reader = std::io::BufReader::new(socket.try_clone().unwrap());
                let mut length = 0;
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    if line == "\r\n" {
                        break;
                    }
                    if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        length = value.trim().parse().unwrap();
                    }
                }
                let mut bytes = vec![0; length];
                reader.read_exact(&mut bytes).unwrap();
                let request: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                assert!(request.get("tools").is_none());
                if structured {
                    assert_eq!(
                        request["response_format"],
                        json!({"type":"json_schema","json_schema":{"schema":expected}})
                    );
                } else {
                    assert!(request.get("response_format").is_none());
                }
                let body = if stream_error {
                    format!(
                        "data: {}\n\n",
                        json!({"error":{"code":500,"message":"Unexpected empty grammar stack","type":"server_error"}})
                    )
                } else if streaming {
                    format!(
                        "data: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
                        json!({"choices":[{"delta":{"content":content},"finish_reason":if truncated { "length" } else { "stop" }}]}),
                        json!({"choices":[],"usage":{"prompt_tokens":4,"completion_tokens":12}})
                    )
                } else if truncated {
                    json!({"choices":[{"finish_reason":"length","message":{"content":content,"reasoning_content":"private reasoning"}}],"usage":{"prompt_tokens":4,"completion_tokens":12}}).to_string()
                } else {
                    json!({"choices":[{"message":{"content":content}}],"usage":{"prompt_tokens":4,"completion_tokens":12}}).to_string()
                };
                write!(
                    socket,
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                )
                .unwrap();
            });
            let child = Command::new(std::env::current_exe().unwrap())
                .arg("--list")
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .unwrap();
            let engine = LlamaServerEngine {
                context_limit: 32768,
                id: "fixture".into(),
                inventory_name: None,
                port,
                client: crate::inference::process::SafeBlockingClient::new(
                    reqwest::blocking::Client::new(),
                ),
                _process: ProcessGuard::new(child, "structured-test"),
            };
            let task: InferenceTaskRequest =
                serde_json::from_value(json!({"type":"tool_call","prompt":"test","schema":schema}))
                    .unwrap();
            let mut callback = |_: &str| true;
            let result = engine.execute(&task, if streaming { Some(&mut callback) } else { None });
            if stream_error {
                assert_eq!(
                    result.unwrap_err().to_string(),
                    "llama-server stream error: Unexpected empty grammar stack"
                );
                server.join().unwrap();
                continue;
            }
            let output = result.unwrap();
            let text = match output.response {
                InferenceTaskResponse::Text(text) if !truncated => text,
                InferenceTaskResponse::TruncatedStructuredText { partial_json } if truncated => {
                    partial_json
                }
                response => panic!("Unexpected response: {response:?}"),
            };
            assert_eq!(text, content);
            assert_eq!(output.usage.completion_tokens, 12);
            server.join().unwrap();
        }
    }

    #[test]
    fn parses_rex_omni_bounding_boxes() {
        let raw = "<|object_ref_start|>person<|object_ref_end|><|box_start|><0><35><980><987>, <646><0><999><940><|box_end|><|object_ref_start|>dog<|object_ref_end|><|box_start|><100><200><300><400><|box_end|>";
        let items = parse_rex_omni_detections(raw, 1000, 500);
        assert_eq!(items.len(), 3);
        assert_eq!(items[0].label, "person");
        assert_eq!(items[0].bbox_pixels.x_min, 0);
        assert_eq!(
            items[0].bbox_pixels.x_max,
            ((980.0_f64 / 999.0) * 1000.0).round() as u32
        );
        assert_eq!(items[1].label, "person");
        assert_eq!(items[2].label, "dog");
    }
}

fn parse_rex_omni_detections(text: &str, width: u32, height: u32) -> Vec<DetectionItem> {
    let text = text.split("<|im_end|>").next().unwrap_or(text);
    let mut items = Vec::new();
    let mut rest = text;
    while let Some(ref_start) = rest.find("<|object_ref_start|>") {
        let after_ref = &rest[ref_start + "<|object_ref_start|>".len()..];
        let Some(ref_end) = after_ref.find("<|object_ref_end|>") else {
            break;
        };
        let label = after_ref[..ref_end].trim();
        let after_label = &after_ref[ref_end + "<|object_ref_end|>".len()..];
        let Some(box_start) = after_label.find("<|box_start|>") else {
            rest = after_label;
            continue;
        };
        let after_box_start = &after_label[box_start + "<|box_start|>".len()..];
        let box_end = after_box_start
            .find("<|box_end|>")
            .unwrap_or(after_box_start.len());
        let coords_text = &after_box_start[..box_end];

        for segment in coords_text.split(',') {
            let mut nums = Vec::new();
            let mut s = segment;
            while let Some(open) = s.find('<') {
                let after_open = &s[open + 1..];
                if let Some(close) = after_open.find('>') {
                    if let Ok(val) = after_open[..close].trim().parse::<u32>() {
                        nums.push(val);
                    }
                    s = &after_open[close + 1..];
                } else {
                    break;
                }
            }
            if nums.len() == 4 {
                let x1 = (nums[0].min(999) as f64) / 999.0;
                let y1 = (nums[1].min(999) as f64) / 999.0;
                let x2 = (nums[2].min(999) as f64) / 999.0;
                let y2 = (nums[3].min(999) as f64) / 999.0;
                let (x_min_f, x_max_f) = if x1 <= x2 { (x1, x2) } else { (x2, x1) };
                let (y_min_f, y_max_f) = if y1 <= y2 { (y1, y2) } else { (y2, y1) };
                items.push(DetectionItem {
                    object: "detection".to_string(),
                    index: items.len(),
                    label: label.to_string(),
                    confidence: 1.0,
                    box_: DetectionBox {
                        x: x_min_f,
                        y: y_min_f,
                        width: (x_max_f - x_min_f).max(0.0),
                        height: (y_max_f - y_min_f).max(0.0),
                    },
                    bbox_pixels: DetectionBboxPixels {
                        x_min: (x_min_f * width as f64).round() as u32,
                        y_min: (y_min_f * height as f64).round() as u32,
                        x_max: (x_max_f * width as f64).round() as u32,
                        y_max: (y_max_f * height as f64).round() as u32,
                    },
                    oriented_box: None,
                    mask: None,
                    pose: None,
                    attributes: None,
                });
            }
        }
        rest = &after_box_start[box_end..];
    }
    items
}
