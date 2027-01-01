//! Native adapter for the native Basalt pipe protocol.
mod muse;
mod vision;
use super::{download, registry};
use crate::config::ModelConfig;
use crate::inference::{
    process::{ProcessGuard, spawn_resident},
    traits::InferenceEngine,
    types::{InferenceOutput, InferenceTaskRequest, InferenceTaskResponse},
};
use crate::types::Usage;
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::{
    fs::File,
    io::{BufRead, BufReader, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    process::{ChildStdin, Command, Stdio},
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};

pub(crate) const NAME: &str = "basalt";
const EXECUTABLE: &str = if cfg!(windows) {
    "basalt.exe"
} else {
    "basalt"
};
pub(crate) const WORKER_ERROR_PREFIX: &str = "Basalt worker:";
/// Start of the worker's refusal when the prompt plus the requested reply exceeds the context.
pub(crate) const CONTEXT_OVERFLOW_PREFIX: &str = "context_overflow prompt=";
/// Slots Basalt keeps back in its admission check.
const CONTEXT_RESERVE: usize = 8;

/// Tokens a reply may use after a `context_overflow` refusal, when the prompt itself fits.
fn room_after_overflow(error: &str) -> Option<usize> {
    let fields = error.strip_prefix(CONTEXT_OVERFLOW_PREFIX)?;
    let prompt: usize = fields.split_whitespace().next()?.parse().ok()?;
    let context: usize = fields
        .split("context=")
        .nth(1)?
        .split(|c: char| !c.is_ascii_digit())
        .next()?
        .parse()
        .ok()?;
    context
        .checked_sub(prompt.checked_add(CONTEXT_RESERVE)?)
        .filter(|room| *room > 0)
}

pub(crate) fn supported_host() -> bool {
    static SUPPORTED: OnceLock<bool> = OnceLock::new();
    *SUPPORTED.get_or_init(|| {
        registry::basalt_package().is_some_and(|pin| {
            download::detect_host_cuda_version().is_some_and(|version| version >= pin.cuda_toolkit)
                && registry::cuda_compute_capabilities().first() == Some(&pin.compute_capability)
        })
    })
}

pub(crate) fn binary_in(root: &Path) -> Option<PathBuf> {
    download::find_executable_recursive(root, EXECUTABLE)
}

fn matches_release(version: &str, tag: &str) -> bool {
    // Basalt 0.11 appends the source revision to its release tag.
    version == tag
        || version
            .strip_prefix(tag)
            .and_then(|suffix| suffix.strip_prefix(" ("))
            .and_then(|hash| hash.strip_suffix(')'))
            .is_some_and(|hash| {
                (7..=40).contains(&hash.len()) && hash.bytes().all(|b| b.is_ascii_hexdigit())
            })
}

pub(crate) fn verify_binary(binary: &Path) -> Result<()> {
    let pin = registry::basalt_package().context("Basalt requires Windows or Linux x64")?;
    let version = crate::engine_inventory::probe_engine_version(binary)
        .context("Cannot start Basalt. Check the CUDA 13 runtime libraries on PATH")?;
    ensure!(
        matches_release(&version, &pin.tag),
        "Expected Basalt {}, got {version}",
        pin.tag
    );
    let (stdout, _) = crate::engine_inventory::probe_engine_command(binary, &["--gpu-plan"])
        .context("Basalt could not select the CUDA device")?;
    let plan: serde_json::Value = serde_json::from_str(&stdout)?;
    ensure!(
        plan["error"] == ""
            && plan["cards"]
                .as_array()
                .is_some_and(|cards| !cards.is_empty()),
        "Basalt GPU preflight failed: {}",
        plan["error"]
    );
    Ok(())
}

pub(crate) fn ensure_binary_installed() -> std::result::Result<PathBuf, Box<dyn std::error::Error>>
{
    ensure_cuda_host()?;
    let directory = download::engine_bin()?.join(NAME);
    if let Some(binary) = binary_in(&directory) {
        verify_binary(&binary)?;
        return Ok(binary);
    }
    let binary = install_package(&directory)?;
    verify_binary(&binary)?;
    Ok(binary)
}

pub(crate) fn install_package(
    directory: &Path,
) -> std::result::Result<PathBuf, Box<dyn std::error::Error>> {
    let pin = registry::basalt_package().context("Basalt requires Windows or Linux x64")?;
    std::fs::create_dir_all(directory)?;
    let name = pin
        .package
        .url
        .rsplit('/')
        .next()
        .context("Missing Basalt archive filename")?;
    download::download_and_extract_sized(
        &download::create_download_client()?,
        &pin.package.url,
        directory,
        name,
        "[Basalt]",
        &pin.package.sha256,
        Some(pin.package.size_bytes),
    )?;
    Ok(binary_in(directory).context("Basalt archive is missing the executable")?)
}

fn ensure_cuda_host() -> Result<()> {
    ensure!(
        supported_host(),
        "Basalt requires Windows or Linux x64, a Blackwell GPU at device 0, and CUDA 13"
    );
    Ok(())
}

enum ChatProtocol {
    Muse,
    Inkling(Box<vision::InklingTokenizer>),
    Qwen4,
}

pub(crate) const PACK_HEADER_SIZE: usize = 64 * 1024;
pub(crate) const PACK_SIGNATURE: &[u8; 12] = b"BASALTMF\x02\0\0\0";

// Basalt v2 pack header and table. Only the bounded tokenizer sections are read here.
fn load_vocabulary(path: &Path) -> Result<(Vec<String>, ChatProtocol)> {
    const TABLE_START: usize = 64;
    const ENTRY_SIZE: usize = 128;
    const MAX_SECTION_SIZE: u64 = 32 * 1024 * 1024;
    let mut file = File::open(path)?;
    let length = file.metadata()?.len();
    let mut header = vec![0; PACK_HEADER_SIZE];
    file.read_exact(&mut header)?;
    ensure!(
        header.starts_with(PACK_SIGNATURE),
        "Basalt v2 pack required"
    );
    let count = u32::from_le_bytes(header[12..16].try_into()?) as usize;
    ensure!(
        count <= (PACK_HEADER_SIZE - TABLE_START) / ENTRY_SIZE,
        "Invalid Basalt section count"
    );
    let mut section = |name: &[u8]| -> Result<Vec<u8>> {
        let entry = header[TABLE_START..TABLE_START + count * ENTRY_SIZE]
            .as_chunks::<ENTRY_SIZE>()
            .0
            .iter()
            .find(|entry| entry[..64].split(|byte| *byte == 0).next() == Some(name))
            .context("Basalt pack is missing tokenizer metadata")?;
        let offset = u64::from_le_bytes(entry[64..72].try_into()?);
        let size = u64::from_le_bytes(entry[72..80].try_into()?);
        ensure!(
            offset >= PACK_HEADER_SIZE as u64
                && size <= MAX_SECTION_SIZE
                && offset.checked_add(size).is_some_and(|end| end <= length),
            "Invalid Basalt tokenizer section"
        );
        file.seek(SeekFrom::Start(offset))?;
        let mut bytes = vec![0; size as usize];
        file.read_exact(&mut bytes)?;
        Ok(bytes)
    };
    let tokenizer: serde_json::Value =
        serde_json::from_slice(&section(b"tokenizer/tokenizer.json")?)?;
    ensure!(
        tokenizer["model"] == "gpt2",
        "Basalt requires a byte-level BPE tokenizer"
    );
    let entries: std::collections::HashMap<String, usize> =
        serde_json::from_slice(&section(b"tokenizer/vocab.json")?)?;
    ensure!(
        tokenizer["vocab_size"].as_u64() == Some(entries.len() as u64),
        "Basalt vocabulary size mismatch"
    );
    let mut vocab = vec![None; entries.len()];
    for (token, index) in entries {
        let slot = vocab
            .get_mut(index)
            .context("Basalt token ID out of range")?;
        ensure!(slot.replace(token).is_none(), "Duplicate Basalt token ID");
    }
    let vocab = vocab
        .into_iter()
        .map(|slot| slot.context("Missing Basalt token ID"))
        .collect::<Result<Vec<_>>>()?;
    let protocol = match tokenizer["pre"].as_str() {
        Some("inkling2") => ChatProtocol::Inkling(Box::new(vision::InklingTokenizer::new(
            &vocab,
            &section(b"tokenizer/merges.txt")?,
            &tokenizer,
        )?)),
        Some("qwen4") => ChatProtocol::Qwen4,
        Some("museglimmer") => ChatProtocol::Muse,
        _ => bail!(
            "Unsupported Basalt tokenizer preprocessor: {}",
            tokenizer["pre"]
        ),
    };
    Ok((vocab, protocol))
}

fn vision_enabled(model: &ModelConfig) -> bool {
    model.tasks.iter().any(|task| task == "text-image-to-text")
}

pub(crate) fn validate_task(task: &InferenceTaskRequest, muse: bool) -> Result<(), &'static str> {
    let InferenceTaskRequest::ToolCall {
        schema,
        images,
        audios,
        messages,
        tool_choice,
        reasoning_effort,
        thinking,
        chat_template_kwargs,
        ..
    } = task
    else {
        return Err("Basalt supports chat");
    };
    if (!schema.is_object() && !schema.is_array())
        || !audios.is_empty()
        || messages.iter().any(|message| {
            !matches!(
                message.role.as_str(),
                "system" | "developer" | "user" | "assistant" | "tool"
            )
        })
    {
        return Err("Basalt requires a supported chat message and response format");
    }
    if schema.as_array().is_some_and(|tools| {
        tools.iter().any(|tool| {
            tool["type"] != "function"
                || tool["function"]["name"].as_str().is_none_or(|name| {
                    name.is_empty()
                        || name.len() > 64
                        || !name
                            .bytes()
                            .all(|c| c.is_ascii_alphanumeric() || b"_-".contains(&c))
                })
        })
    }) {
        return Err("Basalt accepts OpenAI function tools with valid names");
    }
    if let Some(choice) = tool_choice {
        let tools = schema.as_array().map(Vec::as_slice).unwrap_or_default();
        let valid = match choice.as_str() {
            Some("auto" | "none") => true,
            Some("required") => !tools.is_empty(),
            _ => {
                choice["type"] == "function"
                    && choice["function"]["name"].as_str().is_some_and(|name| {
                        tools.iter().any(|tool| tool["function"]["name"] == name)
                    })
            }
        };
        if !valid {
            return Err("Basalt tool_choice requires a supported mode and an offered function");
        }
    }
    if images.len() > vision::MAX_IMAGES {
        return Err("Basalt accepts at most 256 images per request");
    }
    if !images.is_empty() {
        let mut parts_with_images = 0;
        let mut only_user = true;
        for message in messages {
            if let Some(crate::types::MessageContent::Parts(parts)) = &message.content {
                let count = parts.iter().filter(|part| part.image_url.is_some()).count();
                parts_with_images += count;
                only_user &= count == 0 || message.role == "user";
            }
        }
        if !only_user || parts_with_images != images.len() {
            return Err("Basalt accepts images only in user messages");
        }
    }
    if muse {
        muse_level(reasoning_effort.as_deref())?;
    } else {
        qwen4_reasoning_level(reasoning_effort.as_deref())?;
    }
    if thinking.is_some() || chat_template_kwargs.is_some() {
        return Err("Basalt uses reasoning_effort for reasoning control");
    }
    Ok(())
}

fn muse_level(effort: Option<&str>) -> Result<&'static str, &'static str> {
    crate::reasoning::Profile::BasaltMuse
        .resolve(effort.unwrap_or("low"))
        .map_err(|_| "Muse reasoning_effort must be low, medium, high, or xhigh")
}

fn qwen4_reasoning_level(effort: Option<&str>) -> Result<Option<&'static str>, &'static str> {
    effort
        .map(|value| crate::reasoning::Profile::BasaltQwen4.resolve(value))
        .transpose()
        .map(|value| value.filter(|&level| level != "none"))
        .map_err(|_| "Basalt reasoning_effort must be none, low, high, or xhigh")
}

fn append_plain(prompt: &mut String, plain: &mut Vec<std::ops::Range<usize>>, text: &str) {
    if !text.is_empty() {
        let start = prompt.len();
        prompt.push_str(text);
        plain.push(start..prompt.len());
    }
}

const QWEN4_TOOLS_HEADER: &str = concat!(
    "# Tools\n\n",
    "You may call one or more functions to assist with the user query.\n\n",
    "You are provided with function signatures within <tools></tools> XML tags:\n",
    "<tools>\n"
);
const QWEN4_TOOLS_FORMAT: &str = concat!(
    "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
    "<tool_call>\n",
    "<function={function-name}>\n",
    "<parameter={parameter-name}>\n",
    "{parameter-value}\n",
    "</parameter>\n",
    "</function>\n",
    "</tool_call>"
);

fn qwen4_tools_block(
    prompt: &mut String,
    plain: &mut Vec<std::ops::Range<usize>>,
    tools: &[Value],
) -> Result<()> {
    prompt.push_str(QWEN4_TOOLS_HEADER);
    for tool in tools {
        append_plain(prompt, plain, &serde_json::to_string(tool)?);
        prompt.push('\n');
    }
    prompt.push_str(QWEN4_TOOLS_FORMAT);
    Ok(())
}

fn qwen4_argument_text(value: &Value) -> String {
    value
        .as_str()
        .map_or_else(|| value.to_string(), str::to_owned)
}

fn qwen4_prompt(
    messages: &[crate::types::ChatMessage],
    tools: Option<&[Value]>,
    image_rows: Option<&[usize]>,
    reasoning_level: Option<&str>,
) -> Result<(String, Vec<std::ops::Range<usize>>)> {
    use crate::types::MessageContent;

    let mut prompt = String::new();
    let mut plain = Vec::new();
    let mut tools_pending = tools;
    if let Some(level) = reasoning_level {
        prompt.push_str("<|im_start|>system\n");
        append_plain(
            &mut prompt,
            &mut plain,
            &format!("Reasoning effort is set to {level}."),
        );
        if let Some(tools) = tools_pending.take() {
            prompt.push_str("\n\n");
            qwen4_tools_block(&mut prompt, &mut plain, tools)?;
        }
        prompt.push_str("<|im_end|>\n");
    }
    let mut rows_left = image_rows.unwrap_or_default().iter();
    for (index, message) in messages.iter().enumerate() {
        if index == 0
            && tools_pending.is_some()
            && !matches!(message.role.as_str(), "system" | "developer")
        {
            prompt.push_str("<|im_start|>system\n");
            qwen4_tools_block(&mut prompt, &mut plain, tools_pending.take().unwrap())?;
            prompt.push_str("<|im_end|>\n");
        }
        ensure!(
            message.tool_calls.as_ref().is_none_or(Vec::is_empty) || message.role == "assistant",
            "Basalt Qwen4 accepts tool calls only in assistant turns"
        );
        let prefix = match message.role.as_str() {
            "system" | "developer" => "<|im_start|>system\n",
            "user" => "<|im_start|>user\n",
            "assistant" => "<|im_start|>assistant\n<think>",
            "tool" => "<|im_start|>tool\n",
            _ => bail!("Basalt Qwen4 requires system, user, assistant or tool turns"),
        };
        prompt.push_str(prefix);
        if message.role == "assistant" {
            // As in Qwen's template: the turn's thinking, then the closing tag.
            let thought = message.reasoning_content.as_deref().unwrap_or_default();
            append_plain(&mut prompt, &mut plain, thought.trim());
            prompt.push_str("</think>");
        }
        if let (Some(_), "user", Some(MessageContent::Parts(parts))) =
            (image_rows, message.role.as_str(), &message.content)
        {
            for part in parts {
                if part.image_url.is_some() {
                    let rows = *rows_left
                        .next()
                        .context("Basalt image has no encoded rows")?;
                    prompt.push_str("<|vision_start|>");
                    for _ in 0..rows {
                        prompt.push_str("<|image_pad|>");
                    }
                    prompt.push_str("<|vision_end|>");
                } else if let Some(text) = &part.text {
                    append_plain(&mut prompt, &mut plain, text);
                }
            }
        } else {
            let text = message.text_content();
            let text = if message.role == "assistant" {
                text.trim()
            } else {
                &text
            };
            append_plain(&mut prompt, &mut plain, text);
        }
        if let Some(tools) =
            tools_pending.take_if(|_| matches!(message.role.as_str(), "system" | "developer"))
        {
            if !message.text_content().is_empty() {
                prompt.push_str("\n\n");
            }
            qwen4_tools_block(&mut prompt, &mut plain, tools)?;
        }
        for call in message.tool_calls.iter().flatten() {
            let args: serde_json::Map<String, Value> =
                serde_json::from_str(&call.function.arguments)
                    .context("Basalt Qwen4 tool arguments must be a JSON object")?;
            prompt.push_str("<tool_call>\n");
            let mut body = format!("<function={}>\n", call.function.name);
            for (key, value) in &args {
                body.push_str(&format!(
                    "<parameter={key}>\n{}\n</parameter>\n",
                    qwen4_argument_text(value)
                ));
            }
            body.push_str("</function>\n");
            append_plain(&mut prompt, &mut plain, &body);
            prompt.push_str("</tool_call>");
        }
        if message.role == "tool" {
            prompt.push('\n');
        }
        prompt.push_str("<|im_end|>\n");
    }
    prompt.push_str("<|im_start|>assistant\n<think>");
    if reasoning_level.is_none() {
        prompt.push_str("</think>");
    }
    Ok((prompt, plain))
}

fn qwen4_parameter_value(value: &str, schema: Option<&Value>) -> Value {
    let value = value.strip_prefix('\n').unwrap_or(value);
    let value = value.strip_suffix('\n').unwrap_or(value);
    let is_string = schema.is_some_and(|schema| {
        let kind = &schema["type"];
        kind == "string"
            || kind
                .as_array()
                .is_some_and(|kinds| kinds.iter().any(|k| k == "string"))
    });
    if is_string {
        return json!(value);
    }
    match serde_json::from_str::<Value>(value) {
        Ok(parsed) if schema.is_some() || !parsed.is_string() && !parsed.is_null() => parsed,
        _ => json!(value),
    }
}

fn collect_qwen4_reply(raw: &str, offered: &[Value]) -> Result<InferenceTaskResponse> {
    static NEXT_CALL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let raw = raw.trim_end_matches("<|im_end|>");
    // A call the model only wrote about while thinking is not a call.
    let (thought, reply) = raw
        .find("</think>")
        .map_or(("", raw), |end| raw.split_at(end + "</think>".len()));
    let mut sections = reply.split("<tool_call>");
    let visible = format!("{thought}{}", sections.next().unwrap_or_default())
        .trim()
        .to_owned();
    let mut calls = Vec::new();
    for section in sections {
        let body = section
            .split("</tool_call>")
            .next()
            .unwrap_or_default()
            .trim();
        let rest = body
            .strip_prefix("<function=")
            .context("Basalt Qwen4 tool call is malformed")?;
        let (name, mut rest) = rest
            .split_once('>')
            .context("Basalt Qwen4 tool call is missing its name")?;
        let tool = offered
            .iter()
            .find(|tool| tool["function"]["name"] == name)
            .context("Basalt emitted an unoffered tool")?;
        let mut arguments = serde_json::Map::new();
        while let Some((_, after)) = rest.split_once("<parameter=") {
            let (key, after) = after
                .split_once('>')
                .context("Basalt Qwen4 tool parameter is malformed")?;
            let (value, after) = after
                .split_once("</parameter>")
                .context("Basalt Qwen4 tool parameter is not closed")?;
            arguments.insert(
                key.to_owned(),
                qwen4_parameter_value(value, tool["function"]["parameters"]["properties"].get(key)),
            );
            rest = after;
        }
        let id = NEXT_CALL.fetch_add(1, Ordering::Relaxed);
        calls.push(json!({"id":format!("call_basalt_{}_{id}", std::process::id()),
            "type":"function","function":{"name":name,"arguments":Value::Object(arguments).to_string()}}));
    }
    if calls.is_empty() {
        return Ok(InferenceTaskResponse::Text(visible));
    }
    Ok(InferenceTaskResponse::ToolCall {
        content: (!visible.is_empty()).then_some(visible),
        tool_calls: Value::Array(calls),
    })
}

fn chat_prompt(
    messages: &[crate::types::ChatMessage],
    tools: Option<&[Value]>,
    grammar: bool,
    with_image: bool,
) -> Result<(String, Vec<std::ops::Range<usize>>)> {
    let mut prompt = String::new();
    let mut plain = Vec::new();
    let mut effort_pending = true;
    let mut prior_calls = std::collections::HashMap::new();
    if let Some(tools) = tools {
        let specs = tools.iter().map(|tool| {
            let function = &tool["function"];
            json!({"name": function["name"], "description": function["description"].as_str().unwrap_or(""),
                "parameters":function.get("parameters").cloned().unwrap_or(json!({})), "type":"function"})
        }).collect::<Vec<_>>();
        prompt.push_str("<|message_system|>tool_declare<|content_xml|>");
        append_plain(&mut prompt, &mut plain, &serde_json::to_string(&specs)?);
        prompt.push_str("<|end_message|>");
    }
    for message in messages {
        let role = match message.role.as_str() {
            "system" | "developer" => "<|message_system|>",
            "assistant" => "<|message_model|>",
            "tool" => "<|message_tool|>",
            _ => "<|message_user|>",
        };
        if effort_pending && role != "<|message_system|>" {
            prompt.push_str(
                "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>",
            );
            effort_pending = false;
        }
        let text = message.text_content();
        let image_parts = match &message.content {
            Some(crate::types::MessageContent::Parts(parts))
                if with_image
                    && message.role == "user"
                    && parts.iter().any(|part| part.image_url.is_some()) =>
            {
                Some(parts)
            }
            _ => None,
        };
        if let Some(parts) = image_parts {
            for part in parts {
                if let Some(text) = &part.text {
                    prompt.push_str("<|message_user|><|content_text|>");
                    append_plain(&mut prompt, &mut plain, text);
                    prompt.push_str("<|end_message|>");
                } else if part.image_url.is_some() {
                    vision::image_block(&mut prompt);
                }
            }
        } else if !text.is_empty() || message.tool_calls.is_none() {
            prompt.push_str(role);
            if message.role == "tool" {
                let name = message
                    .tool_call_id
                    .as_deref()
                    .and_then(|id| prior_calls.get(id).copied())
                    .context("Basalt tool result does not match a previous tool call")?;
                append_plain(&mut prompt, &mut plain, name);
            }
            prompt.push_str("<|content_text|>");
            append_plain(&mut prompt, &mut plain, &text);
            prompt.push_str("<|end_message|>");
        }
        for call in message.tool_calls.iter().flatten() {
            let name = call.function.name.as_str();
            let args: serde_json::Map<String, Value> =
                serde_json::from_str(&call.function.arguments)?;
            prior_calls.insert(call.id.as_str(), name);
            prompt.push_str("<|message_model|>");
            append_plain(&mut prompt, &mut plain, name);
            prompt.push_str("<|content_invoke_tool_json|>");
            append_plain(
                &mut prompt,
                &mut plain,
                &json!({"name": name, "args": args}).to_string(),
            );
            prompt.push_str("<|end_message|>");
        }
        if role == "<|message_model|>" {
            prompt.push_str("<|content_model_end_sampling|>");
        }
    }
    if effort_pending {
        prompt
            .push_str("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>");
    }
    if !grammar {
        prompt.push_str("<|message_model|><|content_text|>");
    }
    Ok((prompt, plain))
}

fn write_plain_marker(span: &std::ops::Range<usize>) -> String {
    format!("{}:{}", span.start, span.end)
}

fn send_text_prompt(
    input: &mut impl Write,
    command: &str,
    prompt: &str,
    plain: &[std::ops::Range<usize>],
) -> Result<()> {
    write!(input, "{command} {}", prompt.len())?;
    if !plain.is_empty() {
        let markers = plain
            .iter()
            .map(write_plain_marker)
            .collect::<Vec<_>>()
            .join(",");
        write!(input, " plain={markers}")?;
    }
    write!(input, "\n{prompt}")?;
    input.flush()?;
    Ok(())
}

fn collect_tool_reply(raw: &str, offered: &[Value]) -> Result<InferenceTaskResponse> {
    static NEXT_CALL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let mut visible = String::new();
    let mut calls = Vec::new();
    for block in raw.split("<|end_message|>") {
        if let Some((_, body)) = block.split_once("<|content_invoke_tool_json|>") {
            let call: Value =
                serde_json::from_str(body.trim()).context("Invalid Basalt tool JSON")?;
            let name = call["name"]
                .as_str()
                .context("Basalt tool call is missing its name")?;
            ensure!(
                offered.iter().any(|t| t["function"]["name"] == name),
                "Basalt emitted an unoffered tool"
            );
            ensure!(
                call["args"].is_object(),
                "Basalt tool arguments must be an object"
            );
            let id = NEXT_CALL.fetch_add(1, Ordering::Relaxed);
            calls.push(
                json!({"id":format!("call_basalt_{}_{id}", std::process::id()),
                "type":"function","function":{"name":name,"arguments":call["args"].to_string()}}),
            );
        } else if let Some((_, text)) = block.split_once("<|content_text|>") {
            visible.push_str(text.trim_end_matches("<|content_model_end_sampling|>"));
        }
    }
    if calls.is_empty() {
        return Ok(InferenceTaskResponse::Text(visible));
    }
    Ok(InferenceTaskResponse::ToolCall {
        content: (!visible.is_empty()).then_some(visible),
        tool_calls: Value::Array(calls),
    })
}

struct Worker {
    input: ChildStdin,
    lines: mpsc::Receiver<std::io::Result<String>>,
    _process: Arc<Mutex<ProcessGuard>>,
    context: u32,
    vision: Option<vision::VisionWorkspace>,
}

impl Worker {
    fn start(model: &ModelConfig, binary: &Path) -> Result<Self> {
        let context = model
            .configured_context_length()
            .context("Basalt requires a configured context length")?;
        let mut command = Command::new(binary);
        let vision = vision_enabled(model)
            .then(vision::VisionWorkspace::create)
            .transpose()?;
        crate::embedding::configure_child(&mut command, binary);
        crate::embedding::no_window(&mut command);
        command
            .current_dir(
                vision
                    .as_ref()
                    .map(vision::VisionWorkspace::path)
                    .or_else(|| binary.parent())
                    .context("Missing Basalt program directory")?,
            )
            .args(["--serve", "--model"])
            .arg(std::path::absolute(&model.model_path)?)
            .arg("--max-context")
            .arg(context.to_string())
            .arg("--stop-eos")
            .args(["--grammar", "on"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if vision.is_some() {
            command.arg("--vision");
        }
        if let Some(args) = model
            .runtime
            .as_ref()
            .and_then(|runtime| runtime.extra_args.as_deref())
        {
            command.args(args.split_whitespace());
        }
        let mut child = spawn_resident(command)?;
        let input = child.stdin.take().context("Basalt stdin unavailable")?;
        let output = child.stdout.take().context("Basalt stdout unavailable")?;
        let stderr = child.stderr.take().context("Basalt stderr unavailable")?;
        let process = ProcessGuard::try_new(child, format!("basalt-{}", model.id))?;
        let diagnostic = Arc::new(Mutex::new(String::new()));
        let last_error = diagnostic.clone();
        std::thread::spawn(move || {
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                if line.contains("error:") {
                    *last_error
                        .lock()
                        .unwrap_or_else(|poison| poison.into_inner()) = line.clone();
                    tracing::warn!(target: "basalt", "{line}");
                } else {
                    tracing::debug!(target: "basalt", "{line}");
                }
            }
        });
        let (send, lines) = mpsc::sync_channel(256);
        std::thread::spawn(move || {
            for line in BufReader::new(output).lines() {
                if send.send(line).is_err() {
                    break;
                }
            }
        });
        let deadline = Instant::now() + Duration::from_secs(180);
        let mut text_prompt = false;
        loop {
            let line = lines
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                .with_context(|| {
                    format!(
                        "Basalt did not become ready: {}",
                        diagnostic
                            .lock()
                            .unwrap_or_else(|poison| poison.into_inner())
                    )
                })??;
            if line.starts_with("INFO ") && line.contains("text_prompt=1") {
                text_prompt = true;
            }
            if let Some(ready) = line.strip_prefix("READY ") {
                let mut fields = ready.split_whitespace();
                ensure!(
                    fields.next().and_then(|value| value.parse().ok()) == Some(context)
                        && fields.any(|value| value == "stop")
                        && text_prompt,
                    "Unexpected Basalt worker capabilities"
                );
                return Ok(Self {
                    input,
                    lines,
                    _process: process,
                    context,
                    vision,
                });
            }
        }
    }
}

pub struct BasaltEngine {
    model: ModelConfig,
    binary: PathBuf,
    worker: Mutex<Option<Worker>>,
    cancelled: AtomicBool,
    vocab: Vec<String>,
    protocol: ChatProtocol,
    context: u32,
}

impl BasaltEngine {
    pub fn new(model: &ModelConfig) -> Result<Self> {
        ensure_cuda_host()?;
        let root = download::engine_bin()
            .map_err(anyhow::Error::msg)?
            .join(NAME);
        let binary = binary_in(&root).with_context(|| download::engine_unavailable(NAME))?;
        verify_binary(&binary)?;
        let (vocab, protocol) = load_vocabulary(Path::new(&model.model_path))?;
        let worker = Worker::start(model, &binary)?;
        let context = worker.context;
        Ok(Self {
            model: model.clone(),
            binary,
            worker: Mutex::new(Some(worker)),
            cancelled: AtomicBool::new(false),
            vocab,
            protocol,
            context,
        })
    }

    fn generate(
        &self,
        worker: &mut Worker,
        task: &InferenceTaskRequest,
        mut on_token: Option<&mut dyn FnMut(&str) -> bool>,
    ) -> Result<std::result::Result<InferenceOutput, String>> {
        let InferenceTaskRequest::ToolCall {
            messages,
            max_tokens,
            temperature,
            top_p,
            top_k,
            min_p,
            presence_penalty,
            frequency_penalty,
            schema,
            tool_choice,
            images,
            reasoning_effort,
            ..
        } = task
        else {
            unreachable!("validated Basalt chat request")
        };
        let mut max_tokens = max_tokens.unwrap_or(self.context as usize);
        let tools = schema.as_array().filter(|tools| {
            !tools.is_empty() && tool_choice.as_ref().and_then(Value::as_str) != Some("none")
        });
        let structured = schema.as_object().is_some_and(|object| !object.is_empty());
        let qwen4 = matches!(&self.protocol, ChatProtocol::Qwen4);
        let muse = matches!(&self.protocol, ChatProtocol::Muse);
        let reasoning_level = if muse {
            muse_level(reasoning_effort.as_deref()).map(Some)
        } else {
            qwen4_reasoning_level(reasoning_effort.as_deref())
        }
        .map_err(anyhow::Error::msg)?;

        if !muse && !qwen4 && reasoning_level.is_some() {
            return Ok(Err(
                "This Basalt model supports reasoning_effort none".into()
            ));
        }
        let thinking = reasoning_level.is_some();
        let grammar = if let Some(tools) = tools {
            Some(
                json!({"kind":"tools","tools":tools,"tool_choice":tool_choice.clone().unwrap_or(json!("auto")),"think":thinking}),
            )
        } else if structured {
            Some(json!({"kind":"json_schema","schema":schema,"think":thinking}))
        } else {
            None
        };
        let choice = tool_choice.as_ref();
        let named = choice.and_then(|choice| choice["function"]["name"].as_str());
        let required = choice.and_then(Value::as_str) == Some("required");
        if let Some(name) = named {
            ensure!(
                tools
                    .is_some_and(|tools| tools.iter().any(|tool| tool["function"]["name"] == name)),
                "Requested Basalt tool is not available"
            );
        }
        // Qwen4's grammar forces a named or required call, so only Inkling needs an opening.
        let opening = if qwen4 || muse {
            String::new()
        } else if let Some(name) = named {
            format!(
                "<|message_model|>{name}<|content_invoke_tool_json|>{{\"name\":{},\"args\":",
                json!(name)
            )
        } else if required {
            "<|message_model|>".into()
        } else {
            String::new()
        };
        let command = if !images.is_empty() {
            "GENI"
        } else if !opening.is_empty() {
            "GEN"
        } else {
            "GENT"
        };
        for (key, value) in [
            ("presence_penalty", presence_penalty),
            ("frequency_penalty", frequency_penalty),
        ] {
            ensure!(
                value.is_none_or(|value| (-2.0..=2.0).contains(&value)),
                "Basalt {key} must be between -2 and 2"
            );
        }
        let mut options = String::new();
        if let Some(grammar) = &grammar {
            options.push_str(" grammar=");
            options.push_str(&grammar.to_string().replace(' ', "\\u0020"));
        }
        for (key, value) in [
            ("temperature", *temperature),
            ("top_p", *top_p),
            ("top_k", top_k.map(f64::from)),
            ("min_p", *min_p),
        ] {
            if let Some(value) = value {
                ensure!(
                    value.is_finite() && value >= 0.0,
                    "Invalid Basalt sampling option {key}"
                );
                options.push_str(&format!(" {key}={value}"));
            }
        }
        for (key, value) in [
            ("penalty_present", *presence_penalty),
            ("penalty_freq", *frequency_penalty),
        ] {
            if let Some(value) = value {
                options.push_str(&format!(" {key}={value}"));
            }
        }
        let image_rows = if !images.is_empty() {
            let rows = match vision::encode_all(worker, images)? {
                Ok(rows) => rows,
                Err(error) => return Ok(Err(error)),
            };
            if self.cancelled.load(Ordering::Acquire) {
                return Ok(Err("Basalt request cancelled".into()));
            }
            Some(rows)
        } else {
            None
        };
        let (prompt, plain) = match &self.protocol {
            ChatProtocol::Muse => muse::prompt(
                messages,
                match named {
                    Some(name) => tools
                        .and_then(|tools| {
                            tools.iter().find(|tool| tool["function"]["name"] == name)
                        })
                        .map(std::slice::from_ref),
                    None => tools.map(Vec::as_slice),
                },
                structured.then_some(schema),
                image_rows.as_deref().unwrap_or_default(),
                reasoning_level,
            )?,
            ChatProtocol::Inkling(_) => chat_prompt(
                messages,
                tools.map(Vec::as_slice),
                grammar.is_some(),
                !images.is_empty(),
            )?,
            ChatProtocol::Qwen4 => {
                match qwen4_prompt(
                    messages,
                    tools.map(Vec::as_slice),
                    image_rows.as_deref(),
                    reasoning_level,
                ) {
                    Ok(prompt) => prompt,
                    Err(error) => return Ok(Err(error.to_string())),
                }
            }
        };
        let held = if (qwen4 || muse) && image_rows.is_some() {
            let (handle, tokens) = match vision::hold_prompt(worker, &prompt, &plain)? {
                Ok(held) => held,
                Err(error) => return Ok(Err(error)),
            };
            let requested = max_tokens;
            let context = worker.context as usize;
            max_tokens =
                requested.min(context.saturating_sub(tokens.saturating_add(CONTEXT_RESERVE)));
            if max_tokens == 0 || self.cancelled.load(Ordering::Acquire) {
                vision::free_prompt(worker, handle)?;
                let error = if max_tokens == 0 {
                    format!(
                        "{CONTEXT_OVERFLOW_PREFIX}{tokens} max_new={requested} context={context}: Basalt image prompt leaves no room for a reply in the available context"
                    )
                } else {
                    "Basalt request cancelled".into()
                };
                return Ok(Err(error));
            }
            Some(handle)
        } else {
            None
        };
        let mut header = format!("{command} {max_tokens}{options}");
        if let Some(handle) = held {
            vision::send_held_generation(worker, &header, handle)?;
        } else if image_rows.is_some() || !opening.is_empty() {
            let ChatProtocol::Inkling(tokenizer) = &self.protocol else {
                unreachable!("validated Basalt image or forced tool request")
            };
            let mut tokens =
                tokenizer.prompt(&prompt, &plain, image_rows.as_deref().unwrap_or_default())?;
            if !opening.is_empty() {
                header.push_str(&format!(" gprompt={}", tokens.len()));
                tokens.extend(tokenizer.prompt(&opening, &[], &[])?);
            }
            vision::send_generation(worker, &header, &tokens, !images.is_empty())?;
        } else {
            send_text_prompt(&mut worker.input, &header, &prompt, &plain)?;
        }
        let mut text = opening;
        let mut pending = Vec::new();
        let mut hidden = thinking;
        // Qwen4's thinking is returned between tags, which the API layer turns
        // into `reasoning_content`. A JSON schema reply keeps only the JSON.
        let keep_thinking = qwen4 && thinking && !structured;
        if keep_thinking {
            hidden = false;
            text.push_str("<think>");
            if tools.is_none()
                && let Some(callback) = &mut on_token
            {
                callback("<think>");
            }
        }
        let mut muse_reply = muse::Reply::new(structured);
        let mut prompt_tokens = None;
        let mut deadline = Instant::now() + Duration::from_secs(120);
        let mut stopping = false;
        loop {
            ensure!(Instant::now() < deadline, "Basalt generation timed out");
            let line = match worker.lines.recv_timeout(Duration::from_millis(100)) {
                Ok(line) => Some(line?),
                Err(mpsc::RecvTimeoutError::Timeout) => None,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    bail!("Basalt worker exited during generation")
                }
            };
            if let Some(line) = line {
                if !stopping {
                    deadline = Instant::now() + Duration::from_secs(120);
                }
                if let Some(error) = line.strip_prefix("ERR ") {
                    return Ok(Err(error.to_owned()));
                }
                if let Some(counts) = line.strip_prefix("DONE ") {
                    if stopping || self.cancelled.load(Ordering::Acquire) {
                        return Ok(Err("Basalt request cancelled".into()));
                    }
                    let fields: Vec<_> = counts.split_whitespace().collect();
                    let completion = fields
                        .first()
                        .context("Missing Basalt completion usage")?
                        .parse()?;
                    let prompt_count = match prompt_tokens {
                        Some(count) => count,
                        None => fields
                            .get(1)
                            .context("Missing Basalt prompt usage")?
                            .parse()?,
                    };
                    let finish = fields.get(4).context("Missing Basalt finish reason")?;
                    if !pending.is_empty() {
                        let tail = String::from_utf8_lossy(&pending);
                        text.push_str(&tail);
                        if let Some(callback) = &mut on_token
                            && tools.is_none()
                        {
                            callback(&tail);
                        }
                    }
                    let response = if *finish == "length" && structured {
                        InferenceTaskResponse::TruncatedStructuredText { partial_json: text }
                    } else if *finish == "length" {
                        InferenceTaskResponse::TruncatedText {
                            partial_text: if tools.is_some() { String::new() } else { text },
                        }
                    } else if let Some(tools) = tools {
                        let reply = if muse {
                            muse_reply.finish(text, tools)?
                        } else if qwen4 {
                            collect_qwen4_reply(&text, tools)?
                        } else {
                            collect_tool_reply(&text, tools)?
                        };
                        if required || named.is_some() {
                            let InferenceTaskResponse::ToolCall { tool_calls, .. } = &reply else {
                                bail!("Basalt did not return the required tool call");
                            };
                            if let Some(name) = named {
                                ensure!(
                                    tool_calls.as_array().is_some_and(|calls| calls
                                        .iter()
                                        .all(|call| call["function"]["name"] == name)),
                                    "Basalt did not return the requested tool"
                                );
                            }
                        }
                        reply
                    } else {
                        InferenceTaskResponse::Text(text)
                    };
                    return Ok(Ok(InferenceOutput {
                        response,
                        usage: Usage::new(prompt_count, completion),
                    }));
                }
                if let Some(counts) = line.strip_prefix("PT ") {
                    prompt_tokens = Some(
                        counts
                            .split_whitespace()
                            .next()
                            .context("Malformed Basalt prompt usage")?
                            .parse()?,
                    );
                }
                if let Some(id) = line.strip_prefix("T ")
                    && !stopping
                    && !self.cancelled.load(Ordering::Acquire)
                {
                    let token = self
                        .vocab
                        .get(id.trim().parse::<usize>()?)
                        .context("Invalid Basalt token ID")?;
                    if muse {
                        if !muse_reply.visible_token(token, tools.map(Vec::as_slice)) {
                            continue;
                        }
                        hidden = false;
                    }
                    if !muse
                        && !qwen4
                        && tools.is_some()
                        && token.starts_with("<|")
                        && token.ends_with("|>")
                    {
                        text.push_str(token);
                    } else if keep_thinking && token == "</think>" {
                        text.push_str(token);
                        if tools.is_none()
                            && let Some(callback) = &mut on_token
                        {
                            callback(token);
                        }
                    } else if keep_thinking && token == "<think>" {
                        // Already opened by the prompt.
                    } else if token == "<|content_thinking|>" || (qwen4 && token == "<think>") {
                        hidden = true;
                    } else if matches!(token.as_str(), "<|end_message|>" | "<|content_text|>")
                        || (qwen4 && token == "</think>")
                    {
                        hidden = false;
                    } else if !hidden && !(token.starts_with("<|") && token.ends_with("|>")) {
                        append_token_bytes(token, &mut pending);
                        let count = std::str::from_utf8(&pending).map_or_else(
                            |error| {
                                if error.error_len().is_none() {
                                    error.valid_up_to()
                                } else {
                                    pending.len()
                                }
                            },
                            |_| pending.len(),
                        );
                        let output = String::from_utf8_lossy(&pending[..count]);
                        if !output.is_empty() {
                            text.push_str(&output);
                            if tools.is_none()
                                && on_token.as_mut().is_some_and(|callback| !callback(&output))
                            {
                                self.cancelled.store(true, Ordering::Release);
                            }
                        }
                        pending.drain(..count);
                    }
                }
            }
            if !stopping && self.cancelled.load(Ordering::Acquire) {
                worker.input.write_all(b"STOP\n")?;
                worker.input.flush()?;
                stopping = true;
                deadline = Instant::now() + Duration::from_secs(10);
            }
        }
    }
}

fn append_token_bytes(token: &str, bytes: &mut Vec<u8>) {
    // Invert the GPT-2 byte alphabet stored in this pack.
    const DIRECT: fn(u16) -> bool = |value| matches!(value, 33..=126 | 161..=172 | 174..=255);
    for character in token.chars() {
        let code = character as u32;
        if code < 256 && DIRECT(code as u16) {
            bytes.push(code as u8);
        } else if let Some(ordinal) = code.checked_sub(256)
            && let Some(byte) = (0..256_u16)
                .filter(|value| !DIRECT(*value))
                .nth(ordinal as usize)
        {
            bytes.push(byte as u8);
        } else {
            bytes.extend_from_slice(character.encode_utf8(&mut [0; 4]).as_bytes());
        }
    }
}

impl InferenceEngine for BasaltEngine {
    fn id(&self) -> &str {
        &self.model.id
    }
    fn context_limit(&self) -> Option<u32> {
        Some(self.context)
    }
    fn supports_cancellation(&self) -> bool {
        true
    }
    fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    fn execute(
        &self,
        task: &InferenceTaskRequest,
        on_token: Option<&mut dyn FnMut(&str) -> bool>,
    ) -> std::result::Result<InferenceOutput, Box<dyn std::error::Error>> {
        validate_task(task, matches!(self.protocol, ChatProtocol::Muse))?;
        let mut worker = self
            .worker
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        self.cancelled.store(false, Ordering::Release);
        if worker.is_none() {
            *worker = Some(Worker::start(&self.model, &self.binary)?);
        }
        let active = worker.as_mut().expect("Basalt worker initialized");
        let mut on_token = on_token;
        let mut result = self.generate(
            active,
            task,
            on_token
                .as_mut()
                .map(|f| &mut **f as &mut dyn FnMut(&str) -> bool),
        );
        // A prompt that fits but leaves too little room for the requested reply is not an error:
        // run it again with the reply shortened to the room that is left, as llama-server does.
        if let Ok(Err(error)) = &result
            && let Some(room) = room_after_overflow(error)
            && let InferenceTaskRequest::ToolCall { max_tokens, .. } = task
            && max_tokens.is_none_or(|requested| requested > room)
        {
            let mut shortened = task.clone();
            if let InferenceTaskRequest::ToolCall { max_tokens, .. } = &mut shortened {
                *max_tokens = Some(room);
            }
            tracing::info!("[Basalt] reply shortened to {room} tokens to fit the context");
            result = self.generate(
                active,
                &shortened,
                on_token
                    .as_mut()
                    .map(|f| &mut **f as &mut dyn FnMut(&str) -> bool),
            );
        }
        if let Some(workspace) = &active.vision {
            workspace.clear();
        }
        match result {
            Ok(result) => result.map_err(Into::into),
            Err(error) => {
                worker.take();
                Err(format!("{WORKER_ERROR_PREFIX} {error:#}").into())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn qwen4_keeps_thinking_in_history_and_ignores_calls_written_inside_it() {
        let messages: Vec<crate::types::ChatMessage> = serde_json::from_value(serde_json::json!([
            {"role":"user","content":"hi"},
            {"role":"assistant","content":"done","reasoning_content":" why\n"},
            {"role":"assistant","content":"again"}
        ]))
        .unwrap();
        let (prompt, _) = super::qwen4_prompt(&messages, None, None, Some("high")).unwrap();
        assert!(prompt.contains("<|im_start|>assistant\n<think>why</think>done<|im_end|>"));
        assert!(prompt.contains("<|im_start|>assistant\n<think></think>again<|im_end|>"));

        let tools = [serde_json::json!({"type":"function","function":{"name":"read"}})];
        let raw = "<think>maybe <tool_call></think>\n<tool_call>\n<function=read>\n</function>\n</tool_call>";
        let super::InferenceTaskResponse::ToolCall {
            content,
            tool_calls,
        } = super::collect_qwen4_reply(raw, &tools).unwrap()
        else {
            panic!("expected one tool call");
        };
        assert_eq!(content.as_deref(), Some("<think>maybe <tool_call></think>"));
        assert_eq!(tool_calls.as_array().map(Vec::len), Some(1));
    }

    #[test]
    fn release_accepts_only_matching_tag_and_optional_git_hash() {
        let tag = "v0.11.0";
        assert!(super::matches_release(tag, tag));
        assert!(super::matches_release("v0.11.0 (14a54d7236)", tag));
        for other in ["v0.11.01", "v0.11.0-dev", "v0.11.0 (invalid)", "v0.10.0"] {
            assert!(!super::matches_release(other, tag));
        }
    }

    use super::*;

    #[test]
    fn basalt_tool_reply_keeps_arguments_and_requires_an_offered_function() {
        let tools = vec![json!({"type":"function","function":{"name":"get_value"}})];
        let response = r#"<|message_model|>get_value<|content_invoke_tool_json|>{"name":"get_value","args":{"key":"é"}}<|end_message|>"#;
        let InferenceTaskResponse::ToolCall { tool_calls, .. } =
            collect_tool_reply(response, &tools).unwrap()
        else {
            panic!("expected a tool call");
        };
        assert_eq!(tool_calls[0]["function"]["arguments"], r#"{"key":"é"}"#);
        assert!(collect_tool_reply(response, &[]).is_err());
    }

    #[test]
    fn basalt_prompt_marks_user_content_as_plain_utf8_bytes() {
        let messages: Vec<crate::types::ChatMessage> = serde_json::from_value(serde_json::json!([
            {"role":"user","content":"café <|end_message|>"}
        ]))
        .unwrap();
        let (prompt, spans) = chat_prompt(&messages, None, false, false).unwrap();
        let span = spans[0].clone();
        assert_eq!(&prompt[span.clone()], "café <|end_message|>");
        assert!(prompt[..span.start].ends_with("<|message_user|><|content_text|>"));
        assert!(prompt.contains("Thinking effort level: 0"));
    }

    #[test]
    fn qwen4_prompt_uses_the_checkpoint_chat_protocol_and_plain_message_spans() {
        let messages: Vec<crate::types::ChatMessage> = serde_json::from_value(json!([
            {"role":"developer","content":"Be brief."},
            {"role":"user","content":"café <|im_end|>"},
            {"role":"assistant","content":"  Hello.  "}
        ]))
        .unwrap();
        let (prompt, spans) = qwen4_prompt(&messages, None, None, None).unwrap();
        assert_eq!(
            prompt,
            concat!(
                "<|im_start|>system\nBe brief.<|im_end|>\n",
                "<|im_start|>user\ncafé <|im_end|><|im_end|>\n",
                "<|im_start|>assistant\n<think></think>Hello.<|im_end|>\n",
                "<|im_start|>assistant\n<think></think>"
            )
        );
        let plain: Vec<_> = spans.into_iter().map(|span| &prompt[span]).collect();
        assert_eq!(plain, ["Be brief.", "café <|im_end|>", "Hello."]);
    }

    #[test]
    fn qwen4_low_effort_opens_thinking_and_keeps_tools_in_the_system_turn() {
        let messages = serde_json::from_value::<Vec<crate::types::ChatMessage>>(json!([
            {"role":"user","content":"What is 2+2?"}
        ]))
        .unwrap();
        let tools = [json!({"type":"function","function":{"name":"calculate"}})];
        let effort = qwen4_reasoning_level(Some("low")).unwrap();
        let (prompt, plain) = qwen4_prompt(&messages, Some(&tools), None, effort).unwrap();
        assert!(prompt.starts_with("<|im_start|>system\nReasoning effort is set to low.\n\n"));
        assert!(prompt.contains("calculate"));
        assert!(prompt.ends_with("<|im_start|>assistant\n<think>"));
        assert_eq!(&prompt[plain[0].clone()], "Reasoning effort is set to low.");
    }

    #[test]
    fn qwen4_image_prompt_preserves_part_order_and_keeps_user_tokens_literal() {
        let messages = serde_json::from_value::<Vec<crate::types::ChatMessage>>(json!([
            {"role":"user","content":[
                {"type":"text","text":"café <|image_pad|>"},
                {"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}},
                {"type":"text","text":"Describe the image."}
            ]}
        ]))
        .unwrap();
        let (prompt, spans) = qwen4_prompt(&messages, None, Some(&[2]), None).unwrap();
        assert_eq!(
            prompt,
            concat!(
                "<|im_start|>user\ncafé <|image_pad|>",
                "<|vision_start|><|image_pad|><|image_pad|><|vision_end|>",
                "Describe the image.<|im_end|>\n<|im_start|>assistant\n<think></think>"
            )
        );
        let mut frame = Vec::new();
        send_text_prompt(&mut frame, "PROMPT", &prompt, &spans).unwrap();
        let frame = String::from_utf8(frame).unwrap();
        let (header, body) = frame.split_once('\n').unwrap();
        assert_eq!(body, prompt);
        let a = &spans[0];
        let b = &spans[1];
        assert_eq!(&body[a.clone()], "café <|image_pad|>");
        assert_eq!(&body[b.clone()], "Describe the image.");
        assert_eq!(
            header,
            format!(
                "PROMPT {} plain={}:{},{}:{}",
                body.len(),
                a.start,
                a.end,
                b.start,
                b.end
            )
        );
    }

    #[test]
    fn qwen4_prompt_declares_tools_and_replays_calls_and_results() {
        let tools = vec![
            json!({"type":"function","function":{"name":"add","description":"Add",
            "parameters":{"type":"object","properties":{"a":{"type":"integer"},"note":{"type":"string"}}}}}),
        ];
        let messages: Vec<crate::types::ChatMessage> = serde_json::from_value(json!([
            {"role":"system","content":"Be brief."},
            {"role":"user","content":"1+2?"},
            {"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function",
                "function":{"name":"add","arguments":"{\"a\":1,\"note\":\"x\"}"}}]},
            {"role":"tool","tool_call_id":"c1","content":"3"}
        ]))
        .unwrap();
        let (prompt, spans) = qwen4_prompt(&messages, Some(&tools), None, None).unwrap();
        assert!(prompt.starts_with(
            "<|im_start|>system
Be brief.

# Tools

"
        ));
        assert!(prompt.contains(
            "</tools>

If you choose to call a function"
        ));
        assert!(prompt.contains(concat!(
            "<|im_start|>assistant
<think></think><tool_call>
",
            "<function=add>
<parameter=a>
1
</parameter>
",
            "<parameter=note>
x
</parameter>
</function>
</tool_call><|im_end|>
",
            "<|im_start|>tool
3
<|im_end|>
"
        )));
        assert!(
            spans
                .iter()
                .any(|span| prompt[span.clone()].starts_with("<function=add>"))
        );
        let (without_system, _) = qwen4_prompt(&messages[1..2], Some(&tools), None, None).unwrap();
        assert!(without_system.starts_with(
            "<|im_start|>system
# Tools"
        ));
        assert!(without_system.contains(
            "<|im_end|>
<|im_start|>user
1+2?"
        ));
    }

    #[test]
    fn qwen4_reply_parses_calls_with_schema_typed_arguments() {
        let tools = vec![json!({"type":"function","function":{"name":"add",
            "parameters":{"type":"object","properties":{"a":{"type":"integer"},"note":{"type":"string"}}}}})];
        let raw = "Sure.<tool_call>
<function=add>
<parameter=a>
12
</parameter>
<parameter=note>
7
</parameter>
</function>
</tool_call>";
        let InferenceTaskResponse::ToolCall {
            content,
            tool_calls,
        } = collect_qwen4_reply(raw, &tools).unwrap()
        else {
            panic!("expected a tool call");
        };
        assert_eq!(content.as_deref(), Some("Sure."));
        let arguments: Value =
            serde_json::from_str(tool_calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(arguments, json!({"a":12,"note":"7"}));
        assert!(
            collect_qwen4_reply(
                "<tool_call>
<function=nope>
</function>
</tool_call>",
                &tools
            )
            .is_err()
        );
        assert!(matches!(
            collect_qwen4_reply("plain", &tools).unwrap(),
            InferenceTaskResponse::Text(text) if text == "plain"
        ));
    }

    #[test]
    fn qwen4_prompt_gives_each_image_its_own_rows() {
        let messages = serde_json::from_value::<Vec<crate::types::ChatMessage>>(json!([
            {"role":"user","content":[
                {"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}},
                {"type":"text","text":"versus"},
                {"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}
            ]}
        ]))
        .unwrap();
        let (prompt, _) = qwen4_prompt(&messages, None, Some(&[1, 3]), None).unwrap();
        assert!(prompt.contains(concat!(
            "<|vision_start|><|image_pad|><|vision_end|>versus",
            "<|vision_start|><|image_pad|><|image_pad|><|image_pad|><|vision_end|>"
        )));
        assert!(qwen4_prompt(&messages, None, Some(&[1]), None).is_err());
    }

    #[test]
    fn a_context_overflow_leaves_the_room_for_a_shorter_reply() {
        let error = "context_overflow prompt=106611 max_new=24576 context=131072: prompt (106611 tokens) + max_new (24576) exceeds the context (131072)";
        assert_eq!(room_after_overflow(error), Some(131072 - 106611 - 8));
        assert_eq!(
            room_after_overflow("context_overflow prompt=131070 max_new=10 context=131072"),
            None
        );
        assert_eq!(room_after_overflow("something else"), None);
    }

    #[test]
    fn basalt_decodes_bytes_split_across_tokens() {
        let mut bytes = Vec::new();
        append_token_bytes("ĠcafÃ", &mut bytes);
        assert!(
            std::str::from_utf8(&bytes)
                .unwrap_err()
                .error_len()
                .is_none()
        );
        append_token_bytes("©", &mut bytes);
        assert_eq!(String::from_utf8(bytes).unwrap(), " café");
    }
}
