use super::{InferenceTaskResponse, append_plain, append_token_bytes};
use crate::types::ChatMessage;
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::sync::atomic::{AtomicU64, Ordering};

const OPEN: &str = "<atem:function_calls>\n<atem:invoke name=\"";
const CLOSE: &str = "</atem:invoke>\n</atem:function_calls>";
const PARAM: &str = "<atem:parameter name=\"";

fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_-".contains(&b))
}

pub(super) fn prompt(
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    schema: Option<&Value>,
    image_rows: &[usize],
    level: Option<&str>,
) -> Result<(String, Vec<std::ops::Range<usize>>)> {
    let strength = match level {
        Some("low") => 8,
        Some("medium") => 32,
        Some("high") => 256,
        Some("xhigh") => 512,
        _ => bail!("Unsupported Muse reasoning effort"),
    };
    let mut prompt = format!(
        "<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nReasoning strength: {strength}."
    );
    let mut plain = Vec::new();
    if let Some(schema) = schema {
        append_plain(
            &mut prompt,
            &mut plain,
            &format!("\n\nReturn only JSON matching this schema: {schema}"),
        );
    }
    if let Some(tools) = tools {
        prompt.push_str("\n\n// Function schemas\n");
        for tool in tools {
            append_plain(&mut prompt, &mut plain, &tool["function"].to_string());
            prompt.push('\n');
        }
        prompt.push_str("Send each function call as a separate message to the function name. For parallel calls send consecutive messages. Example:\nto=example\n\n<atem:function_calls>\n<atem:invoke name=\"example\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>");
    }
    prompt.push_str("<|eot|>");
    let mut rows = image_rows.iter();
    let mut ids = std::collections::HashMap::new();
    for message in messages {
        let content = message.text_content();
        if message.role == "tool" {
            let name = message
                .tool_call_id
                .as_ref()
                .and_then(|id| ids.remove(id))
                .or(message.name.as_deref())
                .context("Missing Muse tool call ID")?;
            ensure!(valid_name(name), "Invalid Muse tool name");
            prompt.push_str(&format!(
                "<|start|>tool {name}<|message|><tool_output name=\"{name}\">\n"
            ));
            append_plain(&mut prompt, &mut plain, &content);
            prompt.push_str("\n</tool_output><|eot|>");
            continue;
        }
        if let Some(calls) = message.tool_calls.as_ref().filter(|c| !c.is_empty()) {
            ensure!(
                message.role == "assistant",
                "Expected an assistant tool call"
            );
            if !content.is_empty() {
                prompt.push_str("<|start|>assistant to=commentary<|message|>");
                append_plain(&mut prompt, &mut plain, &content);
                prompt.push_str("<|eom|>");
            }
            for (i, call) in calls.iter().enumerate() {
                let name = call.function.name.as_str();
                ensure!(valid_name(name), "Invalid Muse tool name");
                ids.insert(&call.id, name);
                let args: serde_json::Map<String, Value> =
                    serde_json::from_str(&call.function.arguments)?;
                prompt.push_str(&format!(
                    "<|start|>assistant to={name}<|message|>{OPEN}{name}\">\n"
                ));
                for (key, value) in args {
                    let text = value
                        .as_str()
                        .map(str::to_owned)
                        .unwrap_or_else(|| value.to_string());
                    append_plain(
                        &mut prompt,
                        &mut plain,
                        &format!(
                            "{PARAM}{}\">{text}</atem:parameter>\n",
                            key.replace('"', "&quot;")
                        ),
                    );
                }
                prompt.push_str(CLOSE);
                prompt.push_str(if i + 1 == calls.len() {
                    "<|eot|>"
                } else {
                    "<|eom|>"
                });
            }
            continue;
        }
        prompt.push_str(match message.role.as_str() {
            "user" => "<|start|>user<|message|>",
            "assistant" => "<|start|>assistant to=user<|message|>",
            "system" | "developer" => "<|start|>system<|message|>",
            _ => bail!("Unsupported Muse chat role"),
        });
        if let Some(crate::types::MessageContent::Parts(parts)) = &message.content {
            for part in parts {
                if let Some(text) = &part.text {
                    append_plain(&mut prompt, &mut plain, text);
                }
                if part.image_url.is_some() {
                    let count = rows.next().context("Missing Muse image embeddings")?;
                    for _ in 0..*count {
                        prompt.push_str("<|patch|>");
                    }
                }
            }
        } else {
            append_plain(&mut prompt, &mut plain, &content);
        }
        prompt.push_str("<|eot|>");
    }
    ensure!(rows.next().is_none(), "Unmatched Muse image embeddings");
    prompt.push_str("<|start|>assistant");
    // The JSON grammar applies from the first sampled token. Supply the recipient in the prompt.
    if schema.is_some() {
        prompt.push_str(" to=user<|message|>");
    }
    Ok((prompt, plain))
}

pub(super) struct Reply {
    header: Option<Vec<u8>>,
    visible: bool,
    calling: bool,
    calls: Vec<(String, Vec<u8>)>,
}
impl Reply {
    pub(super) fn new(structured: bool) -> Self {
        Self {
            header: (!structured).then(Vec::new),
            visible: structured,
            calling: false,
            calls: Vec::new(),
        }
    }
    // Route by recipient before decoding any body. User text is never parsed as a call.
    pub(super) fn visible_token(&mut self, token: &str, tools: Option<&[Value]>) -> bool {
        match token {
            "<|start|>" | "<|eom|>" | "<|eot|>" => {
                self.header = Some(Vec::new());
                self.visible = false;
                self.calling = false;
            }
            "<|message|>" => {
                let bytes = self.header.take().unwrap_or_default();
                let header = String::from_utf8_lossy(&bytes);
                let recipient = header
                    .trim()
                    .strip_prefix("assistant ")
                    .unwrap_or(header.trim())
                    .strip_prefix("to=")
                    .unwrap_or("");
                self.visible =
                    recipient == "user" || (recipient == "commentary" && tools.is_some());
                self.calling = !self.visible
                    && recipient != "self"
                    && tools
                        .is_some_and(|ts| ts.iter().any(|t| t["function"]["name"] == recipient));
                if self.calling {
                    self.calls.push((recipient.into(), Vec::new()));
                }
            }
            _ => {
                if let Some(header) = &mut self.header {
                    append_token_bytes(token, header);
                } else if self.calling {
                    if let Some((_, body)) = self.calls.last_mut() {
                        append_token_bytes(token, body);
                    }
                } else {
                    return self.visible;
                }
            }
        }
        false
    }

    pub(super) fn finish(self, text: String, tools: &[Value]) -> Result<InferenceTaskResponse> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        if self.calls.is_empty() {
            return Ok(InferenceTaskResponse::Text(text));
        }
        let mut calls = Vec::new();
        for (name, bytes) in self.calls {
            let tool = tools
                .iter()
                .find(|t| t["function"]["name"] == name)
                .context("Unoffered Muse tool")?;
            let body = std::str::from_utf8(&bytes)?.trim();
            let mut rest = body
                .strip_prefix(OPEN)
                .and_then(|s| s.strip_prefix(&name))
                .and_then(|s| s.strip_prefix("\">"))
                .and_then(|s| s.strip_suffix(CLOSE))
                .context("Malformed Muse tool call")?
                .trim();
            let mut args = serde_json::Map::new();
            while !rest.is_empty() {
                let (key, tail) = rest
                    .strip_prefix(PARAM)
                    .and_then(|s| s.split_once("\">"))
                    .context("Invalid Muse argument")?;
                let (value, tail) = tail
                    .split_once("</atem:parameter>")
                    .context("Incomplete Muse argument")?;
                let key = key.replace("&quot;", "\"");
                let prop = &tool["function"]["parameters"]["properties"][&key];
                let val = if prop["type"] == "string" {
                    json!(value)
                } else {
                    serde_json::from_str(value).unwrap_or_else(|_| json!(value))
                };
                ensure!(args.insert(key, val).is_none(), "Duplicate Muse argument");
                rest = tail.trim();
            }
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            calls.push(json!({"id":format!("call_muse_{}_{id}",std::process::id()),"type":"function","function":{"name":name,"arguments":Value::Object(args).to_string()}}));
        }
        Ok(InferenceTaskResponse::ToolCall {
            content: (!text.is_empty()).then_some(text),
            tool_calls: Value::Array(calls),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn offered() -> Vec<Value> {
        vec![
            json!({"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"zip":{"type":"string"},"count":{"type":"integer"}}}}}),
        ]
    }

    #[test]
    fn image_rows_follow_interleaved_user_parts() {
        let messages: Vec<ChatMessage> = serde_json::from_value(json!([{"role":"user","content":[
            {"image_url":{"url":"first"}},{"text":" versus "},{"image_url":{"url":"second"}}
        ]}]))
        .unwrap();
        let (body, spans) = prompt(&messages, None, None, &[2, 1], Some("low")).unwrap();
        assert!(body.contains("<|patch|><|patch|> versus <|patch|>"));
        assert_eq!(&body[spans[0].clone()], " versus ");
        for invalid in [&[1][..], &[1, 2, 3][..]] {
            assert!(prompt(&messages, None, None, invalid, Some("low")).is_err());
        }
    }

    #[test]
    fn structured_prompt_starts_inside_the_answer() {
        let schema = json!({"type":"object"});
        let (body, _) = prompt(&[], None, Some(&schema), &[], Some("low")).unwrap();
        assert!(body.ends_with("<|start|>assistant to=user<|message|>"));
        assert!(Reply::new(true).visible_token("{", None));
        assert!(!Reply::new(false).visible_token("{", None));
    }

    #[test]
    fn private_and_visible_messages_cannot_invoke_tools() {
        let tools = offered();
        let mut reply = Reply::new(false);
        for token in [
            "to=self",
            "<|message|>",
            "private",
            "<|eom|>",
            "<|start|>",
            "assistant",
            "Ġto=user",
            "<|message|>",
        ] {
            assert!(!reply.visible_token(token, Some(&tools)));
        }
        assert!(reply.visible_token("<atem:function_calls>", Some(&tools)));
        assert!(
            matches!(reply.finish("example".into(),&tools).unwrap(),InferenceTaskResponse::Text(t) if t=="example")
        );
    }

    #[test]
    fn parallel_calls_preserve_types_and_replay_by_id() {
        let tools = offered();
        let mut reply = Reply::new(false);
        for zip in ["001", "002"] {
            reply.visible_token("to=lookup", Some(&tools));
            reply.visible_token("<|message|>", Some(&tools));
            reply.calls.last_mut().unwrap().1=format!("{OPEN}lookup\">\n{PARAM}zip\">{zip}</atem:parameter>\n{PARAM}count\">3</atem:parameter>\n{CLOSE}").into_bytes();
            reply.visible_token("<|eom|>", Some(&tools));
        }
        let InferenceTaskResponse::ToolCall { tool_calls, .. } =
            reply.finish(String::new(), &tools).unwrap()
        else {
            panic!()
        };
        assert_ne!(tool_calls[0]["id"], tool_calls[1]["id"]);
        let args: Value =
            serde_json::from_str(tool_calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args, json!({"zip":"001","count":3}));
        let turns: Vec<ChatMessage> = serde_json::from_value(json!([
            {"role":"assistant","tool_calls":tool_calls},
            {"role":"tool","tool_call_id":tool_calls[1]["id"],"content":"found"}
        ]))
        .unwrap();
        let (body, _) = prompt(&turns, Some(&tools), None, &[], Some("low")).unwrap();
        assert!(body.contains("<|start|>tool lookup<|message|>"));
        assert!(body.contains("001</atem:parameter>"));
    }
}
