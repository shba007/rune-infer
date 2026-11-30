use axum::Json;
use axum::http::StatusCode;

use crate::types::{ApiError, ErrorResponse, FunctionCall, ToolCall};

pub fn validate_tools(
    body_val: &serde_json::Value,
) -> Result<(), (StatusCode, Json<ErrorResponse>)> {
    if let Some(serde_json::Value::Array(tools)) = body_val.get("tools") {
        for (idx, tool) in tools.iter().enumerate() {
            if tool.get("type").and_then(|t| t.as_str()) == Some("function") {
                let name = tool
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|n| n.as_str());
                if name.is_none() || name.unwrap().trim().is_empty() {
                    return Err((
                        StatusCode::BAD_REQUEST,
                        Json(ErrorResponse {
                            error: ApiError::new(format!(
                                "'tools[{}].function.name' is a required string property.",
                                idx
                            ))
                            .with_type("invalid_request_error")
                            .with_param(format!("tools[{}].function.name", idx))
                            .with_code("missing_required_field"),
                        }),
                    ));
                }
            }
        }
    }
    Ok(())
}

pub fn build_system_prompt(
    is_structured_mode: bool,
    structured_schema: &serde_json::Value,
    has_tools: bool,
    tools_value: &serde_json::Value,
    has_video: bool,
    tool_choice: Option<&serde_json::Value>,
) -> String {
    if is_structured_mode {
        format!(
            "You are a helpful assistant.\nYou must respond ONLY with a valid JSON object matching this schema:\n{}",
            serde_json::to_string_pretty(structured_schema).unwrap_or_default()
        )
    } else if has_tools {
        let tools_json = serde_json::to_string_pretty(tools_value).unwrap_or_default();
        let requirement = match tool_choice {
            Some(serde_json::Value::String(s)) if s == "required" => {
                "\nCRITICAL INSTRUCTION: You MUST call one or more tools from Available Tools. Do NOT respond with plain text without calling a tool.\n"
            }
            Some(serde_json::Value::Object(o)) => {
                if let Some(func_name) = o
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|n| n.as_str())
                {
                    Box::leak(
                        format!(
                            "\nCRITICAL INSTRUCTION: You MUST call the tool '{}'. Do NOT respond with plain text without calling this tool.\n",
                            func_name
                        )
                        .into_boxed_str(),
                    )
                } else {
                    "\nCRITICAL INSTRUCTION: You MUST call a tool.\n"
                }
            }
            _ => "",
        };
        format!(
            "You are a helpful assistant with access to tools.\n\
            When calling a tool, reply ONLY with a <tool_call> block containing a JSON array:\n\
            <tool_call>\n\
            [{{\"name\": \"tool_name\", \"arguments\": {{...}}}}]\n\
            </tool_call>\n\
            {}\n\
            Available Tools:\n\
            {}",
            requirement, tools_json
        )
    } else if has_video {
        "You are a helpful assistant with native video understanding capabilities. Analyze the video sequence directly, observing temporal motion, continuity, actions, and timestamps.".to_string()
    } else {
        "You are a helpful assistant.".to_string()
    }
}

pub fn parse_single_tool_call(val: &serde_json::Value, fallback_id: String) -> Option<ToolCall> {
    let function = val.get("function").unwrap_or(val);
    let name = function.get("name")?.as_str()?.to_string();
    let arguments = match function.get("arguments")? {
        serde_json::Value::String(args) => args.clone(),
        args @ serde_json::Value::Object(_) => args.to_string(),
        _ => return None,
    };
    let id = val["id"]
        .as_str()
        .filter(|id| !id.trim().is_empty())
        .map_or(fallback_id, str::to_owned);
    let r#type = val["type"].as_str().unwrap_or("function").to_owned();
    let call = ToolCall {
        id,
        r#type,
        function: FunctionCall { name, arguments },
    };
    valid_tool_call(&call).then_some(call)
}

fn valid_tool_call(call: &ToolCall) -> bool {
    call.r#type == "function"
        && !call.function.name.trim().is_empty()
        && serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(
            &call.function.arguments,
        )
        .is_ok()
}

pub(super) fn validate_tool_history(
    messages: &[crate::types::ChatMessage],
) -> Result<(), (StatusCode, Json<ErrorResponse>)> {
    for (message_index, message) in messages.iter().enumerate() {
        for (call_index, call) in message.tool_calls.iter().flatten().enumerate() {
            if message.role != "assistant" || call.id.trim().is_empty() || !valid_tool_call(call) {
                return Err((
                    StatusCode::BAD_REQUEST,
                    Json(ErrorResponse {
                        error: ApiError::new("Assistant tool calls must have an ID, a function name, and a complete JSON object for arguments.")
                            .with_type("invalid_request_error")
                            .with_param(format!("messages[{message_index}].tool_calls[{call_index}]"))
                            .with_code("invalid_tool_call"),
                    }),
                ));
            }
        }
    }
    Ok(())
}

pub fn convert_to_tool_calls(value: &serde_json::Value, created: u64) -> Option<Vec<ToolCall>> {
    match value {
        serde_json::Value::String(s) => {
            if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(s) {
                convert_to_tool_calls(&parsed, created)
            } else {
                None
            }
        }
        serde_json::Value::Array(arr) if !arr.is_empty() => arr
            .iter()
            .enumerate()
            .map(|(idx, item)| parse_single_tool_call(item, format!("call_{created}_{idx}")))
            .collect(),
        serde_json::Value::Object(_) => {
            parse_single_tool_call(value, format!("call_{}_0", created)).map(|c| vec![c])
        }
        _ => None,
    }
}
