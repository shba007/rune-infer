use crate::types::{ChatCompletionResponse, Choice, ChoiceDelta, ResponseMessage, ToolCall, Usage};

pub fn make_chunk(
    id: &str,
    created: u64,
    model: &str,
    delta: ChoiceDelta,
    finish_reason: Option<String>,
    usage: Option<Usage>,
) -> ChatCompletionResponse {
    ChatCompletionResponse {
        id: id.to_string(),
        object: "chat.completion.chunk".to_string(),
        created,
        model: model.to_string(),
        system_fingerprint: Some("fp_rune_rust_v1".to_string()),
        choices: vec![Choice {
            index: 0,
            message: None,
            delta: Some(delta),
            logprobs: None,
            finish_reason,
        }],
        usage,
    }
}

pub fn chat_completion_response(
    model: &str,
    raw_content: Option<String>,
    tool_calls: Option<Vec<ToolCall>>,
    finish_reason: &str,
    created: u64,
    usage: Usage,
) -> ChatCompletionResponse {
    chat_completion_response_with_format(
        model,
        raw_content,
        tool_calls,
        finish_reason,
        created,
        usage,
        false,
    )
}

pub(super) fn chat_completion_response_with_format(
    model: &str,
    raw_content: Option<String>,
    tool_calls: Option<Vec<ToolCall>>,
    finish_reason: &str,
    created: u64,
    usage: Usage,
    structured: bool,
) -> ChatCompletionResponse {
    let (reasoning_content, content) = split_reasoning(raw_content, structured);

    ChatCompletionResponse {
        id: format!("chatcmpl-{created}"),
        object: "chat.completion".to_string(),
        created,
        model: model.to_string(),
        system_fingerprint: Some("fp_rune_rust_v1".to_string()),
        choices: vec![Choice {
            index: 0,
            message: Some(ResponseMessage {
                role: "assistant".to_string(),
                content,
                reasoning_content,
                tool_calls,
                refusal: None,
            }),
            delta: None,
            logprobs: None,
            finish_reason: Some(finish_reason.to_string()),
        }],
        usage: Some(usage),
    }
}

pub(super) fn split_reasoning(
    raw: Option<String>,
    structured: bool,
) -> (Option<String>, Option<String>) {
    let Some(raw) = raw else { return (None, None) };
    if structured || !raw.contains("<think>") {
        return (None, Some(raw));
    }
    let mut remaining = raw.as_str();
    let mut reasoning = String::new();
    let mut content = String::new();
    while let Some((answer, tagged)) = remaining.split_once("<think>") {
        content.push_str(answer);
        let (thought, tail) = tagged.split_once("</think>").unwrap_or((tagged, ""));
        reasoning.push_str(thought);
        remaining = tail;
    }
    content.push_str(remaining);
    let nonempty = |value: &str| (!value.trim().is_empty()).then(|| value.trim().to_owned());
    (nonempty(&reasoning), nonempty(&content))
}
