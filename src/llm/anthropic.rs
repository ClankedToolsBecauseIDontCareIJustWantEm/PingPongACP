use std::collections::BTreeMap;

use async_trait::async_trait;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use super::{
    LlmClient, LlmError, LlmMessage, LlmRequest, LlmResponse, LlmStopReason, LlmStreamEvent,
    SseLineBuffer, ToolCallRequest, ToolChoice,
};

/// Direct Anthropic Messages API streaming client.
#[derive(Debug, Clone)]
pub struct AnthropicClient {
    http: reqwest::Client,
    model: String,
    api_key: String,
    base_url: String,
}

#[derive(Default)]
struct PartialAnthropicTool {
    id: String,
    name: String,
    input_json: String,
}

impl AnthropicClient {
    pub fn new(
        http: reqwest::Client,
        model: String,
        api_key: String,
        base_url: String,
    ) -> Self {
        Self {
            http,
            model,
            api_key,
            base_url,
        }
    }

    fn endpoint_url(&self) -> String {
        let base = self.base_url.trim_end_matches('/');
        if base.ends_with("/v1/messages") {
            base.to_string()
        } else {
            format!("{base}/v1/messages")
        }
    }

    fn build_payload(&self, request: &LlmRequest) -> Value {
        let mut messages: Vec<Value> = Vec::new();
        let mut pending_tool_results: Vec<Value> = Vec::new();

        let flush_tool_results = |messages: &mut Vec<Value>, pending: &mut Vec<Value>| {
            if !pending.is_empty() {
                messages.push(json!({
                    "role": "user",
                    "content": std::mem::take(pending),
                }));
            }
        };

        for msg in &request.messages {
            match msg {
                LlmMessage::User { text } => {
                    flush_tool_results(&mut messages, &mut pending_tool_results);
                    messages.push(json!({
                        "role": "user",
                        "content": [{ "type": "text", "text": text }],
                    }));
                }
                LlmMessage::Assistant {
                    text, tool_calls, ..
                } => {
                    flush_tool_results(&mut messages, &mut pending_tool_results);
                    let mut blocks = Vec::new();
                    if !text.is_empty() {
                        blocks.push(json!({ "type": "text", "text": text }));
                    }
                    for call in tool_calls {
                        blocks.push(json!({
                            "type": "tool_use",
                            "id": call.id,
                            "name": call.name,
                            "input": call.arguments,
                        }));
                    }
                    if blocks.is_empty() {
                        blocks.push(json!({ "type": "text", "text": "" }));
                    }
                    messages.push(json!({
                        "role": "assistant",
                        "content": blocks,
                    }));
                }
                LlmMessage::ToolResult {
                    tool_call_id,
                    content,
                    is_error,
                    ..
                } => {
                    pending_tool_results.push(json!({
                        "type": "tool_result",
                        "tool_use_id": tool_call_id,
                        "content": content,
                        "is_error": is_error,
                    }));
                }
            }
        }
        flush_tool_results(&mut messages, &mut pending_tool_results);

        let mut payload = json!({
            "model": self.model,
            "max_tokens": request.max_tokens.unwrap_or(8192),
            "messages": messages,
            "stream": true,
        });

        if !request.system_prompt.trim().is_empty() {
            payload["system"] = json!(request.system_prompt);
        }
        if let Some(temp) = request.temperature {
            payload["temperature"] = json!(temp);
        }

        if !request.tools.is_empty() {
            let tools: Vec<Value> = request
                .tools
                .iter()
                .map(|t| {
                    json!({
                        "name": t.name,
                        "description": t.description,
                        "input_schema": t.parameters,
                    })
                })
                .collect();
            payload["tools"] = Value::Array(tools);

            payload["tool_choice"] = match &request.tool_choice {
                ToolChoice::Auto => json!({ "type": "auto" }),
                ToolChoice::None => json!({ "type": "none" }),
                ToolChoice::Required => json!({ "type": "any" }),
                ToolChoice::Specific(name) => json!({ "type": "tool", "name": name }),
            };
        }

        payload
    }
}

#[async_trait]
impl LlmClient for AnthropicClient {
    async fn complete(
        &self,
        request: LlmRequest,
        cancel: &CancellationToken,
        stream_tx: Option<mpsc::UnboundedSender<LlmStreamEvent>>,
    ) -> Result<LlmResponse, LlmError> {
        if cancel.is_cancelled() {
            return Err(LlmError::Cancelled);
        }

        let url = self.endpoint_url();
        let payload = self.build_payload(&request);

        let send_fut = self
            .http
            .post(&url)
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", "2023-06-01")
            .header("content-type", "application/json")
            .json(&payload)
            .send();

        let mut response = tokio::select! {
            _ = cancel.cancelled() => return Err(LlmError::Cancelled),
            res = send_fut => res.map_err(|e| LlmError::Http(e.to_string()))?,
        };

        let status = response.status();
        if !status.is_success() {
            let body = tokio::select! {
                _ = cancel.cancelled() => return Err(LlmError::Cancelled),
                text = response.text() => text.unwrap_or_default(),
            };
            return Err(LlmError::Api {
                status: status.as_u16(),
                body,
            });
        }

        let mut text = String::new();
        let mut thought = String::new();
        let mut partial_tools: BTreeMap<usize, PartialAnthropicTool> = BTreeMap::new();
        let mut stop_reason_raw: Option<String> = None;

        let mut line_buf = SseLineBuffer::default();
        loop {
            let next_chunk = tokio::select! {
                _ = cancel.cancelled() => return Err(LlmError::Cancelled),
                chunk = response.chunk() => chunk.map_err(|e| LlmError::Http(e.to_string()))?,
            };
            let Some(bytes) = next_chunk else {
                break;
            };
            for line in line_buf.push_and_drain_lines(&bytes) {
                process_anthropic_sse_line(
                    &line,
                    &mut text,
                    &mut thought,
                    &mut partial_tools,
                    &mut stop_reason_raw,
                    &stream_tx,
                )?;
            }
        }

        if let Some(line) = line_buf.flush_remaining() {
            process_anthropic_sse_line(
                &line,
                &mut text,
                &mut thought,
                &mut partial_tools,
                &mut stop_reason_raw,
                &stream_tx,
            )?;
        }

        let mut tool_calls = Vec::with_capacity(partial_tools.len());
        for (_, partial) in partial_tools {
            if partial.name.is_empty() {
                continue;
            }
            let id = if partial.id.is_empty() {
                format!("anthropic-call-{}", Uuid::new_v4())
            } else {
                partial.id
            };
            let arguments = if partial.input_json.trim().is_empty() {
                json!({})
            } else {
                serde_json::from_str(&partial.input_json).map_err(|e| {
                    LlmError::Parse(format!(
                        "invalid Anthropic tool input JSON for {}: {e}",
                        partial.name
                    ))
                })?
            };
            tool_calls.push(ToolCallRequest {
                id,
                name: partial.name,
                arguments,
                thought_signature: None,
            });
        }

        let stop_reason = if !tool_calls.is_empty() {
            LlmStopReason::ToolUse
        } else {
            match stop_reason_raw.as_deref() {
                Some("max_tokens") => LlmStopReason::MaxTokens,
                Some("refusal") => LlmStopReason::Refusal,
                _ => LlmStopReason::EndTurn,
            }
        };

        Ok(LlmResponse {
            text,
            thought: if thought.is_empty() {
                None
            } else {
                Some(thought)
            },
            tool_calls,
            stop_reason,
        })
    }
}

fn process_anthropic_sse_line(
    line: &str,
    text: &mut String,
    thought: &mut String,
    partial_tools: &mut BTreeMap<usize, PartialAnthropicTool>,
    stop_reason_raw: &mut Option<String>,
    stream_tx: &Option<mpsc::UnboundedSender<LlmStreamEvent>>,
) -> Result<(), LlmError> {
    let trimmed = line.trim();
    let Some(data) = trimmed.strip_prefix("data:") else {
        return Ok(());
    };
    let data = data.trim();
    if data.is_empty() {
        return Ok(());
    }

    let event: Value = serde_json::from_str(data)
        .map_err(|e| LlmError::Parse(format!("Anthropic SSE JSON: {e}")))?;

    match event.get("type").and_then(Value::as_str) {
        Some("content_block_start") => {
            let idx = event.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
            if let Some(block) = event.get("content_block")
                && block.get("type").and_then(Value::as_str) == Some("tool_use")
            {
                let id = block
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                let name = block
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                partial_tools.insert(
                    idx,
                    PartialAnthropicTool {
                        id,
                        name,
                        input_json: String::new(),
                    },
                );
            }
        }
        Some("content_block_delta") => {
            let idx = event.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
            if let Some(delta) = event.get("delta") {
                match delta.get("type").and_then(Value::as_str) {
                    Some("text_delta") => {
                        if let Some(t) = delta.get("text").and_then(Value::as_str)
                            && !t.is_empty()
                        {
                            text.push_str(t);
                            if let Some(tx) = stream_tx {
                                let _ = tx.send(LlmStreamEvent::TextDelta(t.to_string()));
                            }
                        }
                    }
                    Some("thinking_delta") => {
                        if let Some(t) = delta.get("thinking").and_then(Value::as_str)
                            && !t.is_empty()
                        {
                            thought.push_str(t);
                            if let Some(tx) = stream_tx {
                                let _ = tx.send(LlmStreamEvent::ThoughtDelta(t.to_string()));
                            }
                        }
                    }
                    Some("input_json_delta") => {
                        if let Some(partial_json) =
                            delta.get("partial_json").and_then(Value::as_str)
                        {
                            partial_tools
                                .entry(idx)
                                .or_default()
                                .input_json
                                .push_str(partial_json);
                        }
                    }
                    _ => {}
                }
            }
        }
        Some("message_delta") => {
            if let Some(reason) = event
                .get("delta")
                .and_then(|d| d.get("stop_reason"))
                .and_then(Value::as_str)
            {
                *stop_reason_raw = Some(reason.to_string());
            }
        }
        Some("error") => {
            let body = event.to_string();
            return Err(LlmError::Api { status: 500, body });
        }
        _ => {}
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_anthropic_thinking_text_and_tool_use_deltas() {
        let mut text = String::new();
        let mut thought = String::new();
        let mut tools = BTreeMap::new();
        let mut stop = None;

        for line in [
            r#"data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"step 1"}}"#,
            r#"data: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"hi"}}"#,
            r#"data: {"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"tu_1","name":"read_file"}}"#,
            r#"data: {"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\"path\":\"x.rs\"}"}}"#,
            r#"data: {"type":"message_delta","delta":{"stop_reason":"tool_use"}}"#,
        ] {
            process_anthropic_sse_line(line, &mut text, &mut thought, &mut tools, &mut stop, &None)
                .unwrap();
        }

        assert_eq!(thought, "step 1");
        assert_eq!(text, "hi");
        assert_eq!(stop.as_deref(), Some("tool_use"));
        assert_eq!(tools[&2].id, "tu_1");
        assert_eq!(tools[&2].name, "read_file");
        assert_eq!(tools[&2].input_json, r#"{"path":"x.rs"}"#);
    }
}
