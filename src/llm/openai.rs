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

/// Direct OpenAI and OpenAI-compatible Chat Completions streaming client.
#[derive(Debug, Clone)]
pub struct OpenAiClient {
    http: reqwest::Client,
    model: String,
    api_key: String,
    base_url: String,
}

#[derive(Default)]
struct PartialToolCall {
    id: String,
    name: String,
    arguments: String,
}

impl OpenAiClient {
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
        if base.ends_with("/chat/completions") {
            base.to_string()
        } else {
            format!("{base}/chat/completions")
        }
    }

    fn build_payload(&self, request: &LlmRequest) -> Value {
        let mut messages: Vec<Value> = Vec::new();

        if !request.system_prompt.trim().is_empty() {
            messages.push(json!({
                "role": "system",
                "content": request.system_prompt,
            }));
        }

        for msg in &request.messages {
            match msg {
                LlmMessage::User { text } => {
                    messages.push(json!({
                        "role": "user",
                        "content": text,
                    }));
                }
                LlmMessage::Assistant {
                    text, tool_calls, ..
                } => {
                    let mut obj = serde_json::Map::new();
                    obj.insert("role".to_string(), json!("assistant"));
                    if text.is_empty() && !tool_calls.is_empty() {
                        obj.insert("content".to_string(), Value::Null);
                    } else {
                        obj.insert("content".to_string(), json!(text));
                    }
                    if !tool_calls.is_empty() {
                        let calls: Vec<Value> = tool_calls
                            .iter()
                            .map(|c| {
                                json!({
                                    "id": c.id,
                                    "type": "function",
                                    "function": {
                                        "name": c.name,
                                        "arguments": c.arguments.to_string(),
                                    }
                                })
                            })
                            .collect();
                        obj.insert("tool_calls".to_string(), Value::Array(calls));
                    }
                    messages.push(Value::Object(obj));
                }
                LlmMessage::ToolResult {
                    tool_call_id,
                    content,
                    ..
                } => {
                    messages.push(json!({
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "content": content,
                    }));
                }
            }
        }

        let mut payload = json!({
            "model": self.model,
            "messages": messages,
            "stream": true,
        });

        if let Some(max_tokens) = request.max_tokens {
            payload["max_completion_tokens"] = json!(max_tokens);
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
                        "type": "function",
                        "function": {
                            "name": t.name,
                            "description": t.description,
                            "parameters": t.parameters,
                        }
                    })
                })
                .collect();
            payload["tools"] = Value::Array(tools);

            payload["tool_choice"] = match &request.tool_choice {
                ToolChoice::Auto => json!("auto"),
                ToolChoice::None => json!("none"),
                ToolChoice::Required => json!("required"),
                ToolChoice::Specific(name) => json!({
                    "type": "function",
                    "function": { "name": name }
                }),
            };
        }

        payload
    }
}

#[async_trait]
impl LlmClient for OpenAiClient {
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
            .bearer_auth(&self.api_key)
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
        let mut partial_tools: BTreeMap<usize, PartialToolCall> = BTreeMap::new();
        let mut finish_reason: Option<String> = None;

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
                process_openai_sse_line(
                    &line,
                    &mut text,
                    &mut thought,
                    &mut partial_tools,
                    &mut finish_reason,
                    &stream_tx,
                )?;
            }
        }

        if let Some(line) = line_buf.flush_remaining() {
            process_openai_sse_line(
                &line,
                &mut text,
                &mut thought,
                &mut partial_tools,
                &mut finish_reason,
                &stream_tx,
            )?;
        }

        let mut tool_calls = Vec::with_capacity(partial_tools.len());
        for (_, partial) in partial_tools {
            if partial.name.is_empty() {
                continue;
            }
            let id = if partial.id.is_empty() {
                format!("openai-call-{}", Uuid::new_v4())
            } else {
                partial.id
            };
            let arguments = if partial.arguments.trim().is_empty() {
                json!({})
            } else {
                serde_json::from_str(&partial.arguments).map_err(|e| {
                    LlmError::Parse(format!(
                        "invalid tool arguments JSON for {}: {e} (raw: {})",
                        partial.name, partial.arguments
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
            match finish_reason.as_deref() {
                Some("length") => LlmStopReason::MaxTokens,
                Some("content_filter") => LlmStopReason::Refusal,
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

fn process_openai_sse_line(
    line: &str,
    text: &mut String,
    thought: &mut String,
    partial_tools: &mut BTreeMap<usize, PartialToolCall>,
    finish_reason: &mut Option<String>,
    stream_tx: &Option<mpsc::UnboundedSender<LlmStreamEvent>>,
) -> Result<(), LlmError> {
    let trimmed = line.trim();
    let Some(data) = trimmed.strip_prefix("data:") else {
        return Ok(());
    };
    let data = data.trim();
    if data.is_empty() || data == "[DONE]" {
        return Ok(());
    }

    let chunk: Value =
        serde_json::from_str(data).map_err(|e| LlmError::Parse(format!("OpenAI SSE JSON: {e}")))?;

    if let Some(choices) = chunk.get("choices").and_then(Value::as_array) {
        for choice in choices {
            if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
                *finish_reason = Some(reason.to_string());
            }
            if let Some(delta) = choice.get("delta") {
                if let Some(r) = delta
                    .get("reasoning_content")
                    .or_else(|| delta.get("reasoning"))
                    .and_then(Value::as_str)
                    && !r.is_empty()
                {
                    thought.push_str(r);
                    if let Some(tx) = stream_tx {
                        let _ = tx.send(LlmStreamEvent::ThoughtDelta(r.to_string()));
                    }
                }
                if let Some(c) = delta.get("content").and_then(Value::as_str)
                    && !c.is_empty()
                {
                    text.push_str(c);
                    if let Some(tx) = stream_tx {
                        let _ = tx.send(LlmStreamEvent::TextDelta(c.to_string()));
                    }
                }
                if let Some(calls) = delta.get("tool_calls").and_then(Value::as_array) {
                    for call in calls {
                        let idx = call.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                        let entry = partial_tools.entry(idx).or_default();
                        if let Some(id) = call.get("id").and_then(Value::as_str) {
                            entry.id.push_str(id);
                        }
                        if let Some(func) = call.get("function") {
                            if let Some(name) = func.get("name").and_then(Value::as_str) {
                                entry.name.push_str(name);
                            }
                            if let Some(args) = func.get("arguments").and_then(Value::as_str) {
                                entry.arguments.push_str(args);
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assembles_openai_streamed_reasoning_text_and_tool_calls() {
        let mut text = String::new();
        let mut thought = String::new();
        let mut tools = BTreeMap::new();
        let mut finish = None;

        for line in [
            r#"data: {"choices":[{"delta":{"reasoning_content":"analyzing..."}}]}"#,
            r#"data: {"choices":[{"delta":{"content":"Reviewing"}}]}"#,
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"submit_review","arguments":"{\"verdict\":"}}]}}]}"#,
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"APPROVED\"}"}}]},"finish_reason":"tool_calls"}]}"#,
        ] {
            process_openai_sse_line(line, &mut text, &mut thought, &mut tools, &mut finish, &None)
                .unwrap();
        }

        assert_eq!(thought, "analyzing...");
        assert_eq!(text, "Reviewing");
        assert_eq!(finish.as_deref(), Some("tool_calls"));
        assert_eq!(tools[&0].id, "call_1");
        assert_eq!(tools[&0].name, "submit_review");
        assert_eq!(tools[&0].arguments, r#"{"verdict":"APPROVED"}"#);
    }
}
