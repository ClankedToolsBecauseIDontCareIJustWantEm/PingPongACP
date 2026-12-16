use async_trait::async_trait;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use super::{
    LlmClient, LlmError, LlmMessage, LlmRequest, LlmResponse, LlmStopReason, LlmStreamEvent,
    SseLineBuffer, ToolCallRequest, ToolChoice,
};

#[derive(Debug, Clone)]
pub struct GoogleGeminiClient {
    http: reqwest::Client,
    model: String,
    api_key: String,
    base_url: String,
}

impl GoogleGeminiClient {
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
        let model = self.model.trim_start_matches("models/");
        format!(
            "{}/v1beta/models/{}:streamGenerateContent?alt=sse",
            self.base_url.trim_end_matches('/'),
            model
        )
    }

    fn build_payload(&self, request: &LlmRequest) -> Value {
        let mut contents: Vec<Value> = Vec::new();
        let mut pending_tool_parts: Vec<Value> = Vec::new();

        let flush_tool_parts = |contents: &mut Vec<Value>, pending: &mut Vec<Value>| {
            if !pending.is_empty() {
                contents.push(json!({
                    "role": "user",
                    "parts": std::mem::take(pending),
                }));
            }
        };

        for msg in &request.messages {
            match msg {
                LlmMessage::User { text } => {
                    flush_tool_parts(&mut contents, &mut pending_tool_parts);
                    contents.push(json!({
                        "role": "user",
                        "parts": [{ "text": text }],
                    }));
                }
                LlmMessage::Assistant {
                    text, tool_calls, ..
                } => {
                    flush_tool_parts(&mut contents, &mut pending_tool_parts);
                    let mut parts = Vec::new();
                    if !text.is_empty() {
                        parts.push(json!({ "text": text }));
                    }
                    for call in tool_calls {
                        let mut part = json!({
                            "functionCall": {
                                "name": call.name,
                                "args": call.arguments,
                            }
                        });
                        if let Some(sig) = &call.thought_signature {
                            part["thoughtSignature"] = Value::String(sig.clone());
                        }
                        parts.push(part);
                    }
                    if parts.is_empty() {
                        parts.push(json!({ "text": "" }));
                    }
                    contents.push(json!({
                        "role": "model",
                        "parts": parts,
                    }));
                }
                LlmMessage::ToolResult {
                    tool_name,
                    content,
                    is_error,
                    ..
                } => {
                    let response_obj = if *is_error {
                        json!({ "error": content })
                    } else {
                        json!({ "result": content })
                    };
                    pending_tool_parts.push(json!({
                        "functionResponse": {
                            "name": tool_name,
                            "response": response_obj,
                        }
                    }));
                }
            }
        }
        flush_tool_parts(&mut contents, &mut pending_tool_parts);

        let mut payload = json!({
            "contents": contents,
        });

        if !request.system_prompt.trim().is_empty() {
            payload["systemInstruction"] = json!({
                "parts": [{ "text": request.system_prompt }]
            });
        }

        let mut gen_config = serde_json::Map::new();
        if let Some(max_tokens) = request.max_tokens {
            gen_config.insert("maxOutputTokens".to_string(), json!(max_tokens));
        }
        if let Some(temp) = request.temperature {
            gen_config.insert("temperature".to_string(), json!(temp));
        }
        if !gen_config.is_empty() {
            payload["generationConfig"] = Value::Object(gen_config);
        }

        if !request.tools.is_empty() {
            let declarations: Vec<Value> = request
                .tools
                .iter()
                .map(|t| {
                    json!({
                        "name": t.name,
                        "description": t.description,
                        "parameters": strip_unsupported_schema_fields(&t.parameters),
                    })
                })
                .collect();
            payload["tools"] = json!([{ "functionDeclarations": declarations }]);

            let tool_config = match &request.tool_choice {
                ToolChoice::Auto => json!({
                    "functionCallingConfig": { "mode": "AUTO" }
                }),
                ToolChoice::None => json!({
                    "functionCallingConfig": { "mode": "NONE" }
                }),
                ToolChoice::Required => json!({
                    "functionCallingConfig": { "mode": "ANY" }
                }),
                ToolChoice::Specific(name) => json!({
                    "functionCallingConfig": {
                        "mode": "ANY",
                        "allowedFunctionNames": [name]
                    }
                }),
            };
            payload["toolConfig"] = tool_config;
        }

        payload
    }
}

fn strip_unsupported_schema_fields(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut out = serde_json::Map::new();
            for (k, v) in map {
                if k == "$schema" || k == "additionalProperties" {
                    continue;
                }
                out.insert(k.clone(), strip_unsupported_schema_fields(v));
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(strip_unsupported_schema_fields).collect()),
        other => other.clone(),
    }
}

#[async_trait]
impl LlmClient for GoogleGeminiClient {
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
            .header("x-goog-api-key", &self.api_key)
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
        let mut tool_calls: Vec<ToolCallRequest> = Vec::new();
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
                process_gemini_sse_line(
                    &line,
                    &mut text,
                    &mut thought,
                    &mut tool_calls,
                    &mut finish_reason,
                    &stream_tx,
                )?;
            }
        }

        if let Some(line) = line_buf.flush_remaining() {
            process_gemini_sse_line(
                &line,
                &mut text,
                &mut thought,
                &mut tool_calls,
                &mut finish_reason,
                &stream_tx,
            )?;
        }

        let stop_reason = if !tool_calls.is_empty() {
            LlmStopReason::ToolUse
        } else {
            match finish_reason.as_deref() {
                Some("MAX_TOKENS") => LlmStopReason::MaxTokens,
                Some("SAFETY") | Some("RECITATION") | Some("PROHIBITED_CONTENT") => {
                    LlmStopReason::Refusal
                }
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

fn process_gemini_sse_line(
    line: &str,
    text: &mut String,
    thought: &mut String,
    tool_calls: &mut Vec<ToolCallRequest>,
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
        serde_json::from_str(data).map_err(|e| LlmError::Parse(format!("Gemini SSE JSON: {e}")))?;

    if let Some(candidates) = chunk.get("candidates").and_then(Value::as_array) {
        for candidate in candidates {
            if let Some(reason) = candidate.get("finishReason").and_then(Value::as_str) {
                *finish_reason = Some(reason.to_string());
            }
            if let Some(parts) = candidate
                .get("content")
                .and_then(|c| c.get("parts"))
                .and_then(Value::as_array)
            {
                for part in parts {
                    let is_thought = part
                        .get("thought")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    if let Some(delta) = part.get("text").and_then(Value::as_str)
                        && !delta.is_empty()
                    {
                        if is_thought {
                            thought.push_str(delta);
                            if let Some(tx) = stream_tx {
                                let _ = tx.send(LlmStreamEvent::ThoughtDelta(delta.to_string()));
                            }
                        } else {
                            text.push_str(delta);
                            if let Some(tx) = stream_tx {
                                let _ = tx.send(LlmStreamEvent::TextDelta(delta.to_string()));
                            }
                        }
                    }

                    if let Some(fc) = part.get("functionCall")
                        && let Some(name) = fc.get("name").and_then(Value::as_str)
                    {
                        let args = fc.get("args").cloned().unwrap_or_else(|| json!({}));
                        let id = fc
                            .get("id")
                            .and_then(Value::as_str)
                            .map(ToString::to_string)
                            .unwrap_or_else(|| format!("gemini-call-{}", Uuid::new_v4()));
                        let thought_signature = part
                            .get("thoughtSignature")
                            .and_then(Value::as_str)
                            .map(ToString::to_string);
                        tool_calls.push(ToolCallRequest {
                            id,
                            name: name.to_string(),
                            arguments: args,
                            thought_signature,
                        });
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
    fn parses_gemini_thought_text_and_function_call_with_signature() {
        let mut text = String::new();
        let mut thought = String::new();
        let mut calls = Vec::new();
        let mut finish = None;

        process_gemini_sse_line(
            r#"data: {"candidates":[{"content":{"parts":[{"text":"checking diff","thought":true},{"text":"Done."},{"functionCall":{"name":"read_file","args":{"path":"a.rs"}},"thoughtSignature":"sig-123"}]},"finishReason":"STOP"}]}"#,
            &mut text,
            &mut thought,
            &mut calls,
            &mut finish,
            &None,
        )
        .unwrap();

        assert_eq!(thought, "checking diff");
        assert_eq!(text, "Done.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(calls[0].thought_signature.as_deref(), Some("sig-123"));
    }
}
