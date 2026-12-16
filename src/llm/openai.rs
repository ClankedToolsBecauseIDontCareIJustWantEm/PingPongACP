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

/// Wire API mode used by [`OpenAiClient`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpenAiApiMode {
    /// OpenAI Responses API (`/v1/responses`) — required for reasoning models with function tools
    /// (e.g. `gpt-6.3-astra`, `gpt-5`, `o3`).
    Responses,
    /// Legacy/OpenAI-compatible Chat Completions API (`/v1/chat/completions`).
    ChatCompletions,
}

impl OpenAiApiMode {
    pub fn resolve(default_mode: Self, base_url: &str) -> Self {
        if let Ok(raw) = std::env::var("OPENAI_API_MODE") {
            match raw.trim().to_ascii_lowercase().as_str() {
                "responses" | "response" => return Self::Responses,
                "chat" | "chat_completions" | "chat-completions" | "completions" => {
                    return Self::ChatCompletions;
                }
                _ => {}
            }
        }
        let trimmed = base_url.trim_end_matches('/');
        if trimmed.ends_with("/responses") {
            Self::Responses
        } else if trimmed.ends_with("/chat/completions") {
            Self::ChatCompletions
        } else {
            default_mode
        }
    }
}

/// Direct OpenAI (Responses API) and OpenAI-compatible (Chat Completions API) streaming client.
#[derive(Debug, Clone)]
pub struct OpenAiClient {
    http: reqwest::Client,
    model: String,
    api_key: String,
    base_url: String,
    api_mode: OpenAiApiMode,
    reasoning_effort: Option<String>,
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
        default_mode: OpenAiApiMode,
    ) -> Self {
        let api_mode = OpenAiApiMode::resolve(default_mode, &base_url);
        let reasoning_effort = std::env::var("OPENAI_REASONING_EFFORT")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        Self {
            http,
            model,
            api_key,
            base_url,
            api_mode,
            reasoning_effort,
        }
    }

    fn endpoint_url(&self) -> String {
        let base = self.base_url.trim_end_matches('/');
        match self.api_mode {
            OpenAiApiMode::Responses => {
                if base.ends_with("/responses") {
                    base.to_string()
                } else {
                    format!("{base}/responses")
                }
            }
            OpenAiApiMode::ChatCompletions => {
                if base.ends_with("/chat/completions") {
                    base.to_string()
                } else {
                    format!("{base}/chat/completions")
                }
            }
        }
    }

    fn build_responses_payload(&self, request: &LlmRequest) -> Value {
        let mut input: Vec<Value> = Vec::new();

        for msg in &request.messages {
            match msg {
                LlmMessage::User { text } => {
                    input.push(json!({
                        "type": "message",
                        "role": "user",
                        "content": [{ "type": "input_text", "text": text }],
                    }));
                }
                LlmMessage::Assistant {
                    text, tool_calls, ..
                } => {
                    if !text.is_empty() {
                        input.push(json!({
                            "type": "message",
                            "role": "assistant",
                            "content": [{ "type": "output_text", "text": text }],
                        }));
                    }
                    for call in tool_calls {
                        input.push(json!({
                            "type": "function_call",
                            "call_id": call.id,
                            "name": call.name,
                            "arguments": call.arguments.to_string(),
                        }));
                    }
                }
                LlmMessage::ToolResult {
                    tool_call_id,
                    content,
                    ..
                } => {
                    input.push(json!({
                        "type": "function_call_output",
                        "call_id": tool_call_id,
                        "output": content,
                    }));
                }
            }
        }

        let mut payload = json!({
            "model": self.model,
            "input": input,
            "stream": true,
        });

        if !request.system_prompt.trim().is_empty() {
            payload["instructions"] = json!(request.system_prompt);
        }
        if let Some(max_tokens) = request.max_tokens {
            payload["max_output_tokens"] = json!(max_tokens);
        }
        if let Some(temp) = request.temperature
            && !is_reasoning_model(&self.model)
        {
            payload["temperature"] = json!(temp);
        }
        if let Some(effort) = &self.reasoning_effort {
            payload["reasoning"] = json!({
                "effort": effort,
                "summary": "auto",
            });
        }

        if !request.tools.is_empty() {
            let tools: Vec<Value> = request
                .tools
                .iter()
                .map(|t| {
                    json!({
                        "type": "function",
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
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
                    "name": name,
                }),
            };
        }

        payload
    }

    fn build_chat_completions_payload(&self, request: &LlmRequest) -> Value {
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
        if let Some(temp) = request.temperature
            && !is_reasoning_model(&self.model)
        {
            payload["temperature"] = json!(temp);
        }
        if let Some(effort) = &self.reasoning_effort {
            payload["reasoning_effort"] = json!(effort);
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

fn is_reasoning_model(model: &str) -> bool {
    let m = model.trim().to_ascii_lowercase();
    m.starts_with("o1")
        || m.starts_with("o3")
        || m.starts_with("o4")
        || m.starts_with("gpt-5")
        || m.starts_with("gpt-6")
        || m.contains("codex")
        || m.contains("reasoning")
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
        let payload = match self.api_mode {
            OpenAiApiMode::Responses => self.build_responses_payload(&request),
            OpenAiApiMode::ChatCompletions => self.build_chat_completions_payload(&request),
        };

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
                match self.api_mode {
                    OpenAiApiMode::Responses => process_responses_sse_line(
                        &line,
                        &mut text,
                        &mut thought,
                        &mut partial_tools,
                        &mut finish_reason,
                        &stream_tx,
                    )?,
                    OpenAiApiMode::ChatCompletions => process_openai_sse_line(
                        &line,
                        &mut text,
                        &mut thought,
                        &mut partial_tools,
                        &mut finish_reason,
                        &stream_tx,
                    )?,
                }
            }
        }

        if let Some(line) = line_buf.flush_remaining() {
            match self.api_mode {
                OpenAiApiMode::Responses => process_responses_sse_line(
                    &line,
                    &mut text,
                    &mut thought,
                    &mut partial_tools,
                    &mut finish_reason,
                    &stream_tx,
                )?,
                OpenAiApiMode::ChatCompletions => process_openai_sse_line(
                    &line,
                    &mut text,
                    &mut thought,
                    &mut partial_tools,
                    &mut finish_reason,
                    &stream_tx,
                )?,
            }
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
                Some("length") | Some("max_output_tokens") => LlmStopReason::MaxTokens,
                Some("content_filter") | Some("refusal") => LlmStopReason::Refusal,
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

fn process_responses_sse_line(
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

    let event: Value = serde_json::from_str(data)
        .map_err(|e| LlmError::Parse(format!("OpenAI Responses SSE JSON: {e}")))?;

    match event.get("type").and_then(Value::as_str) {
        Some("response.output_text.delta") => {
            if let Some(delta) = event.get("delta").and_then(Value::as_str)
                && !delta.is_empty()
            {
                text.push_str(delta);
                if let Some(tx) = stream_tx {
                    let _ = tx.send(LlmStreamEvent::TextDelta(delta.to_string()));
                }
            }
        }
        Some("response.reasoning_summary_text.delta") | Some("response.reasoning_text.delta") => {
            if let Some(delta) = event.get("delta").and_then(Value::as_str)
                && !delta.is_empty()
            {
                thought.push_str(delta);
                if let Some(tx) = stream_tx {
                    let _ = tx.send(LlmStreamEvent::ThoughtDelta(delta.to_string()));
                }
            }
        }
        Some("response.output_item.added") => {
            let idx = event
                .get("output_index")
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize;
            if let Some(item) = event.get("item")
                && item.get("type").and_then(Value::as_str) == Some("function_call")
            {
                let entry = partial_tools.entry(idx).or_default();
                if let Some(id) = item
                    .get("call_id")
                    .or_else(|| item.get("id"))
                    .and_then(Value::as_str)
                {
                    entry.id = id.to_string();
                }
                if let Some(name) = item.get("name").and_then(Value::as_str) {
                    entry.name = name.to_string();
                }
                if let Some(args) = item.get("arguments").and_then(Value::as_str)
                    && !args.is_empty()
                {
                    entry.arguments = args.to_string();
                }
            }
        }
        Some("response.function_call_arguments.delta") => {
            let idx = event
                .get("output_index")
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize;
            if let Some(delta) = event.get("delta").and_then(Value::as_str) {
                partial_tools
                    .entry(idx)
                    .or_default()
                    .arguments
                    .push_str(delta);
            }
        }
        Some("response.function_call_arguments.done") => {
            let idx = event
                .get("output_index")
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize;
            let entry = partial_tools.entry(idx).or_default();
            if let Some(name) = event.get("name").and_then(Value::as_str) {
                entry.name = name.to_string();
            }
            if let Some(args) = event.get("arguments").and_then(Value::as_str) {
                entry.arguments = args.to_string();
            }
        }
        Some("response.output_item.done") => {
            let idx = event
                .get("output_index")
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize;
            if let Some(item) = event.get("item")
                && item.get("type").and_then(Value::as_str) == Some("function_call")
            {
                let entry = partial_tools.entry(idx).or_default();
                if let Some(id) = item
                    .get("call_id")
                    .or_else(|| item.get("id"))
                    .and_then(Value::as_str)
                {
                    entry.id = id.to_string();
                }
                if let Some(name) = item.get("name").and_then(Value::as_str) {
                    entry.name = name.to_string();
                }
                if let Some(args) = item.get("arguments").and_then(Value::as_str) {
                    entry.arguments = args.to_string();
                }
            }
        }
        Some("response.completed") | Some("response.incomplete") => {
            if let Some(resp_obj) = event.get("response") {
                if let Some(reason) = resp_obj
                    .get("incomplete_details")
                    .and_then(|d| d.get("reason"))
                    .and_then(Value::as_str)
                {
                    *finish_reason = Some(reason.to_string());
                }
                // Defensive fallback: capture any function_call items present in the final response
                // if output_item events were omitted.
                if partial_tools.is_empty()
                    && let Some(items) = resp_obj.get("output").and_then(Value::as_array)
                {
                    for (idx, item) in items.iter().enumerate() {
                        if item.get("type").and_then(Value::as_str) == Some("function_call") {
                            let id = item
                                .get("call_id")
                                .or_else(|| item.get("id"))
                                .and_then(Value::as_str)
                                .unwrap_or_default()
                                .to_string();
                            let name = item
                                .get("name")
                                .and_then(Value::as_str)
                                .unwrap_or_default()
                                .to_string();
                            let arguments = item
                                .get("arguments")
                                .and_then(Value::as_str)
                                .unwrap_or("{}")
                                .to_string();
                            partial_tools.insert(
                                idx,
                                PartialToolCall {
                                    id,
                                    name,
                                    arguments,
                                },
                            );
                        }
                    }
                }
            }
        }
        Some("response.failed") => {
            let body = event
                .get("response")
                .and_then(|r| r.get("error"))
                .unwrap_or(&event)
                .to_string();
            return Err(LlmError::Api { status: 500, body });
        }
        Some("error") => {
            return Err(LlmError::Api {
                status: 500,
                body: event.to_string(),
            });
        }
        _ => {}
    }

    Ok(())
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
    use crate::llm::ToolDefinition;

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

    #[test]
    fn parses_openai_responses_sse_reasoning_text_and_function_calls() {
        let mut text = String::new();
        let mut thought = String::new();
        let mut tools = BTreeMap::new();
        let mut finish = None;

        for line in [
            r#"data: {"type":"response.reasoning_summary_text.delta","delta":"Checking diff..."}"#,
            r#"data: {"type":"response.output_text.delta","delta":"Looks good."}"#,
            r#"data: {"type":"response.output_item.added","output_index":1,"item":{"type":"function_call","call_id":"call_resp_1","name":"submit_review","arguments":""}}"#,
            r#"data: {"type":"response.function_call_arguments.delta","output_index":1,"delta":"{\"verdict\":"}"#,
            r#"data: {"type":"response.function_call_arguments.delta","output_index":1,"delta":"\"APPROVED\"}"}"#,
            r#"data: {"type":"response.output_item.done","output_index":1,"item":{"type":"function_call","call_id":"call_resp_1","name":"submit_review","arguments":"{\"verdict\":\"APPROVED\"}"}}"#,
            r#"data: {"type":"response.completed","response":{"status":"completed","output":[]}}"#,
        ] {
            process_responses_sse_line(
                line,
                &mut text,
                &mut thought,
                &mut tools,
                &mut finish,
                &None,
            )
            .unwrap();
        }

        assert_eq!(thought, "Checking diff...");
        assert_eq!(text, "Looks good.");
        assert_eq!(tools[&1].id, "call_resp_1");
        assert_eq!(tools[&1].name, "submit_review");
        assert_eq!(tools[&1].arguments, r#"{"verdict":"APPROVED"}"#);
    }

    #[test]
    fn responses_payload_flattens_tools_and_omits_temperature_for_reasoning_models() {
        let client = OpenAiClient::new(
            reqwest::Client::new(),
            "gpt-6.3-astra".to_string(),
            "test-key".to_string(),
            "https://api.openai.com/v1".to_string(),
            OpenAiApiMode::Responses,
        );
        assert_eq!(client.endpoint_url(), "https://api.openai.com/v1/responses");

        let req = LlmRequest {
            system_prompt: "You are a reviewer.".to_string(),
            messages: vec![
                LlmMessage::User {
                    text: "Review this.".to_string(),
                },
                LlmMessage::Assistant {
                    text: String::new(),
                    thought: None,
                    tool_calls: vec![ToolCallRequest {
                        id: "call_1".to_string(),
                        name: "read_file".to_string(),
                        arguments: json!({"path": "a.rs"}),
                        thought_signature: None,
                    }],
                },
                LlmMessage::ToolResult {
                    tool_call_id: "call_1".to_string(),
                    tool_name: "read_file".to_string(),
                    content: "fn main() {}".to_string(),
                    is_error: false,
                },
            ],
            tools: vec![ToolDefinition {
                name: "submit_review".to_string(),
                description: "Submit verdict".to_string(),
                parameters: json!({"type": "object", "properties": {}}),
            }],
            tool_choice: ToolChoice::Specific("submit_review".to_string()),
            max_tokens: Some(4096),
            temperature: Some(0.0),
        };

        let payload = client.build_responses_payload(&req);
        assert_eq!(payload["instructions"], "You are a reviewer.");
        assert!(payload.get("temperature").is_none());
        assert_eq!(payload["tools"][0]["type"], "function");
        assert_eq!(payload["tools"][0]["name"], "submit_review");
        assert_eq!(
            payload["tool_choice"],
            json!({"type": "function", "name": "submit_review"})
        );
        assert_eq!(payload["input"][1]["type"], "function_call");
        assert_eq!(payload["input"][1]["call_id"], "call_1");
        assert_eq!(payload["input"][2]["type"], "function_call_output");
        assert_eq!(payload["input"][2]["call_id"], "call_1");
    }
}
