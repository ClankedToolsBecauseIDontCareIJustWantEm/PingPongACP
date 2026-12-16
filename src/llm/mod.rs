pub mod anthropic;
pub mod google;
pub mod mock;
pub mod openai;

use std::sync::Arc;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::config::{ModelEndpointConfig, ProviderKind};

/// UTF-8-safe byte buffer that splits incoming HTTP stream chunks on newline boundaries.
#[derive(Debug, Default)]
pub(crate) struct SseLineBuffer {
    bytes: Vec<u8>,
}

impl SseLineBuffer {
    pub fn push_and_drain_lines(&mut self, chunk: &[u8]) -> Vec<String> {
        self.bytes.extend_from_slice(chunk);
        let mut lines = Vec::new();
        while let Some(pos) = self.bytes.iter().position(|&b| b == b'\n') {
            let mut line_bytes: Vec<u8> = self.bytes.drain(..=pos).collect();
            line_bytes.pop(); // drop '\n'
            if line_bytes.last() == Some(&b'\r') {
                line_bytes.pop();
            }
            lines.push(String::from_utf8_lossy(&line_bytes).into_owned());
        }
        lines
    }

    pub fn flush_remaining(&mut self) -> Option<String> {
        if self.bytes.is_empty() {
            return None;
        }
        let mut line_bytes = std::mem::take(&mut self.bytes);
        if line_bytes.last() == Some(&b'\r') {
            line_bytes.pop();
        }
        let s = String::from_utf8_lossy(&line_bytes).into_owned();
        if s.trim().is_empty() {
            None
        } else {
            Some(s)
        }
    }
}

/// Errors produced by LLM providers.
#[derive(Debug, Error)]
pub enum LlmError {
    #[error("operation cancelled")]
    Cancelled,
    #[error("missing API key for provider {provider} (model {model}): {hint}")]
    MissingApiKey {
        provider: String,
        model: String,
        hint: String,
    },
    #[error("HTTP request failed: {0}")]
    Http(String),
    #[error("provider API error ({status}): {body}")]
    Api { status: u16, body: String },
    #[error("failed to parse provider response: {0}")]
    Parse(String),
    #[error("{0}")]
    Unsupported(String),
}

/// JSON-schema definition of a callable tool.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolDefinition {
    pub name: String,
    pub description: String,
    pub parameters: serde_json::Value,
}

/// A tool call requested by the model.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolCallRequest {
    pub id: String,
    pub name: String,
    pub arguments: serde_json::Value,
    /// Optional provider-specific signature (e.g., Gemini `thoughtSignature`) preserved across turns.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thought_signature: Option<String>,
}

/// Controls how the model chooses tools during a completion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolChoice {
    Auto,
    None,
    Required,
    Specific(String),
}

/// Conversation message in the provider-agnostic history.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum LlmMessage {
    User {
        text: String,
    },
    Assistant {
        text: String,
        thought: Option<String>,
        tool_calls: Vec<ToolCallRequest>,
    },
    ToolResult {
        tool_call_id: String,
        tool_name: String,
        content: String,
        is_error: bool,
    },
}

/// Completion request sent to a provider adapter.
#[derive(Debug, Clone)]
pub struct LlmRequest {
    pub system_prompt: String,
    pub messages: Vec<LlmMessage>,
    pub tools: Vec<ToolDefinition>,
    pub tool_choice: ToolChoice,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
}

/// Incremental streaming events emitted while a completion is in progress.
#[derive(Debug, Clone)]
pub enum LlmStreamEvent {
    ThoughtDelta(String),
    TextDelta(String),
}

/// Normalized stop reason from an LLM provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LlmStopReason {
    EndTurn,
    ToolUse,
    MaxTokens,
    Refusal,
}

/// Full aggregated completion response.
#[derive(Debug, Clone)]
pub struct LlmResponse {
    pub text: String,
    pub thought: Option<String>,
    pub tool_calls: Vec<ToolCallRequest>,
    pub stop_reason: LlmStopReason,
}

/// Provider-agnostic async LLM client trait.
#[async_trait]
pub trait LlmClient: Send + Sync {
    async fn complete(
        &self,
        request: LlmRequest,
        cancel: &CancellationToken,
        stream_tx: Option<mpsc::UnboundedSender<LlmStreamEvent>>,
    ) -> Result<LlmResponse, LlmError>;
}

/// Factory that resolves a `ModelEndpointConfig` into a concrete `LlmClient`.
pub trait LlmClientFactory: Send + Sync {
    fn create(&self, endpoint: &ModelEndpointConfig) -> Result<Arc<dyn LlmClient>, LlmError>;
}

/// Default factory backed by real HTTP provider adapters plus the local `mock` backend.
#[derive(Debug, Clone)]
pub struct DefaultLlmClientFactory {
    http: reqwest::Client,
    mock_scenario: String,
}

impl DefaultLlmClientFactory {
    pub fn new(mock_scenario: impl Into<String>) -> Self {
        let http = reqwest::Client::builder()
            .connect_timeout(std::time::Duration::from_secs(30))
            .build()
            .expect("failed to construct reqwest HTTP client");
        Self {
            http,
            mock_scenario: mock_scenario.into(),
        }
    }
}

impl LlmClientFactory for DefaultLlmClientFactory {
    fn create(&self, endpoint: &ModelEndpointConfig) -> Result<Arc<dyn LlmClient>, LlmError> {
        match endpoint.provider {
            ProviderKind::Mock => Ok(Arc::new(mock::EnvMockClient::new(
                endpoint.model.clone(),
                self.mock_scenario.clone(),
            ))),
            ProviderKind::Google => {
                let api_key = endpoint.resolve_api_key().ok_or_else(|| {
                    LlmError::MissingApiKey {
                        provider: endpoint.provider.as_str().to_string(),
                        model: endpoint.model.clone(),
                        hint: "set IMPLEMENTER_API_KEY/REVIEWER_API_KEY or GEMINI_API_KEY"
                            .to_string(),
                    }
                })?;
                Ok(Arc::new(google::GoogleGeminiClient::new(
                    self.http.clone(),
                    endpoint.model.clone(),
                    api_key,
                    endpoint.resolve_base_url(),
                )))
            }
            ProviderKind::OpenAi | ProviderKind::OpenAiCompatible => {
                let api_key = endpoint.resolve_api_key().ok_or_else(|| {
                    LlmError::MissingApiKey {
                        provider: endpoint.provider.as_str().to_string(),
                        model: endpoint.model.clone(),
                        hint: "set IMPLEMENTER_API_KEY/REVIEWER_API_KEY or OPENAI_API_KEY"
                            .to_string(),
                    }
                })?;
                let default_mode = match endpoint.provider {
                    ProviderKind::OpenAi => openai::OpenAiApiMode::Responses,
                    _ => openai::OpenAiApiMode::ChatCompletions,
                };
                Ok(Arc::new(openai::OpenAiClient::new(
                    self.http.clone(),
                    endpoint.model.clone(),
                    api_key,
                    endpoint.resolve_base_url(),
                    default_mode,
                )))
            }
            ProviderKind::Anthropic => {
                let api_key = endpoint.resolve_api_key().ok_or_else(|| {
                    LlmError::MissingApiKey {
                        provider: endpoint.provider.as_str().to_string(),
                        model: endpoint.model.clone(),
                        hint: "set IMPLEMENTER_API_KEY/REVIEWER_API_KEY or ANTHROPIC_API_KEY"
                            .to_string(),
                    }
                })?;
                Ok(Arc::new(anthropic::AnthropicClient::new(
                    self.http.clone(),
                    endpoint.model.clone(),
                    api_key,
                    endpoint.resolve_base_url(),
                )))
            }
            ProviderKind::AntigravityAcp
            | ProviderKind::CodexAcp
            | ProviderKind::ClaudeAcp
            | ProviderKind::GeminiAcp
            | ProviderKind::Acp => Err(LlmError::Unsupported(format!(
                "provider `{}` uses the child ACP backend rather than direct HTTP LLM calls",
                endpoint.provider.as_str()
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::SseLineBuffer;

    #[test]
    fn sse_line_buffer_preserves_split_multibyte_utf8_across_chunks() {
        let mut buf = SseLineBuffer::default();
        // Rocket emoji 🚀 is 4 UTF-8 bytes: F0 9F 9A 80
        let full = "data: hello 🚀\r\ndata: world\n".as_bytes();
        let split = 14; // right in the middle of 🚀
        let first = buf.push_and_drain_lines(&full[..split]);
        assert!(first.is_empty());
        let second = buf.push_and_drain_lines(&full[split..]);
        assert_eq!(second, vec!["data: hello 🚀", "data: world"]);
        assert!(buf.flush_remaining().is_none());
    }
}
