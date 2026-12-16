use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use serde_json::json;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use super::{
    LlmClient, LlmError, LlmRequest, LlmResponse, LlmStopReason, LlmStreamEvent, ToolCallRequest,
};

/// Built-in deterministic mock provider used for `acp-tck` and offline verification.
#[derive(Debug)]
pub struct EnvMockClient {
    model: String,
    scenario: String,
    call_count: AtomicUsize,
}

impl EnvMockClient {
    pub fn new(model: String, scenario: String) -> Self {
        Self {
            model,
            scenario,
            call_count: AtomicUsize::new(0),
        }
    }

    fn is_reviewer(request: &LlmRequest) -> bool {
        request.tools.iter().any(|t| t.name == "submit_review")
    }
}

#[async_trait]
impl LlmClient for EnvMockClient {
    async fn complete(
        &self,
        request: LlmRequest,
        cancel: &CancellationToken,
        stream_tx: Option<mpsc::UnboundedSender<LlmStreamEvent>>,
    ) -> Result<LlmResponse, LlmError> {
        let step = self.call_count.fetch_add(1, Ordering::SeqCst) + 1;

        let prompt_requests_slow = request.messages.iter().any(|m| match m {
            super::LlmMessage::User { text } => text.contains("ACP_TCK_CANCEL"),
            _ => false,
        });

        if self.scenario == "slow_cancel" || prompt_requests_slow {
            // Stream one initial chunk so the client observes an active turn before cancelling.
            if let Some(tx) = &stream_tx {
                let _ = tx.send(LlmStreamEvent::TextDelta(
                    "Starting long-running mock task...\n".to_string(),
                ));
            }
            tokio::select! {
                _ = cancel.cancelled() => return Err(LlmError::Cancelled),
                _ = tokio::time::sleep(Duration::from_secs(30)) => {}
            }
        }

        if cancel.is_cancelled() {
            return Err(LlmError::Cancelled);
        }

        if Self::is_reviewer(&request) {
            let (verdict, blocking, summary) = match self.scenario.as_str() {
                "revise_once" if step == 1 => (
                    "CHANGES_REQUESTED",
                    json!([{
                        "file": "proposal",
                        "line": 1,
                        "severity": "high",
                        "description": "Add edge-case handling before approval.",
                        "suggested_fix": "Cover empty inputs explicitly."
                    }]),
                    "Needs edge-case handling before approval.",
                ),
                "max_rounds" => (
                    "CHANGES_REQUESTED",
                    json!([{
                        "file": "proposal",
                        "line": 1,
                        "severity": "medium",
                        "description": "Outstanding disagreement remains.",
                        "suggested_fix": "Resolve design tradeoff."
                    }]),
                    "Still requesting changes.",
                ),
                _ => (
                    "APPROVED",
                    json!([]),
                    "Implementation satisfies the user task with no blocking issues.",
                ),
            };

            let thought = format!("Reviewing changes with mock model {} (call {}).", self.model, step);
            if let Some(tx) = &stream_tx {
                let _ = tx.send(LlmStreamEvent::ThoughtDelta(thought.clone()));
            }
            return Ok(LlmResponse {
                text: String::new(),
                thought: Some(thought),
                tool_calls: vec![ToolCallRequest {
                    id: format!("mock-review-{step}"),
                    name: "submit_review".to_string(),
                    arguments: json!({
                        "verdict": verdict,
                        "blocking_issues": blocking,
                        "non_blocking_notes": ["Mock review completed cleanly."],
                        "summary": summary,
                    }),
                    thought_signature: None,
                }],
                stop_reason: LlmStopReason::ToolUse,
            });
        }

        // Implementer mock response
        let is_final_synthesis = request.tools.is_empty()
            && request.messages.last().is_some_and(|m| match m {
                super::LlmMessage::User { text } => {
                    text.contains("Now write the FINAL, clean, standalone output")
                }
                _ => false,
            });
        let thought = format!("Planning implementation with mock model {} (call {}).", self.model, step);
        let text = if is_final_synthesis {
            format!("Final approved deliverable from {}.", self.model)
        } else {
            format!(
                "Completed mock implementation pass {} using {}.",
                step, self.model
            )
        };
        if let Some(tx) = &stream_tx {
            let _ = tx.send(LlmStreamEvent::ThoughtDelta(thought.clone()));
            let _ = tx.send(LlmStreamEvent::TextDelta(text.clone()));
        }

        Ok(LlmResponse {
            text,
            thought: Some(thought),
            tool_calls: Vec::new(),
            stop_reason: LlmStopReason::EndTurn,
        })
    }
}
