use std::path::{Path, PathBuf};
use std::sync::Arc;

use agent_client_protocol::v1::schema::{
    ContentBlock, ContentChunk, EmbeddedResourceResource, MessageId, Plan, PlanEntry,
    PlanEntryPriority, PlanEntryStatus, PlanUpdate, PlanUpdateContent, SessionId, SessionUpdate,
    StopReason,
};
use serde::{Deserialize, Serialize};
use similar::TextDiff;
use tokio::sync::{Mutex, mpsc};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::acp_bridge::AcpClientBridge;
use crate::config::AgentConfig;
use crate::diff::{GroundTruthDiff, WorkspaceBaseline};
use crate::llm::{
    LlmClient, LlmClientFactory, LlmError, LlmMessage, LlmRequest, LlmResponse, LlmStopReason,
    LlmStreamEvent, ToolChoice,
};
use crate::mcp::McpManager;
use crate::tools::{
    CommandExecutionRecord, PermissionPolicy, RecordedFileEdit, ToolAccessMode, ToolExecutor,
    implementer_tool_definitions, resolve_workspace_path_with_roots, reviewer_tool_definitions,
};

const UNRESOLVED_BLOCKER_MARKER: &str = "[UNRESOLVED_BLOCKER]";

/// Structured verdict returned by the Reviewer model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ReviewVerdict {
    Approved,
    ChangesRequested,
}

/// Concrete defect or unmet requirement flagged by the Reviewer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockingIssue {
    pub file: String,
    #[serde(default)]
    pub line: Option<u32>,
    #[serde(default = "default_severity")]
    pub severity: String,
    pub description: String,
    #[serde(default)]
    pub suggested_fix: Option<String>,
}

fn default_severity() -> String {
    "high".to_string()
}

/// Complete structured report produced by the Reviewer for one round.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReviewReport {
    pub verdict: ReviewVerdict,
    #[serde(default)]
    pub blocking_issues: Vec<BlockingIssue>,
    #[serde(default)]
    pub non_blocking_notes: Vec<String>,
    pub summary: String,
}

impl ReviewReport {
    /// Enforce consistency: non-empty blocking issues always prevent approval.
    pub fn normalized(mut self) -> Self {
        if !self.blocking_issues.is_empty() && self.verdict == ReviewVerdict::Approved {
            self.verdict = ReviewVerdict::ChangesRequested;
        }
        self
    }
}

/// Summary record of a single Implementer + Reviewer round.
#[derive(Debug, Clone)]
pub struct RoundRecord {
    pub round: usize,
    pub implementer_summary: String,
    pub implementer_flagged_blocker: bool,
    pub review: ReviewReport,
    pub changed_files: Vec<String>,
}

/// Persistent conversation histories for one ACP session.
#[derive(Debug, Default)]
pub struct ConversationHistories {
    pub implementer: Vec<LlmMessage>,
    pub reviewer: Vec<LlmMessage>,
}

/// Result of running a full prompt turn through the orchestrator state machine.
#[derive(Debug, Clone)]
pub struct OrchestratorOutcome {
    pub stop_reason: StopReason,
    pub rounds_completed: usize,
    pub final_verdict: Option<ReviewVerdict>,
    pub max_rounds_reached: bool,
    pub round_records: Vec<RoundRecord>,
}

#[derive(Debug, thiserror::Error)]
pub enum OrchestratorError {
    #[error("{0}")]
    Llm(#[from] LlmError),
    #[error("orchestrator error: {0}")]
    Other(String),
}

enum PlanStage {
    Implement(usize),
    Review(usize),
    Revise(usize),
    Finalize,
    Done,
}

/// Deterministic Implementer–Reviewer state machine.
pub struct DualModelOrchestrator {
    session_id: SessionId,
    cwd: PathBuf,
    additional_directories: Vec<PathBuf>,
    config: AgentConfig,
    bridge: Arc<dyn AcpClientBridge>,
    permissions: Arc<Mutex<PermissionPolicy>>,
    llm_factory: Arc<dyn LlmClientFactory>,
    mcp: Option<Arc<McpManager>>,
}

impl DualModelOrchestrator {
    pub fn new(
        session_id: SessionId,
        cwd: PathBuf,
        config: AgentConfig,
        bridge: Arc<dyn AcpClientBridge>,
        permissions: Arc<Mutex<PermissionPolicy>>,
        llm_factory: Arc<dyn LlmClientFactory>,
    ) -> Self {
        Self {
            session_id,
            cwd,
            additional_directories: Vec::new(),
            config,
            bridge,
            permissions,
            llm_factory,
            mcp: None,
        }
    }

    pub fn with_additional_directories(mut self, dirs: Vec<PathBuf>) -> Self {
        self.additional_directories = dirs;
        self
    }

    pub fn with_mcp(mut self, mcp: Option<Arc<McpManager>>) -> Self {
        self.mcp = mcp;
        self
    }

    /// Execute the entire Implementer <-> Reviewer loop for one `session/prompt` turn.
    pub async fn run_turn(
        &self,
        prompt_blocks: &[ContentBlock],
        histories: &mut ConversationHistories,
        cancel: &CancellationToken,
    ) -> Result<OrchestratorOutcome, OrchestratorError> {
        if cancel.is_cancelled() {
            return Ok(cancelled_outcome(Vec::new()));
        }

        let implementer_client = self.llm_factory.create(&self.config.implementer)?;
        let reviewer_client = self.llm_factory.create(&self.config.reviewer)?;

        // Step 1: Initialize Turn Context & capture baseline snapshot
        let reader_tools = ToolExecutor::new(
            self.session_id.clone(),
            self.cwd.clone(),
            self.bridge.clone(),
            self.permissions.clone(),
            ToolAccessMode::Reviewer {
                can_run_tests: false,
            },
        )
        .with_additional_roots(self.additional_directories.clone());
        let user_goal = extract_prompt_context(
            prompt_blocks,
            &self.cwd,
            &self.additional_directories,
            &reader_tools,
            cancel,
        )
        .await?;
        if cancel.is_cancelled() {
            return Ok(cancelled_outcome(Vec::new()));
        }

        let baseline =
            WorkspaceBaseline::capture_roots(&self.cwd, &self.additional_directories).await;
        let max_rounds = self.config.max_review_rounds.max(1);

        // Append initial user goal to Implementer's conversation history.
        histories.implementer.push(LlmMessage::User {
            text: user_goal.clone(),
        });

        let mut round_records: Vec<RoundRecord> = Vec::new();
        let mut all_recorded_edits: Vec<RecordedFileEdit> = Vec::new();

        for round in 1..=max_rounds {
            if cancel.is_cancelled() {
                return Ok(cancelled_outcome(round_records));
            }

            // Emit live checklist plan update
            let stage = if round == 1 {
                PlanStage::Implement(round)
            } else {
                PlanStage::Revise(round)
            };
            self.emit_plan(&stage, max_rounds).await;

            // Step 2: Implementer Phase (Model A)
            let impl_msg_id = MessageId::new(format!("impl-r{round}-{}", Uuid::new_v4()));
            self.emit_message_chunk(
                &impl_msg_id,
                format!(
                    "\n### [Round {round}/{max_rounds} - Implementer: {}]\n\n",
                    self.config.implementer.model
                ),
            )
            .await;

            let impl_executor = ToolExecutor::new(
                self.session_id.clone(),
                self.cwd.clone(),
                self.bridge.clone(),
                self.permissions.clone(),
                ToolAccessMode::Implementer,
            )
            .with_additional_roots(self.additional_directories.clone())
            .with_mcp(self.mcp.clone())
            .with_yolo_mode(self.config.yolo_mode);

            let impl_result = self
                .run_implementer_phase(
                    implementer_client.as_ref(),
                    &mut histories.implementer,
                    &impl_executor,
                    &impl_msg_id,
                    round,
                    max_rounds,
                    cancel,
                )
                .await?;

            all_recorded_edits.extend(impl_executor.take_recorded_edits().await);

            match impl_result.stop_reason {
                PhaseStop::Cancelled => return Ok(cancelled_outcome(round_records)),
                PhaseStop::MaxTokens => {
                    self.emit_message_chunk(
                        &impl_msg_id,
                        "\n\n*(Stopped: Implementer hit model token limit.)*\n".to_string(),
                    )
                    .await;
                    return Ok(OrchestratorOutcome {
                        stop_reason: StopReason::MaxTokens,
                        rounds_completed: round_records.len(),
                        final_verdict: None,
                        max_rounds_reached: false,
                        round_records,
                    });
                }
                PhaseStop::MaxToolSteps => {
                    self.emit_message_chunk(
                        &impl_msg_id,
                        "\n\n*(Stopped: Implementer reached maximum tool-call steps for this round.)*\n"
                            .to_string(),
                    )
                    .await;
                    return Ok(OrchestratorOutcome {
                        stop_reason: StopReason::MaxTurnRequests,
                        rounds_completed: round_records.len(),
                        final_verdict: None,
                        max_rounds_reached: false,
                        round_records,
                    });
                }
                PhaseStop::Refusal => {
                    return Ok(OrchestratorOutcome {
                        stop_reason: StopReason::Refusal,
                        rounds_completed: round_records.len(),
                        final_verdict: None,
                        max_rounds_reached: false,
                        round_records,
                    });
                }
                PhaseStop::Completed => {}
            }

            let impl_flagged_blocker = impl_result.text.contains(UNRESOLVED_BLOCKER_MARKER);

            // Step 3: Collect Ground-Truth Diff
            let mut ground_truth = baseline.collect_diff().await;
            merge_virtual_edits(
                &mut ground_truth,
                &self.cwd,
                &self.additional_directories,
                &all_recorded_edits,
            );

            if cancel.is_cancelled() {
                return Ok(cancelled_outcome(round_records));
            }

            // Step 4: Reviewer Phase (Model B - strictly read-only)
            self.emit_plan(&PlanStage::Review(round), max_rounds).await;
            let rev_msg_id = MessageId::new(format!("rev-r{round}-{}", Uuid::new_v4()));
            self.emit_message_chunk(
                &rev_msg_id,
                format!(
                    "\n\n### [Round {round}/{max_rounds} - Reviewer: {}]\n\n",
                    self.config.reviewer.model
                ),
            )
            .await;

            let rev_executor = ToolExecutor::new(
                self.session_id.clone(),
                self.cwd.clone(),
                self.bridge.clone(),
                self.permissions.clone(),
                ToolAccessMode::Reviewer {
                    can_run_tests: self.config.reviewer_can_run_tests,
                },
            )
            .with_additional_roots(self.additional_directories.clone())
            .with_yolo_mode(self.config.yolo_mode);

            let reviewer_prompt = build_reviewer_round_prompt(
                round,
                max_rounds,
                &user_goal,
                &ground_truth,
                &impl_result.text,
                &impl_result.command_records,
                &round_records,
            );
            histories.reviewer.push(LlmMessage::User {
                text: reviewer_prompt,
            });

            let rev_result = self
                .run_reviewer_phase(
                    reviewer_client.as_ref(),
                    &mut histories.reviewer,
                    &rev_executor,
                    &rev_msg_id,
                    cancel,
                )
                .await?;

            match rev_result.stop_reason {
                PhaseStop::Cancelled => return Ok(cancelled_outcome(round_records)),
                PhaseStop::MaxTokens => {
                    return Ok(OrchestratorOutcome {
                        stop_reason: StopReason::MaxTokens,
                        rounds_completed: round_records.len(),
                        final_verdict: None,
                        max_rounds_reached: false,
                        round_records,
                    });
                }
                PhaseStop::MaxToolSteps => {
                    return Ok(OrchestratorOutcome {
                        stop_reason: StopReason::MaxTurnRequests,
                        rounds_completed: round_records.len(),
                        final_verdict: None,
                        max_rounds_reached: false,
                        round_records,
                    });
                }
                PhaseStop::Refusal => {
                    return Ok(OrchestratorOutcome {
                        stop_reason: StopReason::Refusal,
                        rounds_completed: round_records.len(),
                        final_verdict: None,
                        max_rounds_reached: false,
                        round_records,
                    });
                }
                PhaseStop::Completed => {}
            }

            let report = rev_result.report.normalized();
            self.emit_message_chunk(&rev_msg_id, format_review_report(&report))
                .await;

            round_records.push(RoundRecord {
                round,
                implementer_summary: impl_result.text.clone(),
                implementer_flagged_blocker: impl_flagged_blocker,
                review: report.clone(),
                changed_files: ground_truth.changed_files.clone(),
            });

            // Step 5: Termination Check
            if report.verdict == ReviewVerdict::Approved && !impl_flagged_blocker {
                self.emit_plan(&PlanStage::Finalize, max_rounds).await;
                let final_id = MessageId::new(format!("final-{}", Uuid::new_v4()));
                self.emit_message_chunk(
                    &final_id,
                    format_final_approved_summary(
                        &self.config.implementer.model,
                        &self.config.reviewer.model,
                        &round_records,
                        &ground_truth,
                    ),
                )
                .await;
                self.emit_plan(&PlanStage::Done, max_rounds).await;

                return Ok(OrchestratorOutcome {
                    stop_reason: StopReason::EndTurn,
                    rounds_completed: round_records.len(),
                    final_verdict: Some(ReviewVerdict::Approved),
                    max_rounds_reached: false,
                    round_records,
                });
            }

            if round >= max_rounds {
                self.emit_plan(&PlanStage::Finalize, max_rounds).await;
                let final_id = MessageId::new(format!("final-{}", Uuid::new_v4()));
                self.emit_message_chunk(
                    &final_id,
                    format_max_rounds_summary(
                        &self.config.implementer.model,
                        &self.config.reviewer.model,
                        max_rounds,
                        &round_records,
                        &ground_truth,
                    ),
                )
                .await;
                self.emit_plan(&PlanStage::Done, max_rounds).await;

                return Ok(OrchestratorOutcome {
                    stop_reason: StopReason::EndTurn,
                    rounds_completed: round_records.len(),
                    final_verdict: Some(report.verdict),
                    max_rounds_reached: true,
                    round_records,
                });
            }

            // Prepare feedback message for Model A's next revision round.
            let feedback = build_implementer_feedback_message(round, &report, impl_flagged_blocker);
            histories.implementer.push(LlmMessage::User { text: feedback });
        }

        // Unreachable because `round >= max_rounds` returns inside the loop, but kept for safety.
        Ok(OrchestratorOutcome {
            stop_reason: StopReason::EndTurn,
            rounds_completed: round_records.len(),
            final_verdict: round_records.last().map(|r| r.review.verdict),
            max_rounds_reached: true,
            round_records,
        })
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_implementer_phase(
        &self,
        client: &dyn LlmClient,
        history: &mut Vec<LlmMessage>,
        executor: &ToolExecutor,
        msg_id: &MessageId,
        round: usize,
        max_rounds: usize,
        cancel: &CancellationToken,
    ) -> Result<ImplementerPhaseOutput, OrchestratorError> {
        let system_prompt = build_implementer_system_prompt(
            &self.cwd,
            &self.additional_directories,
            round,
            max_rounds,
        );
        let mut tools = implementer_tool_definitions();
        if let Some(mcp) = &self.mcp {
            tools.extend(mcp.tool_definitions());
        }
        let mut combined_text = String::new();
        let mut command_records = Vec::new();
        let step_limit = if self.config.max_tool_steps_per_phase == 0 {
            usize::MAX
        } else {
            self.config.max_tool_steps_per_phase
        };

        for _step in 0..step_limit {
            if cancel.is_cancelled() {
                return Ok(ImplementerPhaseOutput {
                    text: combined_text,
                    command_records,
                    stop_reason: PhaseStop::Cancelled,
                });
            }

            let req = LlmRequest {
                system_prompt: system_prompt.clone(),
                messages: history.clone(),
                tools: tools.clone(),
                tool_choice: ToolChoice::Auto,
                max_tokens: None,
                temperature: None,
            };

            let resp = match self.complete_with_streaming(client, req, msg_id, cancel).await {
                Ok(r) => r,
                Err(LlmError::Cancelled) => {
                    return Ok(ImplementerPhaseOutput {
                        text: combined_text,
                        command_records,
                        stop_reason: PhaseStop::Cancelled,
                    });
                }
                Err(e) => return Err(OrchestratorError::Llm(e)),
            };

            if !resp.text.is_empty() {
                if !combined_text.is_empty() && !combined_text.ends_with('\n') {
                    combined_text.push('\n');
                }
                combined_text.push_str(&resp.text);
            }

            history.push(LlmMessage::Assistant {
                text: resp.text.clone(),
                thought: resp.thought.clone(),
                tool_calls: resp.tool_calls.clone(),
            });

            if resp.tool_calls.is_empty() {
                let stop = match resp.stop_reason {
                    LlmStopReason::MaxTokens => PhaseStop::MaxTokens,
                    LlmStopReason::Refusal => PhaseStop::Refusal,
                    _ => PhaseStop::Completed,
                };
                return Ok(ImplementerPhaseOutput {
                    text: combined_text,
                    command_records,
                    stop_reason: stop,
                });
            }

            for call in &resp.tool_calls {
                if cancel.is_cancelled() {
                    return Ok(ImplementerPhaseOutput {
                        text: combined_text,
                        command_records,
                        stop_reason: PhaseStop::Cancelled,
                    });
                }
                let exec_out = executor.execute(&call.name, &call.arguments, cancel).await;
                if let Some(cmd_rec) = exec_out.command_record {
                    command_records.push(cmd_rec);
                }
                if exec_out.cancelled {
                    return Ok(ImplementerPhaseOutput {
                        text: combined_text,
                        command_records,
                        stop_reason: PhaseStop::Cancelled,
                    });
                }
                history.push(LlmMessage::ToolResult {
                    tool_call_id: call.id.clone(),
                    tool_name: call.name.clone(),
                    content: exec_out.content,
                    is_error: exec_out.is_error,
                });
            }
        }

        // Tool-step budget for this round was reached: ask the Implementer for a concise wrap-up
        // summary (with tools disabled) and hand off cleanly to the Reviewer instead of aborting.
        if cancel.is_cancelled() {
            return Ok(ImplementerPhaseOutput {
                text: combined_text,
                command_records,
                stop_reason: PhaseStop::Cancelled,
            });
        }
        self.emit_message_chunk(
            msg_id,
            format!(
                "\n\n*(Reached {step_limit} tool-call steps for this round — wrapping up and handing off to Reviewer.)*\n\n"
            ),
        )
        .await;
        history.push(LlmMessage::User {
            text: "You reached the tool-call step budget for this round. Do NOT call any more tools. Briefly summarize all changes you applied so far and list any remaining items for the next round so the Reviewer can inspect the current diff.".to_string(),
        });
        let wrap_req = LlmRequest {
            system_prompt,
            messages: history.clone(),
            tools,
            tool_choice: ToolChoice::None,
            max_tokens: None,
            temperature: None,
        };
        if let Ok(resp) = self
            .complete_with_streaming(client, wrap_req, msg_id, cancel)
            .await
        {
            if !resp.text.is_empty() {
                if !combined_text.is_empty() && !combined_text.ends_with('\n') {
                    combined_text.push('\n');
                }
                combined_text.push_str(&resp.text);
            }
            history.push(LlmMessage::Assistant {
                text: resp.text,
                thought: resp.thought,
                tool_calls: Vec::new(),
            });
        } else if cancel.is_cancelled() {
            return Ok(ImplementerPhaseOutput {
                text: combined_text,
                command_records,
                stop_reason: PhaseStop::Cancelled,
            });
        }

        Ok(ImplementerPhaseOutput {
            text: combined_text,
            command_records,
            stop_reason: PhaseStop::Completed,
        })
    }

    async fn run_reviewer_phase(
        &self,
        client: &dyn LlmClient,
        history: &mut Vec<LlmMessage>,
        executor: &ToolExecutor,
        msg_id: &MessageId,
        cancel: &CancellationToken,
    ) -> Result<ReviewerPhaseOutput, OrchestratorError> {
        let system_prompt = build_reviewer_system_prompt(
            &self.cwd,
            &self.additional_directories,
            self.config.reviewer_can_run_tests,
        );
        let tools = reviewer_tool_definitions(self.config.reviewer_can_run_tests);
        let mut forced_submit_attempted = false;
        let step_limit = if self.config.max_tool_steps_per_phase == 0 {
            usize::MAX
        } else {
            self.config.max_tool_steps_per_phase
        };

        for step in 0..step_limit {
            if cancel.is_cancelled() {
                return Ok(ReviewerPhaseOutput::cancelled());
            }

            let force_final_verdict = forced_submit_attempted || step + 1 == step_limit;
            let tool_choice = if force_final_verdict {
                ToolChoice::Specific("submit_review".to_string())
            } else {
                ToolChoice::Auto
            };

            let req = LlmRequest {
                system_prompt: system_prompt.clone(),
                messages: history.clone(),
                tools: tools.clone(),
                tool_choice,
                max_tokens: None,
                temperature: Some(0.0),
            };

            let resp = match self.complete_with_streaming(client, req, msg_id, cancel).await {
                Ok(r) => r,
                Err(LlmError::Cancelled) => return Ok(ReviewerPhaseOutput::cancelled()),
                Err(e) => return Err(OrchestratorError::Llm(e)),
            };

            history.push(LlmMessage::Assistant {
                text: resp.text.clone(),
                thought: resp.thought.clone(),
                tool_calls: resp.tool_calls.clone(),
            });

            if !resp.tool_calls.is_empty() {
                let mut submitted_report: Option<ReviewReport> = None;

                for call in &resp.tool_calls {
                    if cancel.is_cancelled() {
                        return Ok(ReviewerPhaseOutput::cancelled());
                    }

                    if call.name == "submit_review" {
                        match serde_json::from_value::<ReviewReport>(call.arguments.clone()) {
                            Ok(report) => {
                                history.push(LlmMessage::ToolResult {
                                    tool_call_id: call.id.clone(),
                                    tool_name: call.name.clone(),
                                    content: "Review verdict recorded.".to_string(),
                                    is_error: false,
                                });
                                submitted_report = Some(report);
                            }
                            Err(parse_err) => {
                                history.push(LlmMessage::ToolResult {
                                    tool_call_id: call.id.clone(),
                                    tool_name: call.name.clone(),
                                    content: format!(
                                        "Invalid submit_review arguments: {parse_err}. Please call submit_review again with valid JSON matching the schema."
                                    ),
                                    is_error: true,
                                });
                            }
                        }
                        continue;
                    }

                    let exec_out = executor.execute(&call.name, &call.arguments, cancel).await;
                    if exec_out.cancelled {
                        return Ok(ReviewerPhaseOutput::cancelled());
                    }
                    history.push(LlmMessage::ToolResult {
                        tool_call_id: call.id.clone(),
                        tool_name: call.name.clone(),
                        content: exec_out.content,
                        is_error: exec_out.is_error,
                    });
                }

                if let Some(report) = submitted_report {
                    return Ok(ReviewerPhaseOutput {
                        report,
                        stop_reason: PhaseStop::Completed,
                    });
                }
                continue;
            }

            // No tool calls returned — check if the text itself is valid JSON ReviewReport.
            if let Some(parsed) = try_parse_review_json(&resp.text) {
                return Ok(ReviewerPhaseOutput {
                    report: parsed,
                    stop_reason: PhaseStop::Completed,
                });
            }

            match resp.stop_reason {
                LlmStopReason::MaxTokens => {
                    return Ok(ReviewerPhaseOutput {
                        report: fallback_error_report("Reviewer hit max token limit."),
                        stop_reason: PhaseStop::MaxTokens,
                    });
                }
                LlmStopReason::Refusal => {
                    return Ok(ReviewerPhaseOutput {
                        report: fallback_error_report("Reviewer refused to complete."),
                        stop_reason: PhaseStop::Refusal,
                    });
                }
                _ => {}
            }

            if !forced_submit_attempted {
                forced_submit_attempted = true;
                history.push(LlmMessage::User {
                    text: "You MUST finalize this review round by calling the `submit_review` tool with `verdict`, `blocking_issues`, `non_blocking_notes`, and `summary`.".to_string(),
                });
                continue;
            }

            // Final defensive fallback if a provider refuses tool_choice enforcement.
            let summary = if resp.text.trim().is_empty() {
                "Reviewer did not return a structured verdict.".to_string()
            } else {
                resp.text.trim().to_string()
            };
            return Ok(ReviewerPhaseOutput {
                report: ReviewReport {
                    verdict: ReviewVerdict::ChangesRequested,
                    blocking_issues: vec![BlockingIssue {
                        file: "review".to_string(),
                        line: None,
                        severity: "medium".to_string(),
                        description: format!(
                            "Reviewer failed to invoke submit_review; raw feedback: {summary}"
                        ),
                        suggested_fix: None,
                    }],
                    non_blocking_notes: Vec::new(),
                    summary,
                },
                stop_reason: PhaseStop::Completed,
            });
        }

        Ok(ReviewerPhaseOutput {
            report: fallback_error_report("Reviewer reached maximum tool-call steps."),
            stop_reason: PhaseStop::MaxToolSteps,
        })
    }

    async fn complete_with_streaming(
        &self,
        client: &dyn LlmClient,
        request: LlmRequest,
        msg_id: &MessageId,
        cancel: &CancellationToken,
    ) -> Result<LlmResponse, LlmError> {
        let (tx, mut rx) = mpsc::unbounded_channel::<LlmStreamEvent>();
        let bridge = self.bridge.clone();
        let session_id = self.session_id.clone();
        let msg_id_owned = msg_id.clone();
        let thought_msg_id = MessageId::new(format!("thought-{}", msg_id.0));

        let forwarder = tokio::spawn(async move {
            while let Some(ev) = rx.recv().await {
                match ev {
                    LlmStreamEvent::TextDelta(delta) => {
                        let chunk = ContentChunk::new(ContentBlock::from(delta))
                            .message_id(msg_id_owned.clone());
                        let _ = bridge
                            .send_update(&session_id, SessionUpdate::AgentMessageChunk(chunk))
                            .await;
                    }
                    LlmStreamEvent::ThoughtDelta(delta) => {
                        let chunk = ContentChunk::new(ContentBlock::from(delta))
                            .message_id(thought_msg_id.clone());
                        let _ = bridge
                            .send_update(&session_id, SessionUpdate::AgentThoughtChunk(chunk))
                            .await;
                    }
                }
            }
        });

        let result = client.complete(request, cancel, Some(tx)).await;
        // `tx` is dropped here, allowing the forwarder task to flush any queued deltas and exit.
        let _ = forwarder.await;
        result
    }

    async fn emit_message_chunk(&self, msg_id: &MessageId, text: String) {
        if text.is_empty() {
            return;
        }
        let chunk = ContentChunk::new(ContentBlock::from(text)).message_id(msg_id.clone());
        let _ = self
            .bridge
            .send_update(&self.session_id, SessionUpdate::AgentMessageChunk(chunk))
            .await;
    }

    async fn emit_plan(&self, stage: &PlanStage, max_rounds: usize) {
        use PlanEntryPriority::{High, Low, Medium};
        use PlanEntryStatus::{Completed, InProgress, Pending};

        let entries = match stage {
            PlanStage::Implement(r) => vec![
                PlanEntry::new(
                    format!("Implement changes (Round {r}/{max_rounds} - {})", self.config.implementer.model),
                    High,
                    InProgress,
                ),
                PlanEntry::new(
                    format!("Review implementation ({})", self.config.reviewer.model),
                    High,
                    Pending,
                ),
                PlanEntry::new("Revise from review feedback if needed", Medium, Pending),
                PlanEntry::new("Finalize and summarize results", Low, Pending),
            ],
            PlanStage::Review(r) => vec![
                PlanEntry::new(
                    format!("Implement changes (Round {r}/{max_rounds} - {})", self.config.implementer.model),
                    High,
                    Completed,
                ),
                PlanEntry::new(
                    format!("Review implementation (Round {r}/{max_rounds} - {})", self.config.reviewer.model),
                    High,
                    InProgress,
                ),
                PlanEntry::new("Revise from review feedback if needed", Medium, Pending),
                PlanEntry::new("Finalize and summarize results", Low, Pending),
            ],
            PlanStage::Revise(r) => vec![
                PlanEntry::new(
                    format!("Initial implementation ({})", self.config.implementer.model),
                    High,
                    Completed,
                ),
                PlanEntry::new(
                    format!("Review implementation (Round {r}/{max_rounds} - {})", self.config.reviewer.model),
                    High,
                    Pending,
                ),
                PlanEntry::new(
                    format!("Revise from review feedback (Round {r}/{max_rounds} - {})", self.config.implementer.model),
                    Medium,
                    InProgress,
                ),
                PlanEntry::new("Finalize and summarize results", Low, Pending),
            ],
            PlanStage::Finalize => vec![
                PlanEntry::new("Implement changes", High, Completed),
                PlanEntry::new("Review implementation", High, Completed),
                PlanEntry::new("Revise from review feedback", Medium, Completed),
                PlanEntry::new("Finalize and summarize results", Low, InProgress),
            ],
            PlanStage::Done => vec![
                PlanEntry::new("Implement changes", High, Completed),
                PlanEntry::new("Review implementation", High, Completed),
                PlanEntry::new("Revise from review feedback", Medium, Completed),
                PlanEntry::new("Finalize and summarize results", Low, Completed),
            ],
        };

        let update = if self.bridge.client_capabilities().plan.is_some() {
            SessionUpdate::PlanUpdate(PlanUpdate::new(PlanUpdateContent::items(
                "dual-loop",
                entries,
            )))
        } else {
            SessionUpdate::Plan(Plan::new(entries))
        };

        let _ = self.bridge.send_update(&self.session_id, update).await;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PhaseStop {
    Completed,
    Cancelled,
    MaxTokens,
    MaxToolSteps,
    Refusal,
}

struct ImplementerPhaseOutput {
    text: String,
    command_records: Vec<CommandExecutionRecord>,
    stop_reason: PhaseStop,
}

struct ReviewerPhaseOutput {
    report: ReviewReport,
    stop_reason: PhaseStop,
}

impl ReviewerPhaseOutput {
    fn cancelled() -> Self {
        Self {
            report: fallback_error_report("Cancelled"),
            stop_reason: PhaseStop::Cancelled,
        }
    }
}

fn cancelled_outcome(round_records: Vec<RoundRecord>) -> OrchestratorOutcome {
    OrchestratorOutcome {
        stop_reason: StopReason::Cancelled,
        rounds_completed: round_records.len(),
        final_verdict: round_records.last().map(|r| r.review.verdict),
        max_rounds_reached: false,
        round_records,
    }
}

fn fallback_error_report(msg: &str) -> ReviewReport {
    ReviewReport {
        verdict: ReviewVerdict::ChangesRequested,
        blocking_issues: Vec::new(),
        non_blocking_notes: Vec::new(),
        summary: msg.to_string(),
    }
}

async fn extract_prompt_context(
    blocks: &[ContentBlock],
    cwd: &Path,
    additional_roots: &[PathBuf],
    reader: &ToolExecutor,
    cancel: &CancellationToken,
) -> Result<String, OrchestratorError> {
    let mut parts = Vec::new();
    for block in blocks {
        match block {
            ContentBlock::Text(t) => {
                if !t.text.is_empty() {
                    parts.push(t.text.clone());
                }
            }
            ContentBlock::ResourceLink(link) => {
                let mut section = format!(
                    "\n[Referenced Resource: {} ({})]",
                    link.name, link.uri
                );
                if let Some(desc) = &link.description {
                    section.push_str(&format!("\nDescription: {desc}"));
                }
                if let Some(file_path) = link.uri.strip_prefix("file://")
                    && let Ok(abs) =
                        resolve_workspace_path_with_roots(cwd, additional_roots, file_path)
                    && let Ok(content) = reader.read_file_raw(&abs, None, None, cancel).await
                {
                    section.push_str(&format!("\n```\n{}\n```", content));
                }
                parts.push(section);
            }
            ContentBlock::Resource(embedded) => match &embedded.resource {
                EmbeddedResourceResource::TextResourceContents(txt) => {
                    parts.push(format!(
                        "\n[Embedded Context: {}]\n```\n{}\n```",
                        txt.uri, txt.text
                    ));
                }
                EmbeddedResourceResource::BlobResourceContents(blob) => {
                    parts.push(format!(
                        "\n[Embedded Binary Resource: {} ({} base64 chars)]",
                        blob.uri,
                        blob.blob.len()
                    ));
                }
                _ => {}
            },
            ContentBlock::Image(img) => {
                parts.push(format!("\n[Attached Image: {}]", img.mime_type));
            }
            ContentBlock::Audio(aud) => {
                parts.push(format!("\n[Attached Audio: {}]", aud.mime_type));
            }
            _ => {}
        }
    }
    Ok(parts.join("\n").trim().to_string())
}

fn merge_virtual_edits(
    diff: &mut GroundTruthDiff,
    cwd: &Path,
    additional_roots: &[PathBuf],
    recorded: &[RecordedFileEdit],
) {
    if recorded.is_empty() {
        return;
    }
    let multi_root = !additional_roots.is_empty();
    let mut roots: Vec<PathBuf> = vec![cwd.to_path_buf()];
    roots.extend(additional_roots.iter().cloned());

    for edit in recorded {
        let rel = roots
            .iter()
            .find_map(|r| {
                let canon_r = r.canonicalize().unwrap_or_else(|_| r.clone());
                edit.path
                    .strip_prefix(&canon_r)
                    .or_else(|_| edit.path.strip_prefix(r))
                    .ok()
                    .map(|p| {
                        if multi_root {
                            let lbl = r
                                .file_name()
                                .map(|n| n.to_string_lossy().into_owned())
                                .unwrap_or_else(|| r.display().to_string());
                            format!("{lbl}/{}", p.to_string_lossy())
                        } else {
                            p.to_string_lossy().to_string()
                        }
                    })
            })
            .unwrap_or_else(|| edit.path.to_string_lossy().to_string());
        if diff.changed_files.contains(&rel) {
            continue;
        }
        diff.changed_files.push(rel.clone());
        diff.has_workspace_changes = true;
        let old = edit.old_text.as_deref().unwrap_or("");
        let new = edit.new_text.as_deref().unwrap_or("");
        let old_hdr = if edit.old_text.is_some() {
            format!("a/{rel}")
        } else {
            "/dev/null".to_string()
        };
        let new_hdr = if edit.new_text.is_some() {
            format!("b/{rel}")
        } else {
            "/dev/null".to_string()
        };
        let rendered = TextDiff::from_lines(old, new)
            .unified_diff()
            .context_radius(3)
            .header(&old_hdr, &new_hdr)
            .to_string();
        diff.unified_diff.push_str(&rendered);
        if !diff.unified_diff.ends_with('\n') {
            diff.unified_diff.push('\n');
        }
    }
}

fn format_workspace_roots(cwd: &Path, additional_roots: &[PathBuf]) -> String {
    if additional_roots.is_empty() {
        format!("Workspace root: {}", cwd.display())
    } else {
        let mut s = format!("Primary workspace root (cwd): {}", cwd.display());
        s.push_str("\nAdditional workspace roots:");
        for dir in additional_roots {
            s.push_str(&format!("\n- {}", dir.display()));
        }
        s.push_str("\n(Relative paths resolve against primary cwd; use absolute paths to access files inside additional workspace roots.)");
        s
    }
}

fn build_implementer_system_prompt(
    cwd: &Path,
    additional_roots: &[PathBuf],
    round: usize,
    max_rounds: usize,
) -> String {
    let roots_desc = format_workspace_roots(cwd, additional_roots);
    format!(
        "You are the Implementer model inside a deterministic dual-model coding agent.\n\
{roots_desc}\n\
Current review round: {round} of {max_rounds}.\n\n\
Your responsibilities:\n\
1. Inspect the workspace using your tools and fulfill the user's request cleanly and accurately. Batch independent reads/searches in parallel when helpful and avoid redundant re-reads.\n\
2. Apply minimal, well-structured edits directly to workspace files (or draft a complete technical proposal if the task asks for a plan/proposal rather than file edits).\n\
3. Run build/test commands when appropriate to verify your changes.\n\
4. Finish with a concise summary of what you changed and why.\n\
5. On revision rounds (round > 1), explicitly address EVERY blocking issue from the Reviewer. If you disagree with a Reviewer item, explain your technical pushback with concrete file/line evidence.\n\
6. Only if an external obstacle makes completion impossible (for example, a rejected user permission or missing dependency you cannot resolve), include the exact token `{UNRESOLVED_BLOCKER_MARKER}` with a clear explanation."
    )
}

fn build_reviewer_system_prompt(
    cwd: &Path,
    additional_roots: &[PathBuf],
    can_run_tests: bool,
) -> String {
    let test_note = if can_run_tests {
        "You may inspect files with read_file/list_files/search_files and run read-only verification commands via run_command. NEVER modify workspace files."
    } else {
        "You have strictly read-only inspection tools (read_file, list_files, search_files). You cannot edit files or execute shell commands."
    };
    let roots_desc = format_workspace_roots(cwd, additional_roots);

    format!(
        "You are the Reviewer model inside a deterministic dual-model coding agent.\n\
{roots_desc}\n\
{test_note}\n\n\
Your responsibilities:\n\
1. Rigorously inspect the ground-truth workspace diff (or proposal text) and read relevant surrounding files in the workspace.\n\
2. Check for correctness bugs, edge cases, security issues, design flaws, regressions, and any unmet user requirements.\n\
3. Carefully evaluate any technical rebuttal or pushback from the Implementer — verify claims against the actual codebase before insisting on changes.\n\
4. Separate true blocking issues (bugs, broken behavior, unmet requirements) from non-blocking suggestions (minor style nits).\n\
5. You MUST conclude every review by calling the `submit_review` tool:\n\
   - Set `verdict` to `APPROVED` ONLY when `blocking_issues` is empty.\n\
   - Set `verdict` to `CHANGES_REQUESTED` whenever one or more concrete `blocking_issues` remain."
    )
}

fn build_reviewer_round_prompt(
    round: usize,
    max_rounds: usize,
    user_goal: &str,
    diff: &GroundTruthDiff,
    implementer_text: &str,
    command_records: &[CommandExecutionRecord],
    prior_rounds: &[RoundRecord],
) -> String {
    let mut out = format!(
        "## Review Round {round} of {max_rounds}\n\n\
### Original User Task\n{user_goal}\n\n\
### Ground-Truth Workspace Diff\n{}\n\n",
        diff.format_for_reviewer()
    );

    if !command_records.is_empty() {
        out.push_str("### Commands / Tests Run During This Round\n");
        for cmd in command_records {
            let code = cmd
                .exit_code
                .map(|c| c.to_string())
                .unwrap_or_else(|| "unknown".to_string());
            out.push_str(&format!(
                "- `{}` (exit code: {code})\n```\n{}\n```\n",
                cmd.command_display,
                cmd.output.trim()
            ));
        }
        out.push('\n');
    }

    out.push_str(&format!(
        "### Implementer Summary / Explanation\n{}\n\n",
        if implementer_text.trim().is_empty() {
            "(Implementer produced no text summary.)"
        } else {
            implementer_text.trim()
        }
    ));

    if !prior_rounds.is_empty() {
        out.push_str("### Prior Review Rounds\n");
        for prev in prior_rounds {
            out.push_str(&format!(
                "- Round {}: {:?} ({} blocking issue(s)) — {}\n",
                prev.round,
                prev.review.verdict,
                prev.review.blocking_issues.len(),
                prev.review.summary
            ));
        }
        out.push('\n');
    }

    out.push_str("Inspect the codebase as needed, then call `submit_review` with your structured verdict.");
    out
}

fn build_implementer_feedback_message(
    round: usize,
    report: &ReviewReport,
    impl_flagged_blocker: bool,
) -> String {
    let mut out = format!("The Reviewer requested changes after Round {round}.\n\n");
    out.push_str(&format!("Reviewer summary: {}\n\n", report.summary));

    if !report.blocking_issues.is_empty() {
        out.push_str("Blocking issues to resolve:\n");
        for (idx, issue) in report.blocking_issues.iter().enumerate() {
            let loc = match issue.line {
                Some(line) => format!("{}:{line}", issue.file),
                None => issue.file.clone(),
            };
            out.push_str(&format!(
                "{}. [{}] `{}` — {}\n",
                idx + 1,
                issue.severity,
                loc,
                issue.description
            ));
            if let Some(fix) = &issue.suggested_fix {
                out.push_str(&format!("   Suggested fix: {fix}\n"));
            }
        }
        out.push('\n');
    }

    if impl_flagged_blocker {
        out.push_str("Note: You previously flagged an unresolved blocker. Either resolve it now or explain whether it still prevents completion.\n\n");
    }

    out.push_str(
        "Address each blocking issue in the workspace (or provide concrete technical justification if you disagree), verify your changes, and summarize your updates.",
    );
    out
}

fn format_review_report(report: &ReviewReport) -> String {
    let badge = match report.verdict {
        ReviewVerdict::Approved => "APPROVED",
        ReviewVerdict::ChangesRequested => "CHANGES_REQUESTED",
    };
    let mut out = format!("\n**Verdict:** `{badge}`\n\n{}\n", report.summary.trim());

    if !report.blocking_issues.is_empty() {
        out.push_str("\n**Blocking Issues:**\n");
        for issue in &report.blocking_issues {
            let loc = match issue.line {
                Some(line) => format!("{}:{line}", issue.file),
                None => issue.file.clone(),
            };
            out.push_str(&format!(
                "- **[{}]** `{}`: {}",
                issue.severity, loc, issue.description
            ));
            if let Some(fix) = &issue.suggested_fix {
                out.push_str(&format!(" *(Suggested fix: {fix})*"));
            }
            out.push('\n');
        }
    }

    if !report.non_blocking_notes.is_empty() {
        out.push_str("\n**Non-Blocking Notes:**\n");
        for note in &report.non_blocking_notes {
            out.push_str(&format!("- {note}\n"));
        }
    }

    out
}

fn format_final_approved_summary(
    impl_model: &str,
    rev_model: &str,
    rounds: &[RoundRecord],
    diff: &GroundTruthDiff,
) -> String {
    let total_rounds = rounds.len();
    let caught_and_fixed: usize = rounds
        .iter()
        .take(total_rounds.saturating_sub(1))
        .map(|r| r.review.blocking_issues.len())
        .sum();

    let mut out = format!(
        "\n\n---\n### Final Summary (Approved after {total_rounds} round{})\n\n\
- **Implementer:** `{impl_model}`\n\
- **Reviewer:** `{rev_model}`\n\
- **Review rounds:** {total_rounds}\n\
- **Blocking issues caught and resolved:** {caught_and_fixed}\n",
        if total_rounds == 1 { "" } else { "s" }
    );

    if !diff.changed_files.is_empty() {
        out.push_str("- **Modified files:** ");
        out.push_str(
            &diff
                .changed_files
                .iter()
                .map(|f| format!("`{f}`"))
                .collect::<Vec<_>>()
                .join(", "),
        );
        out.push('\n');
    }

    if let Some(last) = rounds.last() {
        out.push_str(&format!(
            "\n**Final Reviewer Sign-off:** {}\n",
            last.review.summary.trim()
        ));
    }

    out
}

fn format_max_rounds_summary(
    impl_model: &str,
    rev_model: &str,
    max_rounds: usize,
    rounds: &[RoundRecord],
    diff: &GroundTruthDiff,
) -> String {
    let mut out = format!(
        "\n\n---\n### Final Summary (Max Review Rounds Reached: {max_rounds}/{max_rounds})\n\n\
The Implementer (`{impl_model}`) and Reviewer (`{rev_model}`) did not reach unanimous approval within {max_rounds} rounds.\n\n"
    );

    if !diff.changed_files.is_empty() {
        out.push_str("**Modified files currently in workspace:**\n");
        for f in &diff.changed_files {
            out.push_str(&format!("- `{f}`\n"));
        }
        out.push('\n');
    }

    if let Some(last) = rounds.last() {
        if !last.review.blocking_issues.is_empty() {
            out.push_str("**Remaining Reviewer Blocking Issues:**\n");
            for issue in &last.review.blocking_issues {
                let loc = match issue.line {
                    Some(line) => format!("{}:{line}", issue.file),
                    None => issue.file.clone(),
                };
                out.push_str(&format!(
                    "- **[{}]** `{}`: {}\n",
                    issue.severity, loc, issue.description
                ));
            }
            out.push('\n');
        }
        if !last.implementer_summary.trim().is_empty() {
            out.push_str(&format!(
                "**Latest Implementer Position:**\n{}\n",
                last.implementer_summary.trim()
            ));
        }
    }

    out
}

fn try_parse_review_json(raw: &str) -> Option<ReviewReport> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(parsed) = serde_json::from_str::<ReviewReport>(trimmed) {
        return Some(parsed);
    }
    // Extract fenced ```json ... ``` block if present
    let start = trimmed.find('{')?;
    let end = trimmed.rfind('}')?;
    if end > start {
        serde_json::from_str::<ReviewReport>(&trimmed[start..=end]).ok()
    } else {
        None
    }
}
