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
use crate::child_acp::{ChildConnectParams, ChildRole, ChildSessionPool, ChildTurnContext};
use crate::config::{AgentConfig, ReviewRoundLimit};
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
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct ConversationHistories {
    pub implementer: Vec<LlmMessage>,
    pub reviewer: Vec<LlmMessage>,
    /// Optional persisted child ACP session ID for the Implementer (used to resume subscription CLI threads).
    #[serde(default)]
    pub child_implementer_session_id: Option<String>,
    /// Optional persisted child ACP session ID for the Reviewer (used to resume subscription CLI threads).
    #[serde(default)]
    pub child_reviewer_session_id: Option<String>,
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
    DirectRunning,
    DirectDone,
    Implement(usize),
    Review(usize),
    Revise(usize),
    Finalize,
    Done,
}

/// Callback invoked after each completed review round to persist LLM conversation histories.
pub type HistoryCheckpointHook = Arc<dyn Fn(&ConversationHistories) + Send + Sync>;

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
    child_pool: Option<Arc<ChildSessionPool>>,
    on_history_checkpoint: Option<HistoryCheckpointHook>,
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
            child_pool: None,
            on_history_checkpoint: None,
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

    pub fn with_child_pool(mut self, pool: Arc<ChildSessionPool>) -> Self {
        self.child_pool = Some(pool);
        self
    }

    pub fn with_history_checkpoint(mut self, hook: HistoryCheckpointHook) -> Self {
        self.on_history_checkpoint = Some(hook);
        self
    }

    fn checkpoint_histories(&self, histories: &ConversationHistories) {
        if let Some(hook) = &self.on_history_checkpoint {
            hook(histories);
        }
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

        let implementer_client = if self.config.implementer.provider.is_acp() {
            None
        } else {
            Some(self.llm_factory.create(&self.config.implementer)?)
        };
        let reviewer_client =
            if !self.config.pingpong_enabled || self.config.reviewer.provider.is_acp() {
                None
            } else {
                Some(self.llm_factory.create(&self.config.reviewer)?)
            };
        let child_pool = self
            .child_pool
            .clone()
            .unwrap_or_else(|| Arc::new(ChildSessionPool::new()));

        let impl_label = self.config.implementer.display_label();
        let rev_label = self.config.reviewer.display_label();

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

        // Fast path: Ping-Pong review loop disabled ("Direct / Implementer-only" mode).
        // Skips baseline diff capture, Reviewer, and post-approval synthesis for fast Q&A and
        // lower token usage while preserving the Implementer's full thread history & child session.
        if !self.config.pingpong_enabled {
            return self
                .run_direct_implementer_turn(
                    implementer_client.as_deref(),
                    &child_pool,
                    &impl_label,
                    user_goal,
                    histories,
                    cancel,
                )
                .await;
        }

        let baseline =
            WorkspaceBaseline::capture_roots(&self.cwd, &self.additional_directories).await;
        let round_limit = self.config.max_review_rounds;

        // Append initial user goal to Implementer's conversation history.
        let mut current_impl_prompt = user_goal.clone();
        histories.implementer.push(LlmMessage::User {
            text: user_goal.clone(),
        });

        let mut round_records: Vec<RoundRecord> = Vec::new();
        let mut all_recorded_edits: Vec<RecordedFileEdit> = Vec::new();

        for round in 1usize.. {
            if cancel.is_cancelled() {
                return Ok(cancelled_outcome(round_records));
            }

            let round_label = round_limit.format_round_label(round);

            // Emit live checklist plan update
            let stage = if round == 1 {
                PlanStage::Implement(round)
            } else {
                PlanStage::Revise(round)
            };
            self.emit_plan(&stage, round_limit).await;

            // Step 2: Implementer Phase (Model A)
            let impl_msg_id = MessageId::new(format!("impl-r{round}-{}", Uuid::new_v4()));
            self.emit_message_chunk(
                &impl_msg_id,
                format!("\n### [{round_label} - Implementer: {impl_label}]\n\n"),
            )
            .await;

            let impl_result = if let Some(client) = implementer_client.as_ref() {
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

                let system_prompt = build_implementer_system_prompt(
                    &self.cwd,
                    &self.additional_directories,
                    round,
                    round_limit,
                );
                let res = self
                    .run_implementer_phase(
                        client.as_ref(),
                        &mut histories.implementer,
                        &impl_executor,
                        &impl_msg_id,
                        system_prompt,
                        cancel,
                    )
                    .await?;
                all_recorded_edits.extend(impl_executor.take_recorded_edits().await);
                res
            } else {
                let system_prompt = build_implementer_system_prompt(
                    &self.cwd,
                    &self.additional_directories,
                    round,
                    round_limit,
                );
                let (res, child_edits) = self
                    .run_implementer_via_child_acp(
                        &child_pool,
                        &current_impl_prompt,
                        histories,
                        &impl_msg_id,
                        format!("r{round}-impl"),
                        system_prompt,
                        cancel,
                    )
                    .await?;
                all_recorded_edits.extend(child_edits);
                res
            };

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
            self.emit_plan(&PlanStage::Review(round), round_limit).await;
            let rev_msg_id = MessageId::new(format!("rev-r{round}-{}", Uuid::new_v4()));
            self.emit_message_chunk(
                &rev_msg_id,
                format!("\n\n### [{round_label} - Reviewer: {rev_label}]\n\n"),
            )
            .await;

            let reviewer_prompt = build_reviewer_round_prompt(
                round,
                round_limit,
                &user_goal,
                &ground_truth,
                &impl_result.text,
                &impl_result.command_records,
                &round_records,
            );
            histories.reviewer.push(LlmMessage::User {
                text: reviewer_prompt.clone(),
            });

            let rev_result = if let Some(client) = reviewer_client.as_ref() {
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

                self.run_reviewer_phase(
                    client.as_ref(),
                    &mut histories.reviewer,
                    &rev_executor,
                    &rev_msg_id,
                    cancel,
                )
                .await?
            } else {
                self.run_reviewer_via_child_acp(
                    &child_pool,
                    &reviewer_prompt,
                    histories,
                    &rev_msg_id,
                    round,
                    cancel,
                )
                .await?
            };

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
            self.checkpoint_histories(histories);

            // Step 5: Termination Check
            if report.verdict == ReviewVerdict::Approved && !impl_flagged_blocker {
                if round_limit.stops_on_approval() {
                    self.emit_plan(&PlanStage::Finalize, round_limit).await;
                    let final_id = MessageId::new(format!("final-{}", Uuid::new_v4()));
                    self.emit_message_chunk(
                        &final_id,
                        format_final_approved_header(
                            &impl_label,
                            &rev_label,
                            &round_records,
                            &ground_truth,
                        ),
                    )
                    .await;

                    let final_stop = self
                        .run_implementer_final_output(
                            implementer_client.as_deref(),
                            &child_pool,
                            &user_goal,
                            &round_records,
                            &ground_truth,
                            histories,
                            &final_id,
                            round,
                            round_limit,
                            cancel,
                        )
                        .await;
                    if matches!(final_stop, PhaseStop::Cancelled) || cancel.is_cancelled() {
                        return Ok(cancelled_outcome(round_records));
                    }

                    self.checkpoint_histories(histories);
                    self.emit_plan(&PlanStage::Done, round_limit).await;

                    return Ok(OrchestratorOutcome {
                        stop_reason: StopReason::EndTurn,
                        rounds_completed: round_records.len(),
                        final_verdict: Some(ReviewVerdict::Approved),
                        max_rounds_reached: false,
                        round_records,
                    });
                }

                // Continuous mode: keep iterating even after approval until manually cancelled.
                self.emit_message_chunk(
                    &rev_msg_id,
                    format!(
                        "\n*(Round {round} approved — Continuous mode is active; continuing to Round {} until manually stopped.)*\n",
                        round + 1
                    ),
                )
                .await;
                let cont_msg = build_continuous_followup_message(round, &report);
                current_impl_prompt = cont_msg.clone();
                histories.implementer.push(LlmMessage::User { text: cont_msg });
                continue;
            }

            if let ReviewRoundLimit::Finite(max_rounds) = round_limit
                && round >= max_rounds.max(1)
            {
                let effective_max = max_rounds.max(1);
                self.emit_plan(&PlanStage::Finalize, round_limit).await;
                let final_id = MessageId::new(format!("final-{}", Uuid::new_v4()));
                self.emit_message_chunk(
                    &final_id,
                    format_max_rounds_summary(
                        &impl_label,
                        &rev_label,
                        effective_max,
                        &round_records,
                        &ground_truth,
                    ),
                )
                .await;
                self.emit_plan(&PlanStage::Done, round_limit).await;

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
            current_impl_prompt = feedback.clone();
            histories.implementer.push(LlmMessage::User { text: feedback });
        }

        // Unreachable because the loop is unbounded and exits explicitly on completion or cancel.
        Ok(cancelled_outcome(round_records))
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_direct_implementer_turn(
        &self,
        implementer_client: Option<&dyn LlmClient>,
        child_pool: &ChildSessionPool,
        impl_label: &str,
        user_goal: String,
        histories: &mut ConversationHistories,
        cancel: &CancellationToken,
    ) -> Result<OrchestratorOutcome, OrchestratorError> {
        let round_limit = self.config.max_review_rounds;
        self.emit_plan(&PlanStage::DirectRunning, round_limit).await;

        histories.implementer.push(LlmMessage::User {
            text: user_goal.clone(),
        });

        let msg_id = MessageId::new(format!("direct-{}", Uuid::new_v4()));
        self.emit_message_chunk(
            &msg_id,
            format!("\n### [Implementer: {impl_label} · Direct]\n\n"),
        )
        .await;

        let system_prompt =
            build_direct_implementer_system_prompt(&self.cwd, &self.additional_directories);

        let impl_result = if let Some(client) = implementer_client {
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

            self.run_implementer_phase(
                client,
                &mut histories.implementer,
                &impl_executor,
                &msg_id,
                system_prompt,
                cancel,
            )
            .await?
        } else {
            let (res, _edits) = self
                .run_implementer_via_child_acp(
                    child_pool,
                    &user_goal,
                    histories,
                    &msg_id,
                    format!("direct-{}", Uuid::new_v4().simple()),
                    system_prompt,
                    cancel,
                )
                .await?;
            res
        };

        self.checkpoint_histories(histories);

        let stop_reason = match impl_result.stop_reason {
            PhaseStop::Cancelled => StopReason::Cancelled,
            PhaseStop::MaxTokens => {
                self.emit_message_chunk(
                    &msg_id,
                    "\n\n*(Stopped: Implementer hit model token limit.)*\n".to_string(),
                )
                .await;
                StopReason::MaxTokens
            }
            PhaseStop::MaxToolSteps => {
                self.emit_message_chunk(
                    &msg_id,
                    "\n\n*(Stopped: Implementer reached maximum tool-call steps.)*\n".to_string(),
                )
                .await;
                StopReason::MaxTurnRequests
            }
            PhaseStop::Refusal => StopReason::Refusal,
            PhaseStop::Completed => {
                self.emit_plan(&PlanStage::DirectDone, round_limit).await;
                StopReason::EndTurn
            }
        };

        Ok(OrchestratorOutcome {
            stop_reason,
            rounds_completed: 0,
            final_verdict: None,
            max_rounds_reached: false,
            round_records: Vec::new(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_implementer_via_child_acp(
        &self,
        child_pool: &ChildSessionPool,
        round_prompt: &str,
        histories: &mut ConversationHistories,
        msg_id: &MessageId,
        tool_prefix: String,
        system_prompt: String,
        cancel: &CancellationToken,
    ) -> Result<(ImplementerPhaseOutput, Vec<RecordedFileEdit>), OrchestratorError> {
        let (child, is_fresh) = match child_pool
            .get_or_connect(ChildConnectParams {
                role: ChildRole::Implementer,
                endpoint: self.config.implementer.clone(),
                outer_session_id: self.session_id.clone(),
                cwd: self.cwd.clone(),
                additional_directories: self.additional_directories.clone(),
                bridge: self.bridge.clone(),
                yolo_mode: self.config.yolo_mode,
                reviewer_can_run_tests: self.config.reviewer_can_run_tests,
                resume_session_id: histories.child_implementer_session_id.clone(),
                status_msg_id: Some(msg_id.clone()),
                cancel: cancel.clone(),
            })
            .await
        {
            Ok(pair) => pair,
            Err(_) if cancel.is_cancelled() => {
                return Ok((
                    ImplementerPhaseOutput {
                        text: String::new(),
                        command_records: Vec::new(),
                        stop_reason: PhaseStop::Cancelled,
                    },
                    Vec::new(),
                ));
            }
            Err(err) => return Err(OrchestratorError::Other(err)),
        };

        histories.child_implementer_session_id = Some(child.child_session_id().to_string());

        let prompt_text = if is_fresh {
            let prior = summarize_prior_history(&histories.implementer, 1);
            if prior.is_empty() {
                format!("{system_prompt}\n\n---\n\n{round_prompt}")
            } else {
                format!(
                    "{system_prompt}\n\nPrior conversation context:\n{prior}\n\n---\n\n{round_prompt}"
                )
            }
        } else {
            round_prompt.to_string()
        };

        let thought_msg_id = MessageId::new(format!("{tool_prefix}-thought-{}", Uuid::new_v4()));
        let turn_ctx = ChildTurnContext {
            outer_session_id: self.session_id.clone(),
            bridge: self.bridge.clone(),
            msg_id: msg_id.clone(),
            thought_msg_id,
            tool_prefix,
            yolo_mode: self.config.yolo_mode,
            reviewer_can_run_tests: self.config.reviewer_can_run_tests,
            forbid_mutations: false,
            cancel: cancel.clone(),
        };

        let output = match child
            .prompt(vec![ContentBlock::from(prompt_text)], turn_ctx)
            .await
        {
            Ok(out) => out,
            Err(err) => {
                if !child.is_alive() {
                    child_pool.invalidate(ChildRole::Implementer).await;
                }
                return Err(OrchestratorError::Other(err));
            }
        };

        if !child.is_alive() {
            child_pool.invalidate(ChildRole::Implementer).await;
        }

        if !output.text.trim().is_empty() {
            histories.implementer.push(LlmMessage::Assistant {
                text: output.text.clone(),
                thought: None,
                tool_calls: Vec::new(),
            });
        }

        Ok((
            ImplementerPhaseOutput {
                text: output.text,
                command_records: output.command_records,
                stop_reason: map_acp_stop_reason(output.stop_reason),
            },
            output.recorded_edits,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_reviewer_via_child_acp(
        &self,
        child_pool: &ChildSessionPool,
        round_prompt: &str,
        histories: &mut ConversationHistories,
        msg_id: &MessageId,
        round: usize,
        cancel: &CancellationToken,
    ) -> Result<ReviewerPhaseOutput, OrchestratorError> {
        let (child, is_fresh) = match child_pool
            .get_or_connect(ChildConnectParams {
                role: ChildRole::Reviewer,
                endpoint: self.config.reviewer.clone(),
                outer_session_id: self.session_id.clone(),
                cwd: self.cwd.clone(),
                additional_directories: self.additional_directories.clone(),
                bridge: self.bridge.clone(),
                yolo_mode: self.config.yolo_mode,
                reviewer_can_run_tests: self.config.reviewer_can_run_tests,
                resume_session_id: histories.child_reviewer_session_id.clone(),
                status_msg_id: Some(msg_id.clone()),
                cancel: cancel.clone(),
            })
            .await
        {
            Ok(pair) => pair,
            Err(_) if cancel.is_cancelled() => return Ok(ReviewerPhaseOutput::cancelled()),
            Err(err) => return Err(OrchestratorError::Other(err)),
        };

        histories.child_reviewer_session_id = Some(child.child_session_id().to_string());

        let json_instructions = build_child_acp_reviewer_json_instructions();
        let prompt_text = if is_fresh {
            let sys = build_reviewer_system_prompt(
                &self.cwd,
                &self.additional_directories,
                self.config.reviewer_can_run_tests,
            );
            format!("{sys}\n\n---\n\n{round_prompt}\n\n{json_instructions}")
        } else {
            format!("{round_prompt}\n\n{json_instructions}")
        };

        let thought_msg_id = MessageId::new(format!("rev-thought-r{round}-{}", Uuid::new_v4()));
        let turn_ctx = ChildTurnContext {
            outer_session_id: self.session_id.clone(),
            bridge: self.bridge.clone(),
            msg_id: msg_id.clone(),
            thought_msg_id: thought_msg_id.clone(),
            tool_prefix: format!("r{round}-rev"),
            yolo_mode: self.config.yolo_mode,
            reviewer_can_run_tests: self.config.reviewer_can_run_tests,
            forbid_mutations: false,
            cancel: cancel.clone(),
        };

        let output = match child
            .prompt(vec![ContentBlock::from(prompt_text)], turn_ctx)
            .await
        {
            Ok(out) => out,
            Err(err) => {
                if !child.is_alive() {
                    child_pool.invalidate(ChildRole::Reviewer).await;
                }
                return Err(OrchestratorError::Other(err));
            }
        };

        if !child.is_alive() {
            child_pool.invalidate(ChildRole::Reviewer).await;
        }

        let stop = map_acp_stop_reason(output.stop_reason);
        if !matches!(stop, PhaseStop::Completed) {
            return Ok(ReviewerPhaseOutput {
                report: fallback_error_report("Reviewer phase stopped early"),
                stop_reason: stop,
            });
        }

        if let Some(report) = try_parse_review_json(&output.text) {
            histories.reviewer.push(LlmMessage::Assistant {
                text: output.text,
                thought: None,
                tool_calls: Vec::new(),
            });
            return Ok(ReviewerPhaseOutput {
                report,
                stop_reason: PhaseStop::Completed,
            });
        }

        // One concise retry if the child Reviewer omitted the fenced JSON verdict block.
        if !cancel.is_cancelled() && child.is_alive() {
            let retry_prompt = "Your previous response did not contain a valid JSON verdict block. \
Reply ONLY with a single fenced ```json block matching:\n\
```json\n\
{\n\
  \"verdict\": \"APPROVED\" | \"CHANGES_REQUESTED\",\n\
  \"summary\": \"concise review rationale\",\n\
  \"blocking_issues\": [{\"file\": \"path\", \"line\": 1, \"severity\": \"high\", \"description\": \"...\", \"suggested_fix\": \"...\"}],\n\
  \"non_blocking_notes\": [\"...\"]\n\
}\n\
```";
            let retry_ctx = ChildTurnContext {
                outer_session_id: self.session_id.clone(),
                bridge: self.bridge.clone(),
                msg_id: msg_id.clone(),
                thought_msg_id,
                tool_prefix: format!("r{round}-rev-retry"),
                yolo_mode: self.config.yolo_mode,
                reviewer_can_run_tests: self.config.reviewer_can_run_tests,
                forbid_mutations: false,
                cancel: cancel.clone(),
            };
            if let Ok(retry_out) = child
                .prompt(vec![ContentBlock::from(retry_prompt)], retry_ctx)
                .await
                && let Some(report) = try_parse_review_json(&retry_out.text)
            {
                histories.reviewer.push(LlmMessage::Assistant {
                    text: format!("{}\n\n{}", output.text, retry_out.text),
                    thought: None,
                    tool_calls: Vec::new(),
                });
                return Ok(ReviewerPhaseOutput {
                    report,
                    stop_reason: PhaseStop::Completed,
                });
            }
        }

        // Safe fallback: never falsely approve if the structured verdict could not be parsed.
        let fallback_desc = if output.text.trim().is_empty() {
            "Child Reviewer returned an empty response without a structured JSON verdict."
                .to_string()
        } else {
            format!(
                "Child Reviewer did not emit a valid JSON verdict block; treating review prose as changes requested: {}",
                output.text.chars().take(600).collect::<String>()
            )
        };
        histories.reviewer.push(LlmMessage::Assistant {
            text: output.text,
            thought: None,
            tool_calls: Vec::new(),
        });
        Ok(ReviewerPhaseOutput {
            report: ReviewReport {
                verdict: ReviewVerdict::ChangesRequested,
                blocking_issues: vec![BlockingIssue {
                    file: "review".to_string(),
                    line: None,
                    severity: "medium".to_string(),
                    description: fallback_desc,
                    suggested_fix: Some(
                        "Address the Reviewer's comments or confirm no issues remain.".to_string(),
                    ),
                }],
                non_blocking_notes: Vec::new(),
                summary: "Reviewer did not emit structured JSON; requesting confirmation/fixes."
                    .to_string(),
            },
            stop_reason: PhaseStop::Completed,
        })
    }

    /// Ask the Implementer model (with mutations strictly forbidden) to output a clean, standalone
    /// final deliverable at the bottom of the thread once the Reviewer has approved. Falls back to
    /// the last approved Implementer output verbatim if the model call fails or returns empty.
    #[allow(clippy::too_many_arguments)]
    async fn run_implementer_final_output(
        &self,
        implementer_client: Option<&dyn LlmClient>,
        child_pool: &ChildSessionPool,
        user_goal: &str,
        rounds: &[RoundRecord],
        diff: &GroundTruthDiff,
        histories: &mut ConversationHistories,
        final_msg_id: &MessageId,
        round: usize,
        round_limit: ReviewRoundLimit,
        cancel: &CancellationToken,
    ) -> PhaseStop {
        if cancel.is_cancelled() {
            return PhaseStop::Cancelled;
        }

        let final_prompt = build_implementer_final_output_prompt(user_goal, rounds, diff);
        let fallback_text = rounds
            .last()
            .map(|r| r.implementer_summary.trim())
            .unwrap_or("")
            .to_string();

        if let Some(client) = implementer_client {
            histories.implementer.push(LlmMessage::User {
                text: final_prompt,
            });
            let system_prompt = build_implementer_system_prompt(
                &self.cwd,
                &self.additional_directories,
                round,
                round_limit,
            );
            let req = LlmRequest {
                system_prompt,
                messages: histories.implementer.clone(),
                tools: Vec::new(),
                tool_choice: ToolChoice::None,
                max_tokens: None,
                temperature: None,
            };

            let resp = self
                .complete_with_streaming(client, req, final_msg_id, cancel)
                .await;

            match resp {
                Ok(r) if !r.text.trim().is_empty() => {
                    histories.implementer.push(LlmMessage::Assistant {
                        text: r.text,
                        thought: r.thought,
                        tool_calls: Vec::new(),
                    });
                    return PhaseStop::Completed;
                }
                Err(LlmError::Cancelled) => {
                    histories.implementer.pop();
                    return PhaseStop::Cancelled;
                }
                _ => {
                    // Remove the unsanswered finalization prompt and fall back to the exact
                    // Reviewer-approved Implementer output so the user always sees it at the end.
                    histories.implementer.pop();
                }
            }
        } else {
            // Child ACP Implementer: reuse live session with mutations strictly forbidden.
            if let Ok((child, _)) = child_pool
                .get_or_connect(ChildConnectParams {
                    role: ChildRole::Implementer,
                    endpoint: self.config.implementer.clone(),
                    outer_session_id: self.session_id.clone(),
                    cwd: self.cwd.clone(),
                    additional_directories: self.additional_directories.clone(),
                    bridge: self.bridge.clone(),
                    yolo_mode: self.config.yolo_mode,
                    reviewer_can_run_tests: false,
                    resume_session_id: histories.child_implementer_session_id.clone(),
                    status_msg_id: Some(final_msg_id.clone()),
                    cancel: cancel.clone(),
                })
                .await
            {
                let thought_msg_id = MessageId::new(format!("final-thought-{}", Uuid::new_v4()));
                let turn_ctx = ChildTurnContext {
                    outer_session_id: self.session_id.clone(),
                    bridge: self.bridge.clone(),
                    msg_id: final_msg_id.clone(),
                    thought_msg_id,
                    tool_prefix: "final-impl".to_string(),
                    yolo_mode: self.config.yolo_mode,
                    reviewer_can_run_tests: false,
                    forbid_mutations: true,
                    cancel: cancel.clone(),
                };
                match child
                    .prompt(vec![ContentBlock::from(final_prompt)], turn_ctx)
                    .await
                {
                    Ok(out) => {
                        let stop = map_acp_stop_reason(out.stop_reason);
                        if matches!(stop, PhaseStop::Cancelled) {
                            return PhaseStop::Cancelled;
                        }
                        if !out.text.trim().is_empty() {
                            histories.implementer.push(LlmMessage::Assistant {
                                text: out.text,
                                thought: None,
                                tool_calls: Vec::new(),
                            });
                            return PhaseStop::Completed;
                        }
                    }
                    Err(_) if cancel.is_cancelled() => return PhaseStop::Cancelled,
                    Err(_) => {}
                }
            } else if cancel.is_cancelled() {
                return PhaseStop::Cancelled;
            }
        }

        if !fallback_text.is_empty() {
            self.emit_message_chunk(final_msg_id, format!("{fallback_text}\n"))
                .await;
        }
        PhaseStop::Completed
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_implementer_phase(
        &self,
        client: &dyn LlmClient,
        history: &mut Vec<LlmMessage>,
        executor: &ToolExecutor,
        msg_id: &MessageId,
        system_prompt: String,
        cancel: &CancellationToken,
    ) -> Result<ImplementerPhaseOutput, OrchestratorError> {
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
                temperature: None,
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

    async fn emit_plan(&self, stage: &PlanStage, round_limit: ReviewRoundLimit) {
        use PlanEntryPriority::{High, Low, Medium};
        use PlanEntryStatus::{Completed, InProgress, Pending};

        let entries = match stage {
            PlanStage::DirectRunning => vec![PlanEntry::new(
                format!(
                    "Respond directly ({})",
                    self.config.implementer.display_label()
                ),
                High,
                InProgress,
            )],
            PlanStage::DirectDone => vec![PlanEntry::new(
                format!(
                    "Respond directly ({})",
                    self.config.implementer.display_label()
                ),
                High,
                Completed,
            )],
            PlanStage::Implement(r) => {
                let lbl = round_limit.format_round_label(*r);
                vec![
                    PlanEntry::new(
                        format!("Implement changes ({lbl} - {})", self.config.implementer.model),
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
                ]
            }
            PlanStage::Review(r) => {
                let lbl = round_limit.format_round_label(*r);
                vec![
                    PlanEntry::new(
                        format!("Implement changes ({lbl} - {})", self.config.implementer.model),
                        High,
                        Completed,
                    ),
                    PlanEntry::new(
                        format!("Review implementation ({lbl} - {})", self.config.reviewer.model),
                        High,
                        InProgress,
                    ),
                    PlanEntry::new("Revise from review feedback if needed", Medium, Pending),
                    PlanEntry::new("Finalize and summarize results", Low, Pending),
                ]
            }
            PlanStage::Revise(r) => {
                let lbl = round_limit.format_round_label(*r);
                vec![
                    PlanEntry::new(
                        format!("Initial implementation ({})", self.config.implementer.model),
                        High,
                        Completed,
                    ),
                    PlanEntry::new(
                        format!("Review implementation ({lbl} - {})", self.config.reviewer.model),
                        High,
                        Pending,
                    ),
                    PlanEntry::new(
                        format!(
                            "Revise from review feedback ({lbl} - {})",
                            self.config.implementer.model
                        ),
                        Medium,
                        InProgress,
                    ),
                    PlanEntry::new("Finalize and summarize results", Low, Pending),
                ]
            }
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
                "pingpong-loop",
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

fn build_direct_implementer_system_prompt(cwd: &Path, additional_roots: &[PathBuf]) -> String {
    let roots_desc = format_workspace_roots(cwd, additional_roots);
    format!(
        "You are a helpful coding assistant answering the user directly (the Ping-Pong review loop is disabled for this turn).\n\
{roots_desc}\n\n\
Your responsibilities:\n\
1. Answer questions clearly and concisely, inspecting workspace files with your tools only as needed.\n\
2. If the user asks for quick code edits or commands, apply them cleanly and report what changed.\n\
3. Give a direct, self-contained final answer in this turn."
    )
}

fn build_implementer_system_prompt(
    cwd: &Path,
    additional_roots: &[PathBuf],
    round: usize,
    round_limit: ReviewRoundLimit,
) -> String {
    let roots_desc = format_workspace_roots(cwd, additional_roots);
    let round_desc = match round_limit {
        ReviewRoundLimit::Finite(max) => format!("{round} of {}", max.max(1)),
        ReviewRoundLimit::Unlimited => format!("{round} (no round limit — runs until Reviewer approves or user stops)"),
        ReviewRoundLimit::Continuous => format!("{round} (continuous mode — keeps iterating until user stops)"),
    };
    format!(
        "You are the Implementer model inside a deterministic dual-model coding agent.\n\
{roots_desc}\n\
Current review round: {round_desc}.\n\n\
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
    round_limit: ReviewRoundLimit,
    user_goal: &str,
    diff: &GroundTruthDiff,
    implementer_text: &str,
    command_records: &[CommandExecutionRecord],
    prior_rounds: &[RoundRecord],
) -> String {
    let heading = match round_limit {
        ReviewRoundLimit::Finite(max) => format!("Review Round {round} of {}", max.max(1)),
        ReviewRoundLimit::Unlimited => format!("Review Round {round} (Unlimited)"),
        ReviewRoundLimit::Continuous => format!("Review Round {round} (Continuous)"),
    };
    let mut out = format!(
        "## {heading}\n\n\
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

fn build_continuous_followup_message(round: usize, report: &ReviewReport) -> String {
    let mut out = format!(
        "Round {round} was APPROVED by the Reviewer ({}), and Continuous ping-pong mode is active.\n\n",
        report.summary.trim()
    );
    if !report.non_blocking_notes.is_empty() {
        out.push_str("Non-blocking notes from the Reviewer you may address next:\n");
        for (idx, note) in report.non_blocking_notes.iter().enumerate() {
            out.push_str(&format!("{}. {note}\n", idx + 1));
        }
        out.push('\n');
    }
    out.push_str(
        "Continue advancing or hardening the work for the original task (address non-blocking notes, check for deeper edge cases, add tests, or move to the next sub-task), verify your changes, and summarize your next iteration.",
    );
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

fn format_final_approved_header(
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
        "\n\n---\n### Final Approved Output\n\n\
> **Approved** after {total_rounds} round{} · **Implementer:** `{impl_model}` · **Reviewer:** `{rev_model}` · **Issues resolved:** {caught_and_fixed}\n",
        if total_rounds == 1 { "" } else { "s" }
    );

    if !diff.changed_files.is_empty() {
        out.push_str("> **Modified files:** ");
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
        let signoff = last.review.summary.trim();
        if !signoff.is_empty() {
            out.push_str(&format!("> **Reviewer sign-off:** {signoff}\n"));
        }
    }

    out.push('\n');
    out
}

fn build_implementer_final_output_prompt(
    user_goal: &str,
    rounds: &[RoundRecord],
    diff: &GroundTruthDiff,
) -> String {
    let total_rounds = rounds.len();
    let mut out = format!(
        "The Reviewer has APPROVED your work after {total_rounds} round{}.\n",
        if total_rounds == 1 { "" } else { "s" }
    );

    if let Some(last) = rounds.last() {
        let summary = last.review.summary.trim();
        if !summary.is_empty() {
            out.push_str(&format!("Reviewer sign-off: {summary}\n"));
        }
        if !last.review.non_blocking_notes.is_empty() {
            out.push_str("Reviewer non-blocking notes:\n");
            for note in &last.review.non_blocking_notes {
                out.push_str(&format!("- {note}\n"));
            }
        }
    }

    if !diff.changed_files.is_empty() {
        out.push_str(&format!(
            "Workspace files modified across the task: {}\n",
            diff.changed_files.join(", ")
        ));
    }

    out.push_str(&format!(
        "\nOriginal user request:\n{user_goal}\n\n\
Now write the FINAL, clean, standalone output directly for the user at the bottom of the thread so \
they can rely on this single message without scrolling back through earlier review rounds.\n\n\
Strict rules:\n\
- Do NOT call any tools, run commands, or modify any files.\n\
- Do NOT include review-round meta-chatter (avoid phrases like 'Updated to address Round 2 comments' or references to earlier rejected drafts).\n\
- Stay strictly faithful to what the Reviewer just approved — do not introduce new unreviewed changes or claims.\n\
- If the task was an audit, code review, analysis, design proposal, or written deliverable (no workspace file edits): output the COMPLETE, clean, final agreed version in full.\n\
- If the task involved workspace code changes: output a clear, self-contained final summary of the agreed changes, key modified files, verification performed, and any caveats."
    ));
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

fn map_acp_stop_reason(reason: StopReason) -> PhaseStop {
    match reason {
        StopReason::EndTurn => PhaseStop::Completed,
        StopReason::Cancelled => PhaseStop::Cancelled,
        StopReason::MaxTokens => PhaseStop::MaxTokens,
        StopReason::MaxTurnRequests => PhaseStop::MaxToolSteps,
        StopReason::Refusal => PhaseStop::Refusal,
        _ => PhaseStop::Completed,
    }
}

fn summarize_prior_history(messages: &[LlmMessage], skip_trailing: usize) -> String {
    let take_len = messages.len().saturating_sub(skip_trailing);
    if take_len == 0 {
        return String::new();
    }
    let start = take_len.saturating_sub(6);
    let mut out = String::new();
    for msg in &messages[start..take_len] {
        match msg {
            LlmMessage::User { text } => {
                let snippet: String = text.chars().take(600).collect();
                out.push_str(&format!("- User/Feedback: {snippet}\n"));
            }
            LlmMessage::Assistant { text, .. } if !text.trim().is_empty() => {
                let snippet: String = text.chars().take(600).collect();
                out.push_str(&format!("- Previous summary: {snippet}\n"));
            }
            _ => {}
        }
    }
    out
}

fn build_child_acp_reviewer_json_instructions() -> &'static str {
    "IMPORTANT — REQUIRED STRUCTURED VERDICT OUTPUT:\n\
You are acting as the strictly read-only Reviewer in an automated dual-model review loop. \
Do NOT edit, write, or create files. Inspect the diff and repository as needed, then end your \
response with a fenced ```json block matching this exact schema:\n\
```json\n\
{\n\
  \"verdict\": \"APPROVED\" or \"CHANGES_REQUESTED\",\n\
  \"summary\": \"concise review rationale\",\n\
  \"blocking_issues\": [\n\
    {\n\
      \"file\": \"relative/path/to/file\",\n\
      \"line\": 42,\n\
      \"severity\": \"high\",\n\
      \"description\": \"concrete defect or unmet requirement\",\n\
      \"suggested_fix\": \"actionable fix\"\n\
    }\n\
  ],\n\
  \"non_blocking_notes\": [\"optional suggestion that should not block approval\"]\n\
}\n\
```\n\
Use \"APPROVED\" with an empty \"blocking_issues\" array ONLY when all requirements are met and \
there are no correctness, security, or edge-case bugs."
}

fn try_parse_review_json(raw: &str) -> Option<ReviewReport> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(parsed) = serde_json::from_str::<ReviewReport>(trimmed) {
        return Some(parsed);
    }

    // Scan fenced code blocks from LAST to FIRST so prose containing braces doesn't interfere.
    let mut fenced_blocks: Vec<&str> = Vec::new();
    let mut search_pos = 0usize;
    while let Some(open_rel) = trimmed[search_pos..].find("```") {
        let open = search_pos + open_rel;
        let after_ticks = open + 3;
        let body_start = match trimmed[after_ticks..].find('\n') {
            Some(nl) => after_ticks + nl + 1,
            None => break,
        };
        let Some(close_rel) = trimmed[body_start..].find("```") else {
            break;
        };
        let body_end = body_start + close_rel;
        fenced_blocks.push(trimmed[body_start..body_end].trim());
        search_pos = body_end + 3;
    }
    for block in fenced_blocks.into_iter().rev() {
        if let Ok(parsed) = serde_json::from_str::<ReviewReport>(block) {
            return Some(parsed);
        }
    }

    // Fallback: scan balanced `{ ... }` objects from last to first.
    let bytes = trimmed.as_bytes();
    let mut end_idx = bytes.len();
    while let Some(close) = trimmed[..end_idx].rfind('}') {
        let mut depth = 0i32;
        let mut in_string = false;
        let mut i = close;
        loop {
            let b = bytes[i];
            if b == b'"' {
                // Count preceding backslashes to distinguish escaped quotes.
                let mut bs = 0usize;
                let mut k = i;
                while k > 0 && bytes[k - 1] == b'\\' {
                    bs += 1;
                    k -= 1;
                }
                if bs.is_multiple_of(2) {
                    in_string = !in_string;
                }
            } else if !in_string {
                if b == b'}' {
                    depth += 1;
                } else if b == b'{' {
                    depth -= 1;
                    if depth == 0 {
                        if let Ok(parsed) = serde_json::from_str::<ReviewReport>(&trimmed[i..=close])
                        {
                            return Some(parsed);
                        }
                        break;
                    }
                }
            }
            if i == 0 {
                break;
            }
            i -= 1;
        }
        end_idx = close;
    }

    None
}
