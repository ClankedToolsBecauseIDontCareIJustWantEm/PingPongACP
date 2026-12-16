use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use agent_client_protocol::Error;
use agent_client_protocol::v1::schema::{
    ClientCapabilities, ContentBlock, CreateTerminalRequest, CreateTerminalResponse,
    FileSystemCapabilities, KillTerminalRequest, KillTerminalResponse, ReadTextFileRequest,
    ReadTextFileResponse, ReleaseTerminalRequest, ReleaseTerminalResponse,
    RequestPermissionOutcome, RequestPermissionRequest, RequestPermissionResponse,
    SelectedPermissionOutcome, SessionId, SessionUpdate, StopReason, TerminalExitStatus,
    TerminalId, TerminalOutputRequest, TerminalOutputResponse, ToolCallContent, ToolCallStatus,
    WaitForTerminalExitRequest, WaitForTerminalExitResponse, WriteTextFileRequest,
    WriteTextFileResponse,
};
use async_trait::async_trait;
use pingpong_acp::acp_bridge::AcpClientBridge;
use pingpong_acp::config::{AgentConfig, ModelEndpointConfig, ProviderKind, ReviewRoundLimit};
use pingpong_acp::llm::{
    LlmClient, LlmClientFactory, LlmError, LlmMessage, LlmRequest, LlmResponse, LlmStopReason,
    LlmStreamEvent, ToolCallRequest, ToolChoice,
};
use pingpong_acp::orchestrator::{ConversationHistories, DualModelOrchestrator, ReviewVerdict};
use pingpong_acp::tools::{PermissionPolicy, resolve_workspace_path, resolve_workspace_path_with_roots};
use serde_json::json;
use tempfile::TempDir;
use tokio::sync::{Mutex, Notify, mpsc};
use tokio_util::sync::CancellationToken;

#[derive(Clone)]
enum ScriptAction {
    Respond(LlmResponse),
    WaitUntilCancelled,
}

struct ScriptedClient {
    actions: Mutex<VecDeque<ScriptAction>>,
    seen_requests: Arc<Mutex<Vec<LlmRequest>>>,
    started_notify: Option<Arc<Notify>>,
}

impl ScriptedClient {
    fn new(actions: Vec<ScriptAction>) -> (Arc<Self>, Arc<Mutex<Vec<LlmRequest>>>) {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let client = Arc::new(Self {
            actions: Mutex::new(actions.into()),
            seen_requests: seen.clone(),
            started_notify: None,
        });
        (client, seen)
    }

    fn with_notify(
        actions: Vec<ScriptAction>,
        notify: Arc<Notify>,
    ) -> (Arc<Self>, Arc<Mutex<Vec<LlmRequest>>>) {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let client = Arc::new(Self {
            actions: Mutex::new(actions.into()),
            seen_requests: seen.clone(),
            started_notify: Some(notify),
        });
        (client, seen)
    }
}

#[async_trait]
impl LlmClient for ScriptedClient {
    async fn complete(
        &self,
        request: LlmRequest,
        cancel: &CancellationToken,
        stream_tx: Option<mpsc::UnboundedSender<LlmStreamEvent>>,
    ) -> Result<LlmResponse, LlmError> {
        let is_final_synthesis = request.tools.is_empty()
            && request.tool_choice == ToolChoice::None
            && request.messages.last().is_some_and(|m| match m {
                LlmMessage::User { text } => {
                    text.contains("Now write the FINAL, clean, standalone output")
                }
                _ => false,
            });
        self.seen_requests.lock().await.push(request);
        if let Some(notify) = &self.started_notify {
            notify.notify_one();
        }
        let action = match self.actions.lock().await.pop_front() {
            Some(a) => a,
            None if is_final_synthesis => {
                ScriptAction::Respond(LlmResponse {
                    text: "Final synthesized output from scripted implementer.".to_string(),
                    thought: None,
                    tool_calls: Vec::new(),
                    stop_reason: LlmStopReason::EndTurn,
                })
            }
            None => panic!("scripted client ran out of responses"),
        };

        match action {
            ScriptAction::WaitUntilCancelled => {
                cancel.cancelled().await;
                Err(LlmError::Cancelled)
            }
            ScriptAction::Respond(resp) => {
                if cancel.is_cancelled() {
                    return Err(LlmError::Cancelled);
                }
                if let Some(tx) = stream_tx {
                    if let Some(th) = &resp.thought {
                        let _ = tx.send(LlmStreamEvent::ThoughtDelta(th.clone()));
                    }
                    if !resp.text.is_empty() {
                        let _ = tx.send(LlmStreamEvent::TextDelta(resp.text.clone()));
                    }
                }
                Ok(resp)
            }
        }
    }
}

struct DualMockFactory {
    implementer_model: String,
    implementer: Arc<dyn LlmClient>,
    reviewer: Arc<dyn LlmClient>,
}

impl LlmClientFactory for DualMockFactory {
    fn create(&self, endpoint: &ModelEndpointConfig) -> Result<Arc<dyn LlmClient>, LlmError> {
        if endpoint.model == self.implementer_model {
            Ok(self.implementer.clone())
        } else {
            Ok(self.reviewer.clone())
        }
    }
}

struct MockAcpBridge {
    caps: ClientCapabilities,
    permission_answers: Mutex<VecDeque<String>>,
    updates: Mutex<Vec<SessionUpdate>>,
    permission_requests: Mutex<Vec<RequestPermissionRequest>>,
    fs_reads: Mutex<Vec<PathBuf>>,
    fs_writes: Mutex<Vec<(PathBuf, String)>>,
    terminals_created: Mutex<Vec<String>>,
    virtual_fs: Mutex<HashMap<PathBuf, String>>,
}

impl MockAcpBridge {
    fn new(caps: ClientCapabilities, permission_answers: Vec<&str>) -> Arc<Self> {
        Arc::new(Self {
            caps,
            permission_answers: Mutex::new(
                permission_answers.into_iter().map(ToString::to_string).collect(),
            ),
            updates: Mutex::new(Vec::new()),
            permission_requests: Mutex::new(Vec::new()),
            fs_reads: Mutex::new(Vec::new()),
            fs_writes: Mutex::new(Vec::new()),
            terminals_created: Mutex::new(Vec::new()),
            virtual_fs: Mutex::new(HashMap::new()),
        })
    }

    async fn updates(&self) -> Vec<SessionUpdate> {
        self.updates.lock().await.clone()
    }

    async fn full_message_text(&self) -> String {
        let updates = self.updates.lock().await;
        let mut out = String::new();
        for u in updates.iter() {
            if let SessionUpdate::AgentMessageChunk(chunk) = u
                && let ContentBlock::Text(t) = &chunk.content
            {
                out.push_str(&t.text);
            }
        }
        out
    }
}

#[async_trait]
impl AcpClientBridge for MockAcpBridge {
    fn client_capabilities(&self) -> ClientCapabilities {
        self.caps.clone()
    }

    async fn send_update(
        &self,
        _session_id: &SessionId,
        update: SessionUpdate,
    ) -> Result<(), Error> {
        self.updates.lock().await.push(update);
        Ok(())
    }

    async fn request_permission(
        &self,
        request: RequestPermissionRequest,
        cancel: &CancellationToken,
    ) -> Result<RequestPermissionResponse, Error> {
        if cancel.is_cancelled() {
            return Ok(RequestPermissionResponse::new(
                RequestPermissionOutcome::Cancelled,
            ));
        }
        self.permission_requests.lock().await.push(request);
        let choice = self
            .permission_answers
            .lock()
            .await
            .pop_front()
            .unwrap_or_else(|| "allow_once".to_string());
        Ok(RequestPermissionResponse::new(
            RequestPermissionOutcome::Selected(SelectedPermissionOutcome::new(choice)),
        ))
    }

    async fn read_text_file(
        &self,
        request: ReadTextFileRequest,
        _cancel: &CancellationToken,
    ) -> Result<ReadTextFileResponse, Error> {
        self.fs_reads.lock().await.push(request.path.clone());
        if let Some(v) = self.virtual_fs.lock().await.get(&request.path) {
            return Ok(ReadTextFileResponse::new(v.clone()));
        }
        let text = std::fs::read_to_string(&request.path)
            .map_err(|e| Error::internal_error().data(e.to_string()))?;
        Ok(ReadTextFileResponse::new(text))
    }

    async fn write_text_file(
        &self,
        request: WriteTextFileRequest,
        _cancel: &CancellationToken,
    ) -> Result<WriteTextFileResponse, Error> {
        self.fs_writes
            .lock()
            .await
            .push((request.path.clone(), request.content.clone()));
        self.virtual_fs
            .lock()
            .await
            .insert(request.path.clone(), request.content.clone());
        if let Some(parent) = request.path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        std::fs::write(&request.path, &request.content)
            .map_err(|e| Error::internal_error().data(e.to_string()))?;
        Ok(WriteTextFileResponse::new())
    }

    async fn create_terminal(
        &self,
        request: CreateTerminalRequest,
        _cancel: &CancellationToken,
    ) -> Result<CreateTerminalResponse, Error> {
        self.terminals_created
            .lock()
            .await
            .push(format!("{} {}", request.command, request.args.join(" ")));
        Ok(CreateTerminalResponse::new(TerminalId::new("term-mock-1")))
    }

    async fn terminal_output(
        &self,
        _request: TerminalOutputRequest,
        _cancel: &CancellationToken,
    ) -> Result<TerminalOutputResponse, Error> {
        Ok(
            TerminalOutputResponse::new("test result: ok. 3 passed", false)
                .exit_status(TerminalExitStatus::new().exit_code(0)),
        )
    }

    async fn wait_for_terminal_exit(
        &self,
        _request: WaitForTerminalExitRequest,
        _cancel: &CancellationToken,
    ) -> Result<WaitForTerminalExitResponse, Error> {
        Ok(WaitForTerminalExitResponse::new(
            TerminalExitStatus::new().exit_code(0),
        ))
    }

    async fn kill_terminal(
        &self,
        _request: KillTerminalRequest,
    ) -> Result<KillTerminalResponse, Error> {
        Ok(KillTerminalResponse::new())
    }

    async fn release_terminal(
        &self,
        _request: ReleaseTerminalRequest,
    ) -> Result<ReleaseTerminalResponse, Error> {
        Ok(ReleaseTerminalResponse::new())
    }
}

fn test_config(max_rounds: usize) -> AgentConfig {
    let mut cfg = AgentConfig::default();
    cfg.implementer.model = "gemini-4-neon".to_string();
    cfg.implementer.provider = ProviderKind::Mock;
    cfg.reviewer.model = "gpt-6.3-astra".to_string();
    cfg.reviewer.provider = ProviderKind::Mock;
    cfg.max_review_rounds = ReviewRoundLimit::Finite(max_rounds);
    cfg
}

fn tool_call(id: &str, name: &str, arguments: serde_json::Value) -> ToolCallRequest {
    ToolCallRequest {
        id: id.to_string(),
        name: name.to_string(),
        arguments,
        thought_signature: None,
    }
}

fn respond_text(text: &str) -> ScriptAction {
    ScriptAction::Respond(LlmResponse {
        text: text.to_string(),
        thought: Some("thinking...".to_string()),
        tool_calls: vec![],
        stop_reason: LlmStopReason::EndTurn,
    })
}

fn respond_tools(calls: Vec<ToolCallRequest>) -> ScriptAction {
    ScriptAction::Respond(LlmResponse {
        text: String::new(),
        thought: None,
        tool_calls: calls,
        stop_reason: LlmStopReason::ToolUse,
    })
}

#[tokio::test]
async fn scenario_1_immediate_approval_round_1() {
    let dir = TempDir::new().unwrap();
    let bridge = MockAcpBridge::new(ClientCapabilities::new(), vec!["allow_once"]);

    let (impl_client, _impl_reqs) = ScriptedClient::new(vec![
        respond_tools(vec![tool_call(
            "c1",
            "write_file",
            json!({ "path": "hello.rs", "content": "pub fn add(a: i32, b: i32) -> i32 { a + b }\n" }),
        )]),
        respond_text("Implemented `add` in `hello.rs`."),
    ]);

    let (rev_client, rev_reqs) = ScriptedClient::new(vec![
        respond_tools(vec![tool_call(
            "r1",
            "read_file",
            json!({ "path": "hello.rs" }),
        )]),
        respond_tools(vec![tool_call(
            "r2",
            "submit_review",
            json!({
                "verdict": "APPROVED",
                "blocking_issues": [],
                "non_blocking_notes": ["Clean and minimal."],
                "summary": "Looks solid and matches the requirement."
            }),
        )]),
    ]);

    let factory = Arc::new(DualMockFactory {
        implementer_model: "gemini-4-neon".to_string(),
        implementer: impl_client,
        reviewer: rev_client,
    });

    let orch = DualModelOrchestrator::new(
        SessionId::new("sess-1"),
        dir.path().to_path_buf(),
        test_config(4),
        bridge.clone(),
        Arc::new(Mutex::new(PermissionPolicy::default())),
        factory,
    );

    let mut histories = ConversationHistories::default();
    let cancel = CancellationToken::new();
    let outcome = orch
        .run_turn(
            &[ContentBlock::from("Add an `add(a, b)` helper in hello.rs")],
            &mut histories,
            &cancel,
        )
        .await
        .unwrap();

    assert_eq!(outcome.stop_reason, StopReason::EndTurn);
    assert_eq!(outcome.rounds_completed, 1);
    assert_eq!(outcome.final_verdict, Some(ReviewVerdict::Approved));
    assert!(!outcome.max_rounds_reached);

    // Verify file actually written
    let disk = std::fs::read_to_string(dir.path().join("hello.rs")).unwrap();
    assert!(disk.contains("pub fn add"));

    // Verify Reviewer received ground-truth diff containing hello.rs
    let rev_requests = rev_reqs.lock().await;
    let first_rev_prompt = format!("{:?}", rev_requests[0].messages);
    assert!(first_rev_prompt.contains("hello.rs"));
    assert!(first_rev_prompt.contains("+pub fn add"));

    // Verify Diff tool call, Plan updates, and role headers were streamed
    let updates = bridge.updates().await;
    assert!(updates.iter().any(|u| matches!(u, SessionUpdate::Plan(_))));
    assert!(updates.iter().any(|u| match u {
        SessionUpdate::ToolCall(tc) => tc
            .content
            .iter()
            .any(|c| matches!(c, ToolCallContent::Diff(_))),
        _ => false,
    }));
    let transcript = bridge.full_message_text().await;
    assert!(transcript.contains("[Round 1/4 - Implementer: gemini-4-neon]"));
    assert!(transcript.contains("[Round 1/4 - Reviewer: gpt-6.3-astra]"));
    assert!(transcript.contains("APPROVED"));
}

#[tokio::test]
async fn scenario_2_changes_requested_then_approved_round_2() {
    let dir = TempDir::new().unwrap();
    let bridge = MockAcpBridge::new(ClientCapabilities::new(), vec!["allow_always"]);

    let (impl_client, impl_reqs) = ScriptedClient::new(vec![
        // Round 1: write buggy division without zero check
        respond_tools(vec![tool_call(
            "c1",
            "write_file",
            json!({ "path": "math.rs", "content": "pub fn div(a: i32, b: i32) -> i32 { a / b }\n" }),
        )]),
        respond_text("Added `div` in `math.rs`."),
        // Round 2: fix division by returning Option<i32>
        respond_tools(vec![tool_call(
            "c2",
            "edit_file",
            json!({
                "path": "math.rs",
                "old_text": "pub fn div(a: i32, b: i32) -> i32 { a / b }",
                "new_text": "pub fn div(a: i32, b: i32) -> Option<i32> { if b == 0 { None } else { Some(a / b) } }"
            }),
        )]),
        respond_text("Fixed division by zero by returning `Option<i32>`."),
    ]);

    let (rev_client, _rev_reqs) = ScriptedClient::new(vec![
        // Round 1: request changes
        respond_tools(vec![tool_call(
            "r1",
            "submit_review",
            json!({
                "verdict": "CHANGES_REQUESTED",
                "blocking_issues": [{
                    "file": "math.rs",
                    "line": 1,
                    "severity": "critical",
                    "description": "Panics on division by zero when b == 0.",
                    "suggested_fix": "Return Option<i32> and check b == 0."
                }],
                "non_blocking_notes": [],
                "summary": "Division by zero bug must be fixed."
            }),
        )]),
        // Round 2: approve
        respond_tools(vec![tool_call(
            "r2",
            "submit_review",
            json!({
                "verdict": "APPROVED",
                "blocking_issues": [],
                "non_blocking_notes": [],
                "summary": "Zero divisor is now safely handled."
            }),
        )]),
    ]);

    let factory = Arc::new(DualMockFactory {
        implementer_model: "gemini-4-neon".to_string(),
        implementer: impl_client,
        reviewer: rev_client,
    });

    let orch = DualModelOrchestrator::new(
        SessionId::new("sess-2"),
        dir.path().to_path_buf(),
        test_config(4),
        bridge.clone(),
        Arc::new(Mutex::new(PermissionPolicy::default())),
        factory,
    );

    let mut histories = ConversationHistories::default();
    let cancel = CancellationToken::new();
    let outcome = orch
        .run_turn(
            &[ContentBlock::from("Implement safe integer division in math.rs")],
            &mut histories,
            &cancel,
        )
        .await
        .unwrap();

    assert_eq!(outcome.stop_reason, StopReason::EndTurn);
    assert_eq!(outcome.rounds_completed, 2);
    assert_eq!(outcome.final_verdict, Some(ReviewVerdict::Approved));
    assert!(!outcome.max_rounds_reached);

    // Because user selected `allow_always` on round 1, round 2 `edit_file` should NOT re-prompt!
    assert_eq!(bridge.permission_requests.lock().await.len(), 1);

    // Verify Implementer received Reviewer's blocking issue on round 2
    let impl_requests = impl_reqs.lock().await;
    let round2_msgs = format!("{:?}", impl_requests[2].messages);
    assert!(round2_msgs.contains("Panics on division by zero"));

    let disk = std::fs::read_to_string(dir.path().join("math.rs")).unwrap();
    assert!(disk.contains("Option<i32>"));

    let transcript = bridge.full_message_text().await;
    assert!(transcript.contains("Issues resolved:** 1"));
}

#[tokio::test]
async fn scenario_3_implementer_pushback_resolved_round_3() {
    let dir = TempDir::new().unwrap();
    std::fs::write(dir.path().join("spec.txt"), "API MUST return u64.\n").unwrap();
    let bridge = MockAcpBridge::new(ClientCapabilities::new(), vec!["allow_always"]);

    let (impl_client, _) = ScriptedClient::new(vec![
        // Round 1
        respond_tools(vec![tool_call(
            "c1",
            "write_file",
            json!({ "path": "api.rs", "content": "pub fn count() -> u64 { 42 }\n" }),
        )]),
        respond_text("Implemented `count() -> u64` per `spec.txt`."),
        // Round 2: pushback citing spec.txt
        respond_text("Pushback: `spec.txt` line 1 mandates `u64`, not `usize`. Please inspect `spec.txt`."),
        // Round 3: add doc comment clarifying spec constraint
        respond_tools(vec![tool_call(
            "c3",
            "edit_file",
            json!({
                "path": "api.rs",
                "old_text": "pub fn count() -> u64 { 42 }",
                "new_text": "/// Returns count as u64 per spec.txt.\npub fn count() -> u64 { 42 }"
            }),
        )]),
        respond_text("Kept `u64` per `spec.txt` and added a doc comment explaining why."),
    ]);

    let (rev_client, _) = ScriptedClient::new(vec![
        // Round 1: reviewer questions u64
        respond_tools(vec![tool_call(
            "r1",
            "submit_review",
            json!({
                "verdict": "CHANGES_REQUESTED",
                "blocking_issues": [{
                    "file": "api.rs",
                    "line": 1,
                    "severity": "medium",
                    "description": "Use usize instead of u64 for count()."
                }],
                "non_blocking_notes": [],
                "summary": "Return type should be usize."
            }),
        )]),
        // Round 2: reviewer verifies spec.txt and asks for doc comment
        respond_tools(vec![tool_call(
            "r2a",
            "read_file",
            json!({ "path": "spec.txt" }),
        )]),
        respond_tools(vec![tool_call(
            "r2b",
            "submit_review",
            json!({
                "verdict": "CHANGES_REQUESTED",
                "blocking_issues": [{
                    "file": "api.rs",
                    "line": 1,
                    "severity": "low",
                    "description": "Verified spec.txt requires u64; add a brief doc comment referencing spec.txt."
                }],
                "non_blocking_notes": [],
                "summary": "Accepting u64 pushback; please document the spec constraint."
            }),
        )]),
        // Round 3: approve
        respond_tools(vec![tool_call(
            "r3",
            "submit_review",
            json!({
                "verdict": "APPROVED",
                "blocking_issues": [],
                "non_blocking_notes": [],
                "summary": "Pushback resolved and documented."
            }),
        )]),
    ]);

    let factory = Arc::new(DualMockFactory {
        implementer_model: "gemini-4-neon".to_string(),
        implementer: impl_client,
        reviewer: rev_client,
    });

    let orch = DualModelOrchestrator::new(
        SessionId::new("sess-3"),
        dir.path().to_path_buf(),
        test_config(4),
        bridge.clone(),
        Arc::new(Mutex::new(PermissionPolicy::default())),
        factory,
    );

    let mut histories = ConversationHistories::default();
    let cancel = CancellationToken::new();
    let outcome = orch
        .run_turn(
            &[ContentBlock::from("Implement count() in api.rs following spec.txt")],
            &mut histories,
            &cancel,
        )
        .await
        .unwrap();

    assert_eq!(outcome.stop_reason, StopReason::EndTurn);
    assert_eq!(outcome.rounds_completed, 3);
    assert_eq!(outcome.final_verdict, Some(ReviewVerdict::Approved));
    assert!(!outcome.max_rounds_reached);
}

#[tokio::test]
async fn scenario_4_max_rounds_cap_reached() {
    let dir = TempDir::new().unwrap();
    let bridge = MockAcpBridge::new(ClientCapabilities::new(), vec![]);

    let (impl_client, _) = ScriptedClient::new(vec![
        respond_text("Proposal round 1: Use SQLite."),
        respond_text("Proposal round 2: Still recommend SQLite for zero-ops local storage."),
    ]);

    let (rev_client, _) = ScriptedClient::new(vec![
        respond_tools(vec![tool_call(
            "r1",
            "submit_review",
            json!({
                "verdict": "CHANGES_REQUESTED",
                "blocking_issues": [{
                    "file": "proposal",
                    "severity": "high",
                    "description": "Use Postgres instead of SQLite."
                }],
                "non_blocking_notes": [],
                "summary": "Disagree on storage engine."
            }),
        )]),
        respond_tools(vec![tool_call(
            "r2",
            "submit_review",
            json!({
                "verdict": "CHANGES_REQUESTED",
                "blocking_issues": [{
                    "file": "proposal",
                    "severity": "high",
                    "description": "Still require Postgres for concurrent writes."
                }],
                "non_blocking_notes": [],
                "summary": "Unresolved storage engine disagreement."
            }),
        )]),
    ]);

    let factory = Arc::new(DualMockFactory {
        implementer_model: "gemini-4-neon".to_string(),
        implementer: impl_client,
        reviewer: rev_client,
    });

    let orch = DualModelOrchestrator::new(
        SessionId::new("sess-4"),
        dir.path().to_path_buf(),
        test_config(2),
        bridge.clone(),
        Arc::new(Mutex::new(PermissionPolicy::default())),
        factory,
    );

    let mut histories = ConversationHistories::default();
    let cancel = CancellationToken::new();
    let outcome = orch
        .run_turn(
            &[ContentBlock::from("Propose a database architecture")],
            &mut histories,
            &cancel,
        )
        .await
        .unwrap();

    assert_eq!(outcome.stop_reason, StopReason::EndTurn);
    assert_eq!(outcome.rounds_completed, 2);
    assert!(outcome.max_rounds_reached);
    assert_eq!(outcome.final_verdict, Some(ReviewVerdict::ChangesRequested));

    let transcript = bridge.full_message_text().await;
    assert!(transcript.contains("Max Review Rounds Reached: 2/2"));
    assert!(transcript.contains("Remaining Reviewer Blocking Issues"));
    assert!(transcript.contains("Still require Postgres"));
}

#[tokio::test]
async fn scenario_5_user_permission_rejection_informs_model() {
    let dir = TempDir::new().unwrap();
    let bridge = MockAcpBridge::new(ClientCapabilities::new(), vec!["reject_once"]);

    let (impl_client, impl_reqs) = ScriptedClient::new(vec![
        respond_tools(vec![tool_call(
            "c1",
            "write_file",
            json!({ "path": "secret.txt", "content": "do not write" }),
        )]),
        respond_text("Understood — write was rejected by the user. Providing a read-only patch suggestion instead."),
    ]);

    let (rev_client, _) = ScriptedClient::new(vec![respond_tools(vec![tool_call(
        "r1",
        "submit_review",
        json!({
            "verdict": "APPROVED",
            "blocking_issues": [],
            "non_blocking_notes": ["User declined file modification; proposal is accurate."],
            "summary": "Approved read-only fallback response."
        }),
    )])]);

    let factory = Arc::new(DualMockFactory {
        implementer_model: "gemini-4-neon".to_string(),
        implementer: impl_client,
        reviewer: rev_client,
    });

    let orch = DualModelOrchestrator::new(
        SessionId::new("sess-5"),
        dir.path().to_path_buf(),
        test_config(3),
        bridge.clone(),
        Arc::new(Mutex::new(PermissionPolicy::default())),
        factory,
    );

    let mut histories = ConversationHistories::default();
    let cancel = CancellationToken::new();
    let outcome = orch
        .run_turn(
            &[ContentBlock::from("Write secret.txt")],
            &mut histories,
            &cancel,
        )
        .await
        .unwrap();

    assert_eq!(outcome.stop_reason, StopReason::EndTurn);
    // File MUST NOT exist on disk!
    assert!(!dir.path().join("secret.txt").exists());

    // Tool call MUST be marked Failed!
    let updates = bridge.updates().await;
    assert!(updates.iter().any(|u| match u {
        SessionUpdate::ToolCallUpdate(upd) => upd.fields.status == Some(ToolCallStatus::Failed),
        _ => false,
    }));

    // Model MUST have received the rejection message in tool result!
    let reqs = impl_reqs.lock().await;
    let second_call_msgs = format!("{:?}", reqs[1].messages);
    assert!(second_call_msgs.contains("User rejected permission"));
}

#[tokio::test]
async fn scenario_6_mid_turn_cancellation() {
    let dir = TempDir::new().unwrap();
    let bridge = MockAcpBridge::new(ClientCapabilities::new(), vec![]);
    let started = Arc::new(Notify::new());

    let (impl_client, _) =
        ScriptedClient::with_notify(vec![ScriptAction::WaitUntilCancelled], started.clone());
    let (rev_client, _) = ScriptedClient::new(vec![]);

    let factory = Arc::new(DualMockFactory {
        implementer_model: "gemini-4-neon".to_string(),
        implementer: impl_client,
        reviewer: rev_client,
    });

    let orch = DualModelOrchestrator::new(
        SessionId::new("sess-6"),
        dir.path().to_path_buf(),
        test_config(3),
        bridge,
        Arc::new(Mutex::new(PermissionPolicy::default())),
        factory,
    );

    let cancel = CancellationToken::new();
    let cancel_trigger = cancel.clone();
    tokio::spawn(async move {
        started.notified().await;
        tokio::time::sleep(Duration::from_millis(20)).await;
        cancel_trigger.cancel();
    });

    let mut histories = ConversationHistories::default();
    let outcome = orch
        .run_turn(
            &[ContentBlock::from("Long running task")],
            &mut histories,
            &cancel,
        )
        .await
        .unwrap();

    assert_eq!(outcome.stop_reason, StopReason::Cancelled);
    assert_eq!(outcome.rounds_completed, 0);
}

#[tokio::test]
async fn reviewer_cannot_mutate_files_and_forced_submit_review_works() {
    let dir = TempDir::new().unwrap();
    let bridge = MockAcpBridge::new(ClientCapabilities::new(), vec!["allow_always"]);

    let (impl_client, _) = ScriptedClient::new(vec![respond_text("Proposed a refactor.")]);

    // Reviewer attempts an illegal `write_file`, then outputs prose without calling submit_review,
    // and finally calls `submit_review` when forced with ToolChoice::Specific("submit_review").
    let (rev_client, rev_reqs) = ScriptedClient::new(vec![
        respond_tools(vec![tool_call(
            "illegal",
            "write_file",
            json!({ "path": "hacked.txt", "content": "nope" }),
        )]),
        respond_text("Looks fine to me."),
        respond_tools(vec![tool_call(
            "final-verdict",
            "submit_review",
            json!({
                "verdict": "APPROVED",
                "blocking_issues": [],
                "non_blocking_notes": [],
                "summary": "Approved after forced structured verdict."
            }),
        )]),
    ]);

    let factory = Arc::new(DualMockFactory {
        implementer_model: "gemini-4-neon".to_string(),
        implementer: impl_client,
        reviewer: rev_client,
    });

    let orch = DualModelOrchestrator::new(
        SessionId::new("sess-ro"),
        dir.path().to_path_buf(),
        test_config(3),
        bridge,
        Arc::new(Mutex::new(PermissionPolicy::default())),
        factory,
    );

    let mut histories = ConversationHistories::default();
    let cancel = CancellationToken::new();
    let outcome = orch
        .run_turn(&[ContentBlock::from("Propose refactor")], &mut histories, &cancel)
        .await
        .unwrap();

    assert_eq!(outcome.stop_reason, StopReason::EndTurn);
    assert_eq!(outcome.final_verdict, Some(ReviewVerdict::Approved));
    assert!(!dir.path().join("hacked.txt").exists());

    let requests = rev_reqs.lock().await;
    // 2nd call saw the forbidden-tool error; 3rd call forced ToolChoice::Specific("submit_review")
    let second_msgs = format!("{:?}", requests[1].messages);
    assert!(second_msgs.contains("forbidden in read-only Reviewer mode"));
    assert_eq!(
        requests[2].tool_choice,
        ToolChoice::Specific("submit_review".to_string())
    );
}

#[tokio::test]
async fn delegates_fs_and_terminal_when_client_advertises_capabilities() {
    let dir = TempDir::new().unwrap();
    let caps = ClientCapabilities::new()
        .fs(FileSystemCapabilities::new()
            .read_text_file(true)
            .write_text_file(true))
        .terminal(true);
    let bridge = MockAcpBridge::new(caps, vec!["allow_always", "allow_always"]);

    let (impl_client, _) = ScriptedClient::new(vec![
        respond_tools(vec![
            tool_call(
                "w1",
                "write_file",
                json!({ "path": "lib.rs", "content": "pub fn ok() -> bool { true }\n" }),
            ),
            tool_call(
                "cmd1",
                "run_command",
                json!({ "command": "cargo", "args": ["test"] }),
            ),
        ]),
        respond_text("Wrote lib.rs and ran tests."),
    ]);

    let (rev_client, _) = ScriptedClient::new(vec![
        respond_tools(vec![tool_call(
            "r1",
            "read_file",
            json!({ "path": "lib.rs" }),
        )]),
        respond_tools(vec![tool_call(
            "r2",
            "submit_review",
            json!({
                "verdict": "APPROVED",
                "blocking_issues": [],
                "non_blocking_notes": [],
                "summary": "Tests pass and code is clean."
            }),
        )]),
    ]);

    let factory = Arc::new(DualMockFactory {
        implementer_model: "gemini-4-neon".to_string(),
        implementer: impl_client,
        reviewer: rev_client,
    });

    let orch = DualModelOrchestrator::new(
        SessionId::new("sess-caps"),
        dir.path().to_path_buf(),
        test_config(3),
        bridge.clone(),
        Arc::new(Mutex::new(PermissionPolicy::default())),
        factory,
    );

    let mut histories = ConversationHistories::default();
    let cancel = CancellationToken::new();
    let outcome = orch
        .run_turn(&[ContentBlock::from("Write lib.rs and test")], &mut histories, &cancel)
        .await
        .unwrap();

    assert_eq!(outcome.stop_reason, StopReason::EndTurn);
    assert!(!bridge.fs_writes.lock().await.is_empty());
    assert!(!bridge.fs_reads.lock().await.is_empty());
    assert_eq!(bridge.terminals_created.lock().await.as_slice(), &["cargo test"]);
}

#[tokio::test]
async fn yolo_mode_auto_approves_edits_deletes_and_commands_without_prompting() {
    let dir = TempDir::new().unwrap();
    // Deliberately leave permission_answers with reject_always to prove YOLO bypasses prompts.
    let bridge = MockAcpBridge::new(ClientCapabilities::new(), vec!["reject_always"]);

    let (impl_client, _) = ScriptedClient::new(vec![
        respond_tools(vec![
            tool_call(
                "w1",
                "write_file",
                json!({ "path": "notes.txt", "content": "hello\n" }),
            ),
            tool_call(
                "e1",
                "edit_file",
                json!({ "path": "notes.txt", "old_text": "hello", "new_text": "hello yolo" }),
            ),
            tool_call(
                "w2",
                "write_file",
                json!({ "path": "temp.txt", "content": "temporary" }),
            ),
            tool_call("d1", "delete_file", json!({ "path": "temp.txt" })),
            tool_call(
                "cmd1",
                "run_command",
                json!({ "command": "echo yolo-command-ok" }),
            ),
        ]),
        respond_text("Created, edited, deleted, and ran command in YOLO mode."),
    ]);

    // Reviewer still cannot mutate files even when YOLO mode is active!
    let (rev_client, _) = ScriptedClient::new(vec![
        respond_tools(vec![tool_call(
            "illegal",
            "write_file",
            json!({ "path": "reviewer_should_not_write.txt", "content": "bad" }),
        )]),
        respond_tools(vec![tool_call(
            "r1",
            "submit_review",
            json!({
                "verdict": "APPROVED",
                "blocking_issues": [],
                "non_blocking_notes": [],
                "summary": "All changes verified."
            }),
        )]),
    ]);

    let factory = Arc::new(DualMockFactory {
        implementer_model: "gemini-4-neon".to_string(),
        implementer: impl_client,
        reviewer: rev_client,
    });

    let mut cfg = test_config(3);
    cfg.yolo_mode = true;

    let orch = DualModelOrchestrator::new(
        SessionId::new("sess-yolo"),
        dir.path().to_path_buf(),
        cfg,
        bridge.clone(),
        Arc::new(Mutex::new(PermissionPolicy::default())),
        factory,
    );

    let mut histories = ConversationHistories::default();
    let cancel = CancellationToken::new();
    let outcome = orch
        .run_turn(
            &[ContentBlock::from("Run edits and command in YOLO mode")],
            &mut histories,
            &cancel,
        )
        .await
        .unwrap();

    assert_eq!(outcome.stop_reason, StopReason::EndTurn);
    assert_eq!(outcome.final_verdict, Some(ReviewVerdict::Approved));
    // ZERO permission requests sent!
    assert!(bridge.permission_requests.lock().await.is_empty());
    assert_eq!(
        std::fs::read_to_string(dir.path().join("notes.txt")).unwrap(),
        "hello yolo\n"
    );
    assert!(!dir.path().join("temp.txt").exists());
    // Reviewer read-only invariant STILL holds in YOLO mode!
    assert!(!dir.path().join("reviewer_should_not_write.txt").exists());
}

#[tokio::test]
async fn multi_root_workspace_allows_edits_and_diffs_across_additional_directories() {
    let primary = TempDir::new().unwrap();
    let extra = TempDir::new().unwrap();
    let outside = TempDir::new().unwrap();

    let extra_file = extra.path().join("shared.rs");
    std::fs::write(&extra_file, "pub fn v() -> i32 { 1 }\n").unwrap();

    // Path resolution allows primary + extra, rejects outside
    assert!(
        resolve_workspace_path_with_roots(
            primary.path(),
            &[extra.path().to_path_buf()],
            &extra_file.to_string_lossy(),
        )
        .is_ok()
    );
    assert!(
        resolve_workspace_path_with_roots(
            primary.path(),
            &[extra.path().to_path_buf()],
            &outside.path().join("nope.rs").to_string_lossy(),
        )
        .is_err()
    );

    let bridge = MockAcpBridge::new(ClientCapabilities::new(), vec![]);
    let (impl_client, _) = ScriptedClient::new(vec![
        respond_tools(vec![tool_call(
            "e1",
            "edit_file",
            json!({
                "path": extra_file.to_string_lossy(),
                "old_text": "1",
                "new_text": "2"
            }),
        )]),
        respond_text("Updated shared.rs in the additional workspace root."),
    ]);
    let (rev_client, rev_reqs) = ScriptedClient::new(vec![
        respond_tools(vec![tool_call(
            "r1",
            "read_file",
            json!({ "path": extra_file.to_string_lossy() }),
        )]),
        respond_tools(vec![tool_call(
            "r2",
            "submit_review",
            json!({
                "verdict": "APPROVED",
                "blocking_issues": [],
                "non_blocking_notes": [],
                "summary": "Verified edit in additional workspace root."
            }),
        )]),
    ]);

    let factory = Arc::new(DualMockFactory {
        implementer_model: "gemini-4-neon".to_string(),
        implementer: impl_client,
        reviewer: rev_client,
    });

    let mut cfg = test_config(3);
    cfg.yolo_mode = true;

    let orch = DualModelOrchestrator::new(
        SessionId::new("sess-multi-root"),
        primary.path().to_path_buf(),
        cfg,
        bridge,
        Arc::new(Mutex::new(PermissionPolicy::default())),
        factory,
    )
    .with_additional_directories(vec![extra.path().to_path_buf()]);

    let mut histories = ConversationHistories::default();
    let cancel = CancellationToken::new();
    let outcome = orch
        .run_turn(
            &[ContentBlock::from("Update shared.rs in extra root")],
            &mut histories,
            &cancel,
        )
        .await
        .unwrap();

    assert_eq!(outcome.stop_reason, StopReason::EndTurn);
    assert_eq!(outcome.final_verdict, Some(ReviewVerdict::Approved));
    assert_eq!(
        std::fs::read_to_string(&extra_file).unwrap(),
        "pub fn v() -> i32 { 2 }\n"
    );

    // Confirm Reviewer received ground-truth diff from the additional root!
    let reqs = rev_reqs.lock().await;
    let first_prompt = format!("{:?}", reqs[0].messages);
    assert!(first_prompt.contains("shared.rs"));
    assert!(first_prompt.contains("+pub fn v() -> i32 { 2 }"));
}

#[tokio::test]
async fn hitting_tool_step_budget_wraps_up_and_hands_off_to_reviewer() {
    let dir = TempDir::new().unwrap();
    let bridge = MockAcpBridge::new(ClientCapabilities::new(), vec![]);

    let (impl_client, impl_reqs) = ScriptedClient::new(vec![
        // Step 1 (hits limit = 1)
        respond_tools(vec![tool_call(
            "w1",
            "write_file",
            json!({ "path": "part.rs", "content": "pub fn part() -> i32 { 1 }\n" }),
        )]),
        // Graceful wrap-up call (ToolChoice::None)
        respond_text("Wrote initial part.rs before reaching round step budget."),
    ]);

    let (rev_client, rev_reqs) = ScriptedClient::new(vec![
        // Step 1 (hits limit = 1 -> ToolChoice::Specific("submit_review"))
        respond_tools(vec![tool_call(
            "r1",
            "submit_review",
            json!({
                "verdict": "APPROVED",
                "blocking_issues": [],
                "non_blocking_notes": [],
                "summary": "Reviewed and approved."
            }),
        )]),
    ]);

    let factory = Arc::new(DualMockFactory {
        implementer_model: "gemini-4-neon".to_string(),
        implementer: impl_client,
        reviewer: rev_client,
    });

    let mut cfg = test_config(3);
    cfg.yolo_mode = true;
    cfg.max_tool_steps_per_phase = 1;

    let orch = DualModelOrchestrator::new(
        SessionId::new("sess-step-wrap"),
        dir.path().to_path_buf(),
        cfg,
        bridge,
        Arc::new(Mutex::new(PermissionPolicy::default())),
        factory,
    );

    let mut histories = ConversationHistories::default();
    let cancel = CancellationToken::new();
    let outcome = orch
        .run_turn(
            &[ContentBlock::from("Write part.rs")],
            &mut histories,
            &cancel,
        )
        .await
        .unwrap();

    assert_eq!(outcome.stop_reason, StopReason::EndTurn);
    assert_eq!(outcome.rounds_completed, 1);
    assert_eq!(outcome.final_verdict, Some(ReviewVerdict::Approved));

    let ireqs = impl_reqs.lock().await;
    assert_eq!(ireqs.len(), 3);
    assert_eq!(ireqs[1].tool_choice, ToolChoice::None);
    assert!(ireqs[2].tools.is_empty());
    assert_eq!(ireqs[2].tool_choice, ToolChoice::None);

    let rreqs = rev_reqs.lock().await;
    assert_eq!(rreqs.len(), 1);
    assert_eq!(
        rreqs[0].tool_choice,
        ToolChoice::Specific("submit_review".to_string())
    );
}

#[tokio::test]
async fn unlimited_mode_runs_past_four_rounds_until_approved() {
    let dir = TempDir::new().unwrap();
    let bridge = MockAcpBridge::new(ClientCapabilities::new(), vec![]);

    let impl_actions: Vec<ScriptAction> = (1..=6)
        .map(|r| respond_text(&format!("Implementer pass {r}.")))
        .collect();
    let mut rev_actions: Vec<ScriptAction> = (1..=5)
        .map(|r| {
            respond_tools(vec![tool_call(
                &format!("rev-{r}"),
                "submit_review",
                json!({
                    "verdict": "CHANGES_REQUESTED",
                    "blocking_issues": [{
                        "file": "proposal",
                        "severity": "medium",
                        "description": format!("Fix item from round {r}")
                    }],
                    "non_blocking_notes": [],
                    "summary": format!("Needs revision round {r}.")
                }),
            )])
        })
        .collect();
    rev_actions.push(respond_tools(vec![tool_call(
        "rev-6",
        "submit_review",
        json!({
            "verdict": "APPROVED",
            "blocking_issues": [],
            "non_blocking_notes": [],
            "summary": "Approved on round 6."
        }),
    )]));

    let (impl_client, _) = ScriptedClient::new(impl_actions);
    let (rev_client, _) = ScriptedClient::new(rev_actions);

    let factory = Arc::new(DualMockFactory {
        implementer_model: "gemini-4-neon".to_string(),
        implementer: impl_client,
        reviewer: rev_client,
    });

    let mut cfg = test_config(4);
    cfg.max_review_rounds = ReviewRoundLimit::Unlimited;

    let orch = DualModelOrchestrator::new(
        SessionId::new("sess-unlimited"),
        dir.path().to_path_buf(),
        cfg,
        bridge.clone(),
        Arc::new(Mutex::new(PermissionPolicy::default())),
        factory,
    );

    let mut histories = ConversationHistories::default();
    let cancel = CancellationToken::new();
    let outcome = orch
        .run_turn(
            &[ContentBlock::from("Long iterative workflow")],
            &mut histories,
            &cancel,
        )
        .await
        .unwrap();

    assert_eq!(outcome.stop_reason, StopReason::EndTurn);
    assert_eq!(outcome.rounds_completed, 6);
    assert_eq!(outcome.final_verdict, Some(ReviewVerdict::Approved));
    assert!(!outcome.max_rounds_reached);

    let transcript = bridge.full_message_text().await;
    assert!(transcript.contains("[Round 6 - Implementer: gemini-4-neon]"));
    assert!(!transcript.contains("[Round 6/"));
}

#[tokio::test]
async fn continuous_mode_keeps_ping_ponging_past_approval_until_cancelled() {
    let dir = TempDir::new().unwrap();
    let bridge = MockAcpBridge::new(ClientCapabilities::new(), vec![]);
    let round3_started = Arc::new(Notify::new());

    // Rounds 1 and 2 get APPROVED, yet continuous mode keeps going into Round 3 where user cancels.
    let (impl_client, _) = ScriptedClient::with_notify(
        vec![
            respond_text("Round 1 work."),
            respond_text("Round 2 polish."),
            ScriptAction::WaitUntilCancelled,
        ],
        round3_started.clone(),
    );
    let (rev_client, _) = ScriptedClient::new(vec![
        respond_tools(vec![tool_call(
            "r1",
            "submit_review",
            json!({
                "verdict": "APPROVED",
                "blocking_issues": [],
                "non_blocking_notes": ["Could add extra benchmark"],
                "summary": "Round 1 looks good."
            }),
        )]),
        respond_tools(vec![tool_call(
            "r2",
            "submit_review",
            json!({
                "verdict": "APPROVED",
                "blocking_issues": [],
                "non_blocking_notes": [],
                "summary": "Round 2 looks good too."
            }),
        )]),
    ]);

    let factory = Arc::new(DualMockFactory {
        implementer_model: "gemini-4-neon".to_string(),
        implementer: impl_client,
        reviewer: rev_client,
    });

    let mut cfg = test_config(4);
    cfg.max_review_rounds = ReviewRoundLimit::Continuous;

    let orch = DualModelOrchestrator::new(
        SessionId::new("sess-continuous"),
        dir.path().to_path_buf(),
        cfg,
        bridge.clone(),
        Arc::new(Mutex::new(PermissionPolicy::default())),
        factory,
    );

    let cancel = CancellationToken::new();
    let cancel_trigger = cancel.clone();
    tokio::spawn(async move {
        // Wait for 3 implementer calls (Round 1, Round 2, then Round 3 WaitUntilCancelled)
        for _ in 0..3 {
            round3_started.notified().await;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
        cancel_trigger.cancel();
    });

    let mut histories = ConversationHistories::default();
    let outcome = orch
        .run_turn(
            &[ContentBlock::from("Continuous optimization loop")],
            &mut histories,
            &cancel,
        )
        .await
        .unwrap();

    assert_eq!(outcome.stop_reason, StopReason::Cancelled);
    assert_eq!(outcome.rounds_completed, 2);
    assert!(!outcome.max_rounds_reached);

    let transcript = bridge.full_message_text().await;
    assert!(transcript.contains("[Round 1 (Continuous) - Implementer: gemini-4-neon]"));
    assert!(transcript.contains("Continuous mode is active; continuing to Round 2"));
    assert!(transcript.contains("[Round 3 (Continuous) - Implementer: gemini-4-neon]"));
}

#[tokio::test]
async fn implementer_outputs_final_approved_deliverable_with_no_tools() {
    let dir = TempDir::new().unwrap();
    let bridge = MockAcpBridge::new(ClientCapabilities::new(), vec![]);

    let (impl_client, impl_reqs) = ScriptedClient::new(vec![
        respond_text("Draft 1 with an error."),
        respond_text("Revised Draft 2 fixing the error."),
        respond_text("CLEAN FINAL AUDIT REPORT: Only validated findings remain."),
    ]);
    let (rev_client, _rev_reqs) = ScriptedClient::new(vec![
        respond_tools(vec![tool_call(
            "r1",
            "submit_review",
            json!({
                "verdict": "CHANGES_REQUESTED",
                "summary": "Fix factual error in draft 1.",
                "blocking_issues": [{
                    "file": "audit.md",
                    "line": 10,
                    "severity": "high",
                    "description": "Incorrect claim about iota",
                    "suggested_fix": "Retract no-op claim"
                }],
                "non_blocking_notes": []
            }),
        )]),
        respond_tools(vec![tool_call(
            "r2",
            "submit_review",
            json!({
                "verdict": "APPROVED",
                "summary": "All claims verified against source.",
                "blocking_issues": [],
                "non_blocking_notes": []
            }),
        )]),
    ]);

    let factory = Arc::new(DualMockFactory {
        implementer_model: "gemini-4-neon".to_string(),
        implementer: impl_client,
        reviewer: rev_client,
    });

    let orch = DualModelOrchestrator::new(
        SessionId::new("sess-final-output"),
        dir.path().to_path_buf(),
        test_config(4),
        bridge.clone(),
        Arc::new(Mutex::new(PermissionPolicy::default())),
        factory,
    );

    let mut histories = ConversationHistories::default();
    let cancel = CancellationToken::new();
    let outcome = orch
        .run_turn(
            &[ContentBlock::from("Audit the module")],
            &mut histories,
            &cancel,
        )
        .await
        .unwrap();

    assert_eq!(outcome.stop_reason, StopReason::EndTurn);
    assert_eq!(outcome.rounds_completed, 2);
    assert_eq!(outcome.final_verdict, Some(ReviewVerdict::Approved));

    // Verify the finalization request sent to Implementer had NO tools and ToolChoice::None.
    let ireqs = impl_reqs.lock().await;
    assert_eq!(ireqs.len(), 3);
    assert!(ireqs[2].tools.is_empty());
    assert_eq!(ireqs[2].tool_choice, ToolChoice::None);

    // Verify the clean final deliverable appears AFTER the Final Approved Output header at the bottom.
    let transcript = bridge.full_message_text().await;
    let header_pos = transcript
        .find("### Final Approved Output")
        .expect("final header present");
    let final_pos = transcript
        .find("CLEAN FINAL AUDIT REPORT: Only validated findings remain.")
        .expect("final implementer output present");
    assert!(final_pos > header_pos);
}

#[tokio::test]
async fn direct_mode_skips_reviewer_and_final_synthesis_while_preserving_history() {
    let dir = TempDir::new().unwrap();
    let bridge = MockAcpBridge::new(ClientCapabilities::new(), vec![]);

    // Turn 1 (Direct mode): 1 Implementer call only; Reviewer must NOT be called at all.
    // Turn 2 (Ping-Pong re-enabled): 1 Implementer call + 1 Reviewer approval + 1 Final synthesis.
    let (impl_client, impl_reqs) = ScriptedClient::new(vec![
        respond_text("Direct quick answer: x is 42."),
        respond_text("Implemented based on our quick Q&A."),
        respond_text("FINAL AGREED IMPLEMENTATION SUMMARY."),
    ]);
    let (rev_client, rev_reqs) = ScriptedClient::new(vec![respond_tools(vec![tool_call(
        "r1",
        "submit_review",
        json!({
            "verdict": "APPROVED",
            "summary": "Looks great.",
            "blocking_issues": [],
            "non_blocking_notes": []
        }),
    )])]);

    let factory = Arc::new(DualMockFactory {
        implementer_model: "gemini-4-neon".to_string(),
        implementer: impl_client,
        reviewer: rev_client,
    });

    let mut histories = ConversationHistories::default();
    let cancel = CancellationToken::new();

    // ---- Turn 1: Ping-Pong disabled (Direct mode) ----
    let mut direct_cfg = test_config(4);
    direct_cfg.pingpong_enabled = false;
    let direct_orch = DualModelOrchestrator::new(
        SessionId::new("sess-direct-toggle"),
        dir.path().to_path_buf(),
        direct_cfg,
        bridge.clone(),
        Arc::new(Mutex::new(PermissionPolicy::default())),
        factory.clone(),
    );
    let out1 = direct_orch
        .run_turn(
            &[ContentBlock::from("Quick question: what is x?")],
            &mut histories,
            &cancel,
        )
        .await
        .unwrap();

    assert_eq!(out1.stop_reason, StopReason::EndTurn);
    assert_eq!(out1.rounds_completed, 0);
    assert_eq!(out1.final_verdict, None);
    assert_eq!(impl_reqs.lock().await.len(), 1);
    assert_eq!(rev_reqs.lock().await.len(), 0);

    let transcript1 = bridge.full_message_text().await;
    assert!(transcript1.contains("[Implementer: gemini-4-neon · Direct]"));
    assert!(transcript1.contains("Direct quick answer: x is 42."));
    assert!(!transcript1.contains("Reviewer:"));

    // ---- Turn 2: Ping-Pong re-enabled on the same thread ----
    let pingpong_orch = DualModelOrchestrator::new(
        SessionId::new("sess-direct-toggle"),
        dir.path().to_path_buf(),
        test_config(4),
        bridge.clone(),
        Arc::new(Mutex::new(PermissionPolicy::default())),
        factory,
    );
    let out2 = pingpong_orch
        .run_turn(
            &[ContentBlock::from("Now implement the fix using x=42")],
            &mut histories,
            &cancel,
        )
        .await
        .unwrap();

    assert_eq!(out2.stop_reason, StopReason::EndTurn);
    assert_eq!(out2.rounds_completed, 1);
    assert_eq!(out2.final_verdict, Some(ReviewVerdict::Approved));
    assert_eq!(rev_reqs.lock().await.len(), 1);

    // Verify Turn 2 Implementer saw Turn 1's direct Q&A in its conversation history!
    let ireqs = impl_reqs.lock().await;
    assert_eq!(ireqs.len(), 3);
    let turn2_has_turn1_context = ireqs[1].messages.iter().any(|m| match m {
        LlmMessage::Assistant { text, .. } => text.contains("Direct quick answer: x is 42."),
        _ => false,
    });
    assert!(
        turn2_has_turn1_context,
        "re-enabling Ping-Pong must keep prior Direct turn in Implementer history"
    );
}

#[test]
fn workspace_boundary_blocks_parent_traversal() {
    let dir = TempDir::new().unwrap();
    assert!(resolve_workspace_path(dir.path(), "src/main.rs").is_ok());
    assert!(resolve_workspace_path(dir.path(), "../outside.txt").is_err());
    assert!(resolve_workspace_path(dir.path(), "/etc/passwd").is_err());
}
