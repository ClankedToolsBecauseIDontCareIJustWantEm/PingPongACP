use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use agent_client_protocol::schema::ProtocolVersion;
use agent_client_protocol::v1::schema::{
    AgentCapabilities, AuthMethod, AuthMethodAgent, AuthenticateRequest, AuthenticateResponse,
    CancelNotification, ClientCapabilities, ContentBlock, ContentChunk, CreateTerminalRequest,
    CreateTerminalResponse, FileSystemCapabilities, InitializeRequest, InitializeResponse,
    KillTerminalRequest, KillTerminalResponse, MessageId, NewSessionRequest, NewSessionResponse,
    PermissionOption, PermissionOptionKind, PromptRequest, PromptResponse, ReadTextFileRequest,
    ReadTextFileResponse, ReleaseTerminalRequest, ReleaseTerminalResponse,
    RequestPermissionOutcome, RequestPermissionRequest, RequestPermissionResponse,
    ResumeSessionRequest, ResumeSessionResponse, SelectedPermissionOutcome, SessionCapabilities,
    SessionConfigOption, SessionConfigOptionCategory, SessionConfigSelectOption, SessionId,
    SessionNotification, SessionResumeCapabilities, SessionUpdate, SetSessionConfigOptionRequest,
    SetSessionConfigOptionResponse, StopReason, TerminalOutputRequest, TerminalOutputResponse,
    ToolCall, ToolCallId, ToolCallStatus, ToolCallUpdate, ToolCallUpdateFields, ToolKind,
    WaitForTerminalExitRequest, WaitForTerminalExitResponse, WriteTextFileRequest,
    WriteTextFileResponse,
};
use agent_client_protocol::{
    Agent, ByteStreams, Error, ErrorCode, on_receive_notification, on_receive_request,
};
use async_trait::async_trait;
use pingpong_acp::acp_bridge::AcpClientBridge;
use pingpong_acp::child_acp::{ChildAcpSession, ChildConnectParams, ChildRole, ChildSessionPool, ChildTurnContext};
use pingpong_acp::config::{AgentConfig, ModelEndpointConfig, ProviderKind, ReviewRoundLimit, parse_acp_args};
use pingpong_acp::llm::DefaultLlmClientFactory;
use pingpong_acp::orchestrator::{ConversationHistories, DualModelOrchestrator, ReviewVerdict};
use pingpong_acp::tools::PermissionPolicy;
use tempfile::TempDir;
use tokio::sync::Mutex;
use tokio_util::compat::{TokioAsyncReadCompatExt, TokioAsyncWriteCompatExt};
use tokio_util::sync::CancellationToken;

#[derive(Default)]
struct RecordingTestBridge {
    caps: ClientCapabilities,
    updates: Mutex<Vec<SessionUpdate>>,
    permission_calls: Mutex<Vec<RequestPermissionRequest>>,
}

impl RecordingTestBridge {
    fn with_caps(caps: ClientCapabilities) -> Self {
        Self {
            caps,
            updates: Mutex::new(Vec::new()),
            permission_calls: Mutex::new(Vec::new()),
        }
    }
}

#[async_trait]
impl AcpClientBridge for RecordingTestBridge {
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
        _cancel: &CancellationToken,
    ) -> Result<RequestPermissionResponse, Error> {
        self.permission_calls.lock().await.push(request.clone());
        let opt_id = request
            .options
            .first()
            .map(|o| o.option_id.clone())
            .unwrap_or_else(|| "allow_once".into());
        Ok(RequestPermissionResponse::new(
            RequestPermissionOutcome::Selected(SelectedPermissionOutcome::new(opt_id)),
        ))
    }

    async fn read_text_file(
        &self,
        request: ReadTextFileRequest,
        _cancel: &CancellationToken,
    ) -> Result<ReadTextFileResponse, Error> {
        let text = tokio::fs::read_to_string(&request.path)
            .await
            .map_err(|e| Error::internal_error().data(e.to_string()))?;
        Ok(ReadTextFileResponse::new(text))
    }

    async fn write_text_file(
        &self,
        request: WriteTextFileRequest,
        _cancel: &CancellationToken,
    ) -> Result<WriteTextFileResponse, Error> {
        if let Some(parent) = request.path.parent() {
            let _ = tokio::fs::create_dir_all(parent).await;
        }
        tokio::fs::write(&request.path, &request.content)
            .await
            .map_err(|e| Error::internal_error().data(e.to_string()))?;
        Ok(WriteTextFileResponse::new())
    }

    async fn create_terminal(
        &self,
        _request: CreateTerminalRequest,
        _cancel: &CancellationToken,
    ) -> Result<CreateTerminalResponse, Error> {
        Err(Error::method_not_found())
    }

    async fn terminal_output(
        &self,
        _request: TerminalOutputRequest,
        _cancel: &CancellationToken,
    ) -> Result<TerminalOutputResponse, Error> {
        Err(Error::method_not_found())
    }

    async fn wait_for_terminal_exit(
        &self,
        _request: WaitForTerminalExitRequest,
        _cancel: &CancellationToken,
    ) -> Result<WaitForTerminalExitResponse, Error> {
        Err(Error::method_not_found())
    }

    async fn kill_terminal(
        &self,
        _request: KillTerminalRequest,
    ) -> Result<KillTerminalResponse, Error> {
        Err(Error::method_not_found())
    }

    async fn release_terminal(
        &self,
        _request: ReleaseTerminalRequest,
    ) -> Result<ReleaseTerminalResponse, Error> {
        Err(Error::method_not_found())
    }
}

#[test]
fn parses_acp_subscription_providers_and_preserves_provider_on_model_switch() {
    assert_eq!(
        ProviderKind::parse("antigravity-acp"),
        Some(ProviderKind::AntigravityAcp)
    );
    assert_eq!(ProviderKind::parse("agy"), Some(ProviderKind::AntigravityAcp));
    assert_eq!(ProviderKind::parse("agy-acp"), Some(ProviderKind::AntigravityAcp));
    assert_eq!(ProviderKind::parse("codex-acp"), Some(ProviderKind::CodexAcp));
    assert_eq!(ProviderKind::parse("codex"), Some(ProviderKind::CodexAcp));
    assert_eq!(ProviderKind::parse("claude-acp"), Some(ProviderKind::ClaudeAcp));
    assert_eq!(ProviderKind::parse("claude-code"), Some(ProviderKind::ClaudeAcp));
    assert_eq!(ProviderKind::parse("gemini-acp"), Some(ProviderKind::GeminiAcp));
    assert_eq!(ProviderKind::parse("gemini-cli"), Some(ProviderKind::GeminiAcp));
    assert_eq!(ProviderKind::parse("acp"), Some(ProviderKind::Acp));
    assert!(ProviderKind::AntigravityAcp.is_acp());
    assert!(ProviderKind::CodexAcp.is_acp());
    assert!(ProviderKind::ClaudeAcp.is_acp());
    assert!(ProviderKind::GeminiAcp.is_acp());
    assert!(ProviderKind::Acp.is_acp());
    assert!(!ProviderKind::OpenAi.is_acp());

    assert_eq!(
        parse_acp_args(r#"["--acp", "--model", "gemini-2.5-pro"]"#),
        vec!["--acp", "--model", "gemini-2.5-pro"]
    );
    assert_eq!(
        parse_acp_args("--acp --label \"hello world\" 'single quoted'"),
        vec!["--acp", "--label", "hello world", "single quoted"]
    );

    let mut cfg = AgentConfig::default();
    cfg.implementer.provider = ProviderKind::CodexAcp;
    cfg.implementer.model = "default".to_string();
    cfg.set_implementer_model("gemini-2.5-pro".to_string());
    // Must stay on CodexAcp rather than switching to Google API!
    assert_eq!(cfg.implementer.provider, ProviderKind::CodexAcp);
    assert_eq!(cfg.implementer.model, "gemini-2.5-pro");
}

#[tokio::test]
async fn in_process_child_acp_enforces_readonly_reviewer_and_selects_mode_and_model() {
    let dir = TempDir::new().unwrap();
    let sample_file = dir.path().join("hello.txt");
    std::fs::write(&sample_file, "initial content\n").unwrap();

    let (client_io, child_io) = tokio::io::duplex(64 * 1024);
    let (client_read, client_write) = tokio::io::split(client_io);
    let (child_read, child_write) = tokio::io::split(child_io);

    let selected_configs = Arc::new(Mutex::new(HashMap::<String, String>::new()));
    let selected_configs_srv = selected_configs.clone();
    let write_rejected = Arc::new(Mutex::new(false));
    let write_rejected_srv = write_rejected.clone();
    let edit_perm_rejected = Arc::new(Mutex::new(false));
    let edit_perm_rejected_srv = edit_perm_rejected.clone();
    let sample_for_srv = sample_file.clone();

    // Build an in-process mock ACP v1 child agent that advertises mode + model config options,
    // tries to read a file, tries to write a file, and asks for Edit permission.
    let child_server = tokio::spawn(async move {
        let mode_opt = SessionConfigOption::select(
            "mode",
            "Mode",
            "workspace-write",
            vec![
                SessionConfigSelectOption::new("workspace-write", "Write"),
                SessionConfigSelectOption::new("read-only", "Read Only"),
            ],
        )
        .category(SessionConfigOptionCategory::Mode);
        let model_opt = SessionConfigOption::select(
            "model",
            "Model",
            "gpt-5.2-codex/medium",
            vec![
                SessionConfigSelectOption::new("gpt-5.2-codex/medium", "GPT-5.2"),
                SessionConfigSelectOption::new("gpt-5.3-codex/high", "GPT-5.3"),
            ],
        )
        .category(SessionConfigOptionCategory::Model);
        let opts = Arc::new(vec![mode_opt, model_opt]);
        let opts_new = opts.clone();
        let opts_set = opts.clone();

        Agent
            .v1()
            .name("mock-child-reviewer")
            .on_receive_request(
                async move |req: InitializeRequest, responder, _cx| {
                    // Reviewer child must NOT be offered write_text_file!
                    assert!(!req.client_capabilities.fs.write_text_file);
                    assert!(req.client_capabilities.fs.read_text_file);
                    responder.respond(
                        InitializeResponse::new(ProtocolVersion::V1).agent_capabilities(
                            AgentCapabilities::new().session_capabilities(
                                SessionCapabilities::new().resume(SessionResumeCapabilities::new()),
                            ),
                        ),
                    )
                },
                on_receive_request!(),
            )
            .on_receive_request(
                async move |_req: NewSessionRequest, responder, _cx| {
                    responder.respond(
                        NewSessionResponse::new(SessionId::new("child-rev-1"))
                            .config_options((*opts_new).clone()),
                    )
                },
                on_receive_request!(),
            )
            .on_receive_request(
                async move |_req: ResumeSessionRequest, responder, _cx| {
                    responder.respond(
                        ResumeSessionResponse::new().config_options(vec![]),
                    )
                },
                on_receive_request!(),
            )
            .on_receive_request(
                async move |req: SetSessionConfigOptionRequest, responder, _cx| {
                    if let Some(val) = req.value.as_value_id() {
                        selected_configs_srv
                            .lock()
                            .await
                            .insert(req.config_id.0.to_string(), val.0.to_string());
                    }
                    responder.respond(SetSessionConfigOptionResponse::new((*opts_set).clone()))
                },
                on_receive_request!(),
            )
            .on_receive_request(
                async move |req: PromptRequest, responder, cx| {
                    let sid = req.session_id.clone();
                    let sample = sample_for_srv.clone();
                    let write_rej = write_rejected_srv.clone();
                    let edit_rej = edit_perm_rejected_srv.clone();
                    let cx_bg = cx.clone();
                    cx.spawn(async move {
                        // 1. Reading workspace file should succeed.
                        let read_resp = cx_bg
                            .send_request(ReadTextFileRequest::new(sid.clone(), sample.clone()))
                            .block_task()
                            .await
                            .expect("read_text_file should succeed for Reviewer");
                        assert!(read_resp.content.contains("initial content"));

                        // 2. Writing workspace file MUST be rejected.
                        let write_res = cx_bg
                            .send_request(WriteTextFileRequest::new(
                                sid.clone(),
                                sample.clone(),
                                "corrupted".to_string(),
                            ))
                            .block_task()
                            .await;
                        *write_rej.lock().await = write_res.is_err();

                        // 3. Edit permission request MUST be auto-rejected even in YOLO mode.
                        let perm_resp = cx_bg
                            .send_request(RequestPermissionRequest::new(
                                sid.clone(),
                                ToolCallUpdate::new(
                                    ToolCallId::new("child-edit-1"),
                                    ToolCallUpdateFields::new()
                                        .kind(ToolKind::Edit)
                                        .title("Modify file"),
                                ),
                                vec![
                                    PermissionOption::new(
                                        "allow",
                                        "Allow",
                                        PermissionOptionKind::AllowOnce,
                                    ),
                                    PermissionOption::new(
                                        "reject",
                                        "Reject",
                                        PermissionOptionKind::RejectOnce,
                                    ),
                                ],
                            ))
                            .block_task()
                            .await
                            .unwrap();
                        if let RequestPermissionOutcome::Selected(sel) = perm_resp.outcome {
                            *edit_rej.lock().await = sel.option_id.0.as_ref() == "reject";
                        }

                        // Emit a ToolCall + Thought + Message.
                        let _ = cx_bg.send_notification(SessionNotification::new(
                            sid.clone(),
                            SessionUpdate::ToolCall(
                                ToolCall::new(ToolCallId::new("inspect-1"), "Inspect hello.txt")
                                    .kind(ToolKind::Read)
                                    .status(ToolCallStatus::Completed),
                            ),
                        ));
                        let _ = cx_bg.send_notification(SessionNotification::new(
                            sid.clone(),
                            SessionUpdate::AgentThoughtChunk(ContentChunk::new(
                                ContentBlock::from("Checking hello.txt..."),
                            )),
                        ));
                        let _ = cx_bg.send_notification(SessionNotification::new(
                            sid,
                            SessionUpdate::AgentMessageChunk(ContentChunk::new(
                                ContentBlock::from("Looks good!"),
                            )),
                        ));

                        responder.respond(PromptResponse::new(StopReason::EndTurn))
                    })
                },
                on_receive_request!(),
            )
            .on_receive_notification(
                async move |_notif: CancelNotification, _cx| Ok(()),
                on_receive_notification!(),
            )
            .connect_to(ByteStreams::new(child_write.compat_write(), child_read.compat()))
            .await
    });

    let bridge = Arc::new(RecordingTestBridge::with_caps(
        ClientCapabilities::new().fs(
            FileSystemCapabilities::new()
                .read_text_file(true)
                .write_text_file(true),
        ),
    ));

    let endpoint = ModelEndpointConfig {
        model: "gpt-5.3-codex".to_string(),
        provider: ProviderKind::CodexAcp,
        api_key: None,
        base_url: None,
        acp_command: None,
        acp_args: Vec::new(),
        acp_auth_method: None,
    };

    let session = ChildAcpSession::connect_streams(
        ChildConnectParams {
            role: ChildRole::Reviewer,
            endpoint,
            outer_session_id: SessionId::new("outer-1"),
            cwd: dir.path().to_path_buf(),
            additional_directories: Vec::new(),
            bridge: bridge.clone(),
            yolo_mode: true,
            reviewer_can_run_tests: false,
            resume_session_id: None,
            status_msg_id: None,
            cancel: CancellationToken::new(),
        },
        client_write,
        client_read,
        None,
    )
    .await
    .expect("child ACP connect should succeed");

    assert_eq!(session.child_session_id(), "child-rev-1");

    // Verify Reviewer automatically selected read-only mode AND matched model prefix!
    {
        let chosen = selected_configs.lock().await;
        assert_eq!(chosen.get("mode").map(String::as_str), Some("read-only"));
        assert_eq!(
            chosen.get("model").map(String::as_str),
            Some("gpt-5.3-codex/high")
        );
    }

    let out = session
        .prompt(
            vec![ContentBlock::from("Review hello.txt")],
            ChildTurnContext {
                outer_session_id: SessionId::new("outer-1"),
                bridge: bridge.clone(),
                msg_id: MessageId::new("rev-msg"),
                thought_msg_id: MessageId::new("rev-thought"),
                tool_prefix: "r1-rev".to_string(),
                yolo_mode: true,
                reviewer_can_run_tests: false,
                forbid_mutations: false,
                cancel: CancellationToken::new(),
            },
        )
        .await
        .expect("prompt should complete");

    assert_eq!(out.stop_reason, StopReason::EndTurn);
    assert_eq!(out.text, "Looks good!");
    assert!(*write_rejected.lock().await, "Reviewer fs/write_text_file must be rejected");
    assert!(*edit_perm_rejected.lock().await, "Reviewer Edit permission must be auto-rejected");
    // File on disk must remain untouched!
    assert_eq!(std::fs::read_to_string(&sample_file).unwrap(), "initial content\n");

    // Verify outer bridge received prefixed ToolCall, Thought, and Message updates!
    let updates = bridge.updates.lock().await;
    assert!(updates.iter().any(|u| matches!(
        u,
        SessionUpdate::ToolCall(tc) if tc.tool_call_id.0.as_ref() == "r1-rev-inspect-1"
    )));
    assert!(updates.iter().any(|u| matches!(u, SessionUpdate::AgentThoughtChunk(_))));
    assert!(updates.iter().any(|u| matches!(u, SessionUpdate::AgentMessageChunk(_))));

    session.shutdown();
    let _ = child_server.await;
}

/// Real subprocess ACP-over-ACP end-to-end test: runs a full 2-round Implementer <-> Reviewer loop
/// spawning actual stdio child ACP v1 processes, verifying:
/// - subscription env hygiene (`OPENAI_API_KEY` stripped for `CodexAcp`)
/// - persistent child session reuse across rounds (1 `session/new` per role)
/// - file edits via `fs/write_text_file` captured into ground-truth diff
/// - Reviewer prose with `{braces}` + fenced JSON verdict parsing and retry
/// - mid-turn cancellation forwarding `session/cancel` to child process
#[tokio::test]
async fn subprocess_acp_over_acp_two_round_pingpong_and_cancel() {
    // Check python3 availability (present on macOS/Linux dev/CI machines).
    let py_ok = std::process::Command::new("python3")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success());
    if !py_ok {
        return;
    }

    let workspace = TempDir::new().unwrap();
    let scripts_dir = TempDir::new().unwrap();
    let child_script = scripts_dir.path().join("mock_acp_child.py");

    // Minimal compliant ACP v1 child script supporting Implementer, Reviewer, and Cancel modes.
    let script_src = r#"#!/usr/bin/env python3
import json, os, sys, time

role = sys.argv[1]  # "impl" | "rev" | "slow"
state_file = sys.argv[2]
turn_count = 0
new_session_count = 0
req_id_counter = 100

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

def send_request(method, params):
    global req_id_counter
    req_id_counter += 1
    rid = req_id_counter
    send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
    while True:
        line = sys.stdin.readline()
        if not line:
            return None
        msg = json.loads(line)
        if msg.get("id") == rid:
            return msg

for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    method = msg.get("method")
    rid = msg.get("id")

    if method == "initialize":
        send({
            "jsonrpc": "2.0",
            "id": rid,
            "result": {
                "protocolVersion": 1,
                "agentInfo": {"name": f"mock-{role}", "version": "0.1.0"},
                "authMethods": [],
                "agentCapabilities": {
                    "loadSession": False,
                    "sessionCapabilities": {}
                }
            }
        })
    elif method == "session/new":
        new_session_count += 1
        cwd = msg["params"]["cwd"]
        with open(state_file, "w") as f:
            json.dump({
                "new_sessions": new_session_count,
                "has_openai_key": "OPENAI_API_KEY" in os.environ,
                "cwd": cwd,
            }, f)
        send({
            "jsonrpc": "2.0",
            "id": rid,
            "result": {"sessionId": f"{role}-sess-{new_session_count}"}
        })
    elif method == "session/prompt":
        turn_count += 1
        sid = msg["params"]["sessionId"]

        if role == "slow":
            # Wait for session/cancel notification.
            cancelled = False
            start = time.time()
            while time.time() - start < 5.0:
                line = sys.stdin.readline()
                if not line:
                    break
                n = json.loads(line)
                if n.get("method") == "session/cancel":
                    cancelled = True
                    break
            send({
                "jsonrpc": "2.0",
                "id": rid,
                "result": {"stopReason": "cancelled" if cancelled else "end_turn"}
            })
            continue

        if role == "impl":
            with open(state_file) as f:
                st = json.load(f)
            target = os.path.join(st["cwd"], "app.txt")
            if turn_count == 3:
                # Post-approval final output turn: verify fs/write_text_file is blocked!
                write_attempt = send_request("fs/write_text_file", {
                    "sessionId": sid,
                    "path": target,
                    "content": "unreviewed post-approval mutation\n",
                })
                st["finalize_write_blocked"] = "error" in (write_attempt or {})
                with open(state_file, "w") as f:
                    json.dump(st, f)
                send({
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "sessionId": sid,
                        "update": {
                            "sessionUpdate": "agent_message_chunk",
                            "content": {"type": "text", "text": "CLEAN FINAL AGREED OUTPUT: app.txt updated to v2 fixed."}
                        }
                    }
                })
                send({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": "end_turn"}})
                continue

            content = "v1 buggy\n" if turn_count == 1 else "v2 fixed\n"
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "tool_call",
                        "toolCallId": f"write-{turn_count}",
                        "title": "Write app.txt",
                        "kind": "edit",
                        "status": "completed"
                    }
                }
            })
            send_request("fs/write_text_file", {
                "sessionId": sid,
                "path": target,
                "content": content,
            })
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": f"Implemented version {turn_count}."}
                    }
                }
            })
            send({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": "end_turn"}})

        elif role == "rev":
            if turn_count == 1:
                # Prose with braces before fenced JSON block to test robust extraction!
                text = (
                    "Checked code snippet `fn main() { return; }`.\n\n"
                    "```json\n"
                    + json.dumps({
                        "verdict": "CHANGES_REQUESTED",
                        "summary": "v1 is buggy; please fix to v2.",
                        "blocking_issues": [{
                            "file": "app.txt",
                            "line": 1,
                            "severity": "high",
                            "description": "Contains v1 buggy instead of v2 fixed",
                            "suggested_fix": "Replace with v2 fixed"
                        }],
                        "non_blocking_notes": []
                    })
                    + "\n```"
                )
            elif turn_count == 2:
                # Deliberately omit JSON on first pass of round 2 to verify automatic retry!
                text = "Everything looks much better now, nice fix!"
            else:
                # Retry pass returns the structured approval JSON.
                text = "```json\n" + json.dumps({
                    "verdict": "APPROVED",
                    "summary": "v2 fixed verified in workspace diff.",
                    "blocking_issues": [],
                    "non_blocking_notes": ["Clean change"]
                }) + "\n```"

            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": text}
                    }
                }
            })
            send({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": "end_turn"}})
"#;
    std::fs::write(&child_script, script_src).unwrap();

    let impl_state = scripts_dir.path().join("impl_state.json");
    let rev_state = scripts_dir.path().join("rev_state.json");

    let cfg = AgentConfig {
        implementer: ModelEndpointConfig {
            model: "default".to_string(),
            provider: ProviderKind::Acp,
            api_key: None,
            base_url: None,
            acp_command: Some("python3".to_string()),
            acp_args: vec![
                child_script.to_string_lossy().to_string(),
                "impl".to_string(),
                impl_state.to_string_lossy().to_string(),
            ],
            acp_auth_method: None,
        },
        reviewer: ModelEndpointConfig {
            model: "default".to_string(),
            provider: ProviderKind::CodexAcp,
            api_key: None,
            base_url: None,
            acp_command: Some("python3".to_string()),
            acp_args: vec![
                child_script.to_string_lossy().to_string(),
                "rev".to_string(),
                rev_state.to_string_lossy().to_string(),
            ],
            acp_auth_method: None,
        },
        max_review_rounds: ReviewRoundLimit::Finite(4),
        yolo_mode: true,
        ..Default::default()
    };

    let bridge = Arc::new(RecordingTestBridge::with_caps(
        ClientCapabilities::new().fs(
            FileSystemCapabilities::new()
                .read_text_file(true)
                .write_text_file(true),
        ),
    ));
    let pool = Arc::new(ChildSessionPool::new());
    let factory = Arc::new(DefaultLlmClientFactory::new("approve_round_1"));

    let orch = DualModelOrchestrator::new(
        SessionId::new("outer-subproc-1"),
        workspace.path().to_path_buf(),
        cfg,
        bridge.clone(),
        Arc::new(Mutex::new(PermissionPolicy::default())),
        factory.clone(),
    )
    .with_child_pool(pool.clone());

    let mut histories = ConversationHistories::default();
    let cancel = CancellationToken::new();
    let outcome = orch
        .run_turn(
            &[ContentBlock::from("Write app.txt cleanly")],
            &mut histories,
            &cancel,
        )
        .await
        .expect("2-round child ACP ping-pong should succeed");

    assert_eq!(outcome.stop_reason, StopReason::EndTurn);
    assert_eq!(outcome.rounds_completed, 2);
    assert_eq!(outcome.final_verdict, Some(ReviewVerdict::Approved));
    assert_eq!(
        std::fs::read_to_string(workspace.path().join("app.txt")).unwrap(),
        "v2 fixed\n"
    );
    assert_eq!(
        histories.child_implementer_session_id.as_deref(),
        Some("impl-sess-1")
    );
    assert_eq!(
        histories.child_reviewer_session_id.as_deref(),
        Some("rev-sess-1")
    );

    // Verify each child created only 1 session (reused across both rounds!) and CodexAcp stripped OPENAI_API_KEY.
    let impl_st: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&impl_state).unwrap()).unwrap();
    let rev_st: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&rev_state).unwrap()).unwrap();
    assert_eq!(impl_st["new_sessions"], 1);
    assert_eq!(impl_st["finalize_write_blocked"], true);
    assert_eq!(rev_st["new_sessions"], 1);
    assert_eq!(rev_st["has_openai_key"], false);

    // Verify prefixed child ToolCalls AND clean final Implementer output were forwarded to Zed!
    let updates = bridge.updates.lock().await;
    assert!(updates.iter().any(|u| matches!(
        u,
        SessionUpdate::ToolCall(tc) if tc.tool_call_id.0.as_ref() == "r1-impl-write-1"
    )));
    assert!(updates.iter().any(|u| matches!(
        u,
        SessionUpdate::ToolCall(tc) if tc.tool_call_id.0.as_ref() == "r2-impl-write-2"
    )));
    let combined_text: String = updates
        .iter()
        .filter_map(|u| match u {
            SessionUpdate::AgentMessageChunk(c) => match &c.content {
                ContentBlock::Text(t) => Some(t.text.as_str()),
                _ => None,
            },
            _ => None,
        })
        .collect();
    assert!(combined_text.contains("### Final Approved Output"));
    assert!(combined_text.contains("CLEAN FINAL AGREED OUTPUT: app.txt updated to v2 fixed."));

    // Verify Direct mode on a child ACP Implementer does NOT spawn the Reviewer child at all!
    let direct_cfg = AgentConfig {
        implementer: ModelEndpointConfig {
            model: "default".to_string(),
            provider: ProviderKind::Acp,
            api_key: None,
            base_url: None,
            acp_command: Some("python3".to_string()),
            acp_args: vec![
                child_script.to_string_lossy().to_string(),
                "impl".to_string(),
                impl_state.to_string_lossy().to_string(),
            ],
            acp_auth_method: None,
        },
        reviewer: ModelEndpointConfig {
            model: "default".to_string(),
            provider: ProviderKind::Acp,
            api_key: None,
            base_url: None,
            acp_command: Some("/nonexistent/reviewer-must-not-be-spawned".to_string()),
            acp_args: Vec::new(),
            acp_auth_method: None,
        },
        pingpong_enabled: false,
        yolo_mode: true,
        ..Default::default()
    };
    let direct_bridge = Arc::new(RecordingTestBridge::with_caps(
        ClientCapabilities::new().fs(
            FileSystemCapabilities::new()
                .read_text_file(true)
                .write_text_file(true),
        ),
    ));
    let direct_orch = DualModelOrchestrator::new(
        SessionId::new("outer-subproc-1"),
        workspace.path().to_path_buf(),
        direct_cfg,
        direct_bridge.clone(),
        Arc::new(Mutex::new(PermissionPolicy::default())),
        factory.clone(),
    )
    .with_child_pool(pool.clone());
    let direct_out = direct_orch
        .run_turn(
            &[ContentBlock::from("Quick follow-up question in Direct mode")],
            &mut histories,
            &cancel,
        )
        .await
        .expect("Direct mode must succeed without spawning Reviewer child");
    assert_eq!(direct_out.stop_reason, StopReason::EndTurn);
    assert_eq!(direct_out.rounds_completed, 0);
    assert_eq!(direct_out.final_verdict, None);
    let direct_text: String = direct_bridge
        .updates
        .lock()
        .await
        .iter()
        .filter_map(|u| match u {
            SessionUpdate::AgentMessageChunk(c) => match &c.content {
                ContentBlock::Text(t) => Some(t.text.as_str()),
                _ => None,
            },
            _ => None,
        })
        .collect();
    assert!(direct_text.contains("[Implementer: acp · Direct]"));

    pool.shutdown_all().await;

    // Now test mid-turn cancellation forwarding `session/cancel` to a slow child ACP process.
    let slow_state = scripts_dir.path().join("slow_state.json");
    let slow_cfg = AgentConfig {
        implementer: ModelEndpointConfig {
            model: "default".to_string(),
            provider: ProviderKind::Acp,
            api_key: None,
            base_url: None,
            acp_command: Some("python3".to_string()),
            acp_args: vec![
                child_script.to_string_lossy().to_string(),
                "slow".to_string(),
                slow_state.to_string_lossy().to_string(),
            ],
            acp_auth_method: None,
        },
        reviewer: ModelEndpointConfig {
            model: "mock-reviewer".to_string(),
            provider: ProviderKind::Mock,
            api_key: None,
            base_url: None,
            acp_command: None,
            acp_args: Vec::new(),
            acp_auth_method: None,
        },
        ..Default::default()
    };

    let slow_pool = Arc::new(ChildSessionPool::new());
    let slow_orch = DualModelOrchestrator::new(
        SessionId::new("outer-cancel-1"),
        workspace.path().to_path_buf(),
        slow_cfg,
        Arc::new(RecordingTestBridge::default()),
        Arc::new(Mutex::new(PermissionPolicy::default())),
        factory,
    )
    .with_child_pool(slow_pool.clone());

    let cancel2 = CancellationToken::new();
    let cancel2_trigger = cancel2.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(200)).await;
        cancel2_trigger.cancel();
    });

    let mut slow_hist = ConversationHistories::default();
    let cancel_outcome = tokio::time::timeout(
        Duration::from_secs(3),
        slow_orch.run_turn(&[ContentBlock::from("Slow task")], &mut slow_hist, &cancel2),
    )
    .await
    .expect("child ACP cancel must complete promptly")
    .expect("cancel outcome should return Ok(Cancelled)");
    assert_eq!(cancel_outcome.stop_reason, StopReason::Cancelled);
    slow_pool.shutdown_all().await;
}

/// Regression test for `gemini --acp` returning `-32000` ("Gemini API key is missing or not
/// configured.") on `session/new` before `authenticate("oauth-personal")` has been called.
#[tokio::test]
async fn child_acp_auto_authenticates_subscription_oauth_on_auth_required() {
    let dir = TempDir::new().unwrap();
    let (client_io, child_io) = tokio::io::duplex(64 * 1024);
    let (client_read, client_write) = tokio::io::split(client_io);
    let (child_read, child_write) = tokio::io::split(child_io);

    let authed_method = Arc::new(Mutex::new(Option::<String>::None));
    let authed_for_auth = authed_method.clone();
    let authed_for_new = authed_method.clone();

    let child_server = tokio::spawn(async move {
        Agent
            .v1()
            .name("mock-gemini-acp")
            .on_receive_request(
                async move |_req: InitializeRequest, responder, _cx| {
                    responder.respond(
                        InitializeResponse::new(ProtocolVersion::V1).auth_methods(vec![
                            AuthMethod::Agent(AuthMethodAgent::new(
                                "gemini-api-key",
                                "Use Gemini API Key",
                            )),
                            AuthMethod::Agent(AuthMethodAgent::new(
                                "oauth-personal",
                                "Log in with Google",
                            )),
                            AuthMethod::Agent(AuthMethodAgent::new("vertex-ai", "Vertex AI")),
                        ]),
                    )
                },
                on_receive_request!(),
            )
            .on_receive_request(
                async move |req: AuthenticateRequest, responder, _cx| {
                    *authed_for_auth.lock().await = Some(req.method_id.0.to_string());
                    responder.respond(AuthenticateResponse::new())
                },
                on_receive_request!(),
            )
            .on_receive_request(
                async move |_req: NewSessionRequest, responder, _cx| {
                    if authed_for_new.lock().await.as_deref() == Some("oauth-personal") {
                        responder.respond(NewSessionResponse::new(SessionId::new("gemini-sub-1")))
                    } else {
                        responder.respond_with_error(
                            Error::new(
                                ErrorCode::from(-32000),
                                "Gemini API key is missing or not configured.",
                            ),
                        )
                    }
                },
                on_receive_request!(),
            )
            .connect_to(ByteStreams::new(child_write.compat_write(), child_read.compat()))
            .await
    });

    let bridge = Arc::new(RecordingTestBridge::default());
    let endpoint = ModelEndpointConfig {
        model: "default".to_string(),
        provider: ProviderKind::GeminiAcp,
        api_key: None,
        base_url: None,
        acp_command: None,
        acp_args: Vec::new(),
        acp_auth_method: None,
    };

    let session = ChildAcpSession::connect_streams(
        ChildConnectParams {
            role: ChildRole::Implementer,
            endpoint,
            outer_session_id: SessionId::new("outer-auth-1"),
            cwd: dir.path().to_path_buf(),
            additional_directories: Vec::new(),
            bridge: bridge.clone(),
            yolo_mode: false,
            reviewer_can_run_tests: false,
            resume_session_id: None,
            status_msg_id: Some(MessageId::new("status-1")),
            cancel: CancellationToken::new(),
        },
        client_write,
        client_read,
        None,
    )
    .await
    .expect("child ACP should auto-authenticate via oauth-personal and succeed");

    assert_eq!(session.child_session_id(), "gemini-sub-1");
    assert_eq!(
        authed_method.lock().await.as_deref(),
        Some("oauth-personal")
    );
    // Verify a helpful status note was streamed to Zed during authenticate.
    let updates = bridge.updates.lock().await;
    assert!(updates.iter().any(|u| match u {
        SessionUpdate::AgentMessageChunk(c) => match &c.content {
            ContentBlock::Text(t) => t.text.contains("oauth-personal"),
            _ => false,
        },
        _ => false,
    }));

    session.shutdown();
    let _ = child_server.await;
}
