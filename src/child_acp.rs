use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use agent_client_protocol::schema::ProtocolVersion;
use agent_client_protocol::v1::schema::{
    AuthMethod, AuthMethodId, AuthenticateRequest, CancelNotification, ClientCapabilities,
    ContentBlock, ContentChunk, CreateTerminalRequest, FileSystemCapabilities, Implementation,
    InitializeRequest, KillTerminalRequest, MessageId, NewSessionRequest, PermissionOption,
    PermissionOptionId, PermissionOptionKind, PromptRequest, ReadTextFileRequest,
    ReadTextFileResponse, ReleaseTerminalRequest, RequestPermissionOutcome,
    RequestPermissionRequest, RequestPermissionResponse, ResumeSessionRequest,
    SelectedPermissionOutcome, SessionConfigKind, SessionConfigOption,
    SessionConfigOptionCategory, SessionConfigSelectOptions, SessionId, SessionNotification,
    SessionUpdate, SetSessionConfigOptionRequest, StopReason, TerminalOutputRequest, ToolCallId,
    ToolKind, WaitForTerminalExitRequest, WriteTextFileRequest, WriteTextFileResponse,
};
use agent_client_protocol::{
    ByteStreams, Client, Error, ErrorCode, on_receive_notification, on_receive_request,
};
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWrite, BufReader};
use tokio::process::Command;
use tokio::sync::{Mutex, mpsc, oneshot};
use tokio_util::compat::{TokioAsyncReadCompatExt, TokioAsyncWriteCompatExt};
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, warn};

use crate::acp_bridge::AcpClientBridge;
use crate::config::{ModelEndpointConfig, ProviderKind};
use crate::tools::{CommandExecutionRecord, RecordedFileEdit, resolve_workspace_path_with_roots};

const CANCEL_GRACE_TIMEOUT: Duration = Duration::from_secs(4);
/// Generous handshake timeout so first-time `npx` downloads and interactive browser OAuth logins
/// (`gemini --acp` / `codex-acp`) have time to finish while still respecting `cancel`.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(180);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChildRole {
    Implementer,
    Reviewer,
}

impl ChildRole {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Implementer => "impl",
            Self::Reviewer => "rev",
        }
    }
}

/// Dynamic per-round context installed while a child ACP prompt turn is running.
pub struct ChildTurnContext {
    pub outer_session_id: SessionId,
    pub bridge: Arc<dyn AcpClientBridge>,
    pub msg_id: MessageId,
    pub thought_msg_id: MessageId,
    pub tool_prefix: String,
    pub yolo_mode: bool,
    pub reviewer_can_run_tests: bool,
    /// When true (e.g. post-approval final presentation step), block all file writes and commands.
    pub forbid_mutations: bool,
    pub cancel: CancellationToken,
}

/// Output captured from one child ACP prompt turn.
#[derive(Debug, Clone)]
pub struct ChildTurnOutput {
    pub text: String,
    pub stop_reason: StopReason,
    pub recorded_edits: Vec<RecordedFileEdit>,
    pub command_records: Vec<CommandExecutionRecord>,
}

/// Parameters required to connect a child ACP subprocess.
pub struct ChildConnectParams {
    pub role: ChildRole,
    pub endpoint: ModelEndpointConfig,
    pub outer_session_id: SessionId,
    pub cwd: PathBuf,
    pub additional_directories: Vec<PathBuf>,
    pub bridge: Arc<dyn AcpClientBridge>,
    pub yolo_mode: bool,
    pub reviewer_can_run_tests: bool,
    pub resume_session_id: Option<String>,
    /// Optional outer message ID where brief authentication progress notes can be streamed.
    pub status_msg_id: Option<MessageId>,
    /// Cancellation token allowing the user to abort startup / interactive browser OAuth immediately.
    pub cancel: CancellationToken,
}

struct ActiveTurnState {
    ctx: ChildTurnContext,
    accumulated_text: String,
    recorded_edits: Vec<RecordedFileEdit>,
    command_records: Vec<CommandExecutionRecord>,
}

struct ConnectedInfo {
    child_session_id: String,
    was_resumed: bool,
}

enum ChildCommand {
    Prompt {
        prompt: Vec<ContentBlock>,
        turn_ctx: ChildTurnContext,
        reply: oneshot::Sender<Result<ChildTurnOutput, String>>,
    },
    SetModel {
        model: String,
        reply: oneshot::Sender<Result<(), String>>,
    },
    Shutdown,
}

/// Live ACP-over-ACP client connection to a single child agent subprocess (e.g. `codex-acp`,
/// `claude-agent-acp`, `gemini --acp`, or a custom ACP v1 binary).
pub struct ChildAcpSession {
    role: ChildRole,
    provider: ProviderKind,
    child_session_id: String,
    was_resumed: bool,
    cmd_tx: mpsc::UnboundedSender<ChildCommand>,
    alive: Arc<AtomicBool>,
    driver_handle: tokio::task::JoinHandle<()>,
}

impl Drop for ChildAcpSession {
    fn drop(&mut self) {
        let _ = self.cmd_tx.send(ChildCommand::Shutdown);
        self.driver_handle.abort();
    }
}

impl ChildAcpSession {
    /// Spawn a child ACP process over stdio and complete `initialize` + `session/new` (or `session/resume`).
    pub async fn connect(params: ChildConnectParams) -> Result<Self, String> {
        let (program, args) = params.endpoint.resolve_acp_launch()?;
        info!(
            role = params.role.as_str(),
            provider = params.endpoint.provider.as_str(),
            program = %program,
            args = ?args,
            cwd = %params.cwd.display(),
            "Spawning child ACP agent"
        );

        let mut cmd = Command::new(&program);
        cmd.args(&args)
            .current_dir(&params.cwd)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        // Keep subscription CLIs on their local OAuth/subscription login by default so shell API
        // keys don't accidentally burn API credits. Explicit IMPLEMENTER_API_KEY / REVIEWER_API_KEY
        // still overrides if desired.
        let inherit_api_key = std::env::var("PINGPONG_ACP_INHERIT_API_KEY")
            .ok()
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
            .unwrap_or(false);

        match params.endpoint.provider {
            ProviderKind::CodexAcp => {
                if let Some(key) = &params.endpoint.api_key {
                    cmd.env("OPENAI_API_KEY", key);
                } else if !inherit_api_key {
                    cmd.env_remove("OPENAI_API_KEY");
                    cmd.env_remove("CODEX_API_KEY");
                }
            }
            ProviderKind::ClaudeAcp => {
                if let Some(key) = &params.endpoint.api_key {
                    cmd.env("ANTHROPIC_API_KEY", key);
                } else if !inherit_api_key {
                    cmd.env_remove("ANTHROPIC_API_KEY");
                }
            }
            ProviderKind::AntigravityAcp | ProviderKind::GeminiAcp => {
                if let Some(key) = &params.endpoint.api_key {
                    cmd.env("GEMINI_API_KEY", key);
                } else if !inherit_api_key {
                    cmd.env_remove("GEMINI_API_KEY");
                    cmd.env_remove("GOOGLE_API_KEY");
                }
            }
            ProviderKind::Acp => {
                if let Some(key) = &params.endpoint.api_key {
                    cmd.env("ACP_API_KEY", key);
                }
            }
            _ => {}
        }

        let mut child = cmd.spawn().map_err(|err| {
            if err.kind() == std::io::ErrorKind::NotFound {
                format!(
                    "failed to launch child ACP agent `{program}`: executable not found. {}",
                    params.endpoint.provider.login_hint()
                )
            } else {
                format!("failed to launch child ACP agent `{program}`: {err}")
            }
        })?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| format!("child ACP agent `{program}` stdin unavailable"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| format!("child ACP agent `{program}` stdout unavailable"))?;

        if let Some(stderr) = child.stderr.take() {
            let role_str = params.role.as_str();
            let prov_str = params.endpoint.provider.as_str();
            tokio::spawn(async move {
                let mut reader = BufReader::new(stderr).lines();
                while let Ok(Some(line)) = reader.next_line().await {
                    let trimmed = line.trim();
                    if !trimmed.is_empty() {
                        debug!(
                            role = role_str,
                            provider = prov_str,
                            child_stderr = %trimmed,
                            "Child ACP stderr"
                        );
                    }
                }
            });
        }

        Self::connect_streams(params, stdin, stdout, Some(child)).await
    }

    /// Connect over arbitrary async read/write streams (used by both stdio subprocesses and
    /// in-process unit/integration tests).
    pub async fn connect_streams<W, R>(
        params: ChildConnectParams,
        write_to_child: W,
        read_from_child: R,
        child_guard: Option<tokio::process::Child>,
    ) -> Result<Self, String>
    where
        W: AsyncWrite + Unpin + Send + 'static,
        R: AsyncRead + Unpin + Send + 'static,
    {
        let role = params.role;
        let provider = params.endpoint.provider;
        let requested_model = params.endpoint.model.clone();
        let explicit_auth_method = params.endpoint.acp_auth_method.clone();
        let has_explicit_api_key = params
            .endpoint
            .api_key
            .as_deref()
            .is_some_and(|k| !k.trim().is_empty());
        let cwd = params.cwd.clone();
        let additional_directories = params.additional_directories.clone();
        let outer_caps = params.bridge.client_capabilities();
        let outer_session_id = params.outer_session_id.clone();
        let outer_bridge_for_init = params.bridge.clone();
        let auth_status_bridge = params.bridge.clone();
        let auth_status_sid = params.outer_session_id.clone();
        let auth_status_msg_id = params.status_msg_id.clone();
        let connect_cancel = params.cancel.clone();
        let default_yolo = params.yolo_mode;
        let default_rev_tests = params.reviewer_can_run_tests;
        let resume_id = params.resume_session_id.clone();

        let active_turn: Arc<Mutex<Option<ActiveTurnState>>> = Arc::new(Mutex::new(None));
        let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel::<ChildCommand>();
        let (init_tx, init_rx) = oneshot::channel::<Result<ConnectedInfo, String>>();
        let alive = Arc::new(AtomicBool::new(true));
        let alive_for_task = alive.clone();

        // Shared immutable context for child-to-client requests (fs/terminal/permissions).
        let req_cwd = cwd.clone();
        let req_additional = additional_directories.clone();

        let notif_turn = active_turn.clone();
        let perm_turn = active_turn.clone();
        let read_turn = active_turn.clone();
        let read_cwd = req_cwd.clone();
        let read_additional = req_additional.clone();
        let read_fallback_bridge = outer_bridge_for_init.clone();
        let read_fallback_sid = outer_session_id.clone();

        let write_turn = active_turn.clone();
        let write_cwd = req_cwd.clone();
        let write_additional = req_additional.clone();
        let write_fallback_bridge = outer_bridge_for_init.clone();
        let write_fallback_sid = outer_session_id.clone();

        let term_create_turn = active_turn.clone();
        let term_create_bridge = outer_bridge_for_init.clone();
        let term_create_sid = outer_session_id.clone();
        let term_out_turn = active_turn.clone();
        let term_out_bridge = outer_bridge_for_init.clone();
        let term_out_sid = outer_session_id.clone();
        let term_wait_turn = active_turn.clone();
        let term_wait_bridge = outer_bridge_for_init.clone();
        let term_wait_sid = outer_session_id.clone();
        let term_kill_bridge = outer_bridge_for_init.clone();
        let term_kill_sid = outer_session_id.clone();
        let term_rel_bridge = outer_bridge_for_init.clone();
        let term_rel_sid = outer_session_id.clone();

        let driver_handle = tokio::spawn(async move {
            let _child_process = child_guard;
            let init_tx_shared = Arc::new(std::sync::Mutex::new(Some(init_tx)));
            let init_tx_inner = init_tx_shared.clone();
            let alive_inner = alive_for_task.clone();

            let res = Client
                .v1()
                .name(format!("pingpong-acp-{}", role.as_str()))
                .on_receive_notification(
                    async move |notif: SessionNotification, _cx| {
                        let forward_job = {
                            let mut guard = notif_turn.lock().await;
                            let Some(state) = guard.as_mut() else {
                                return Ok(());
                            };
                            translate_child_notification(state, notif.update)
                        };
                        if let Some((bridge, outer_sid, translated)) = forward_job {
                            let _ = bridge.send_update(&outer_sid, translated).await;
                        }
                        Ok(())
                    },
                    on_receive_notification!(),
                )
                .on_receive_request(
                    async move |req: RequestPermissionRequest, responder, cx| {
                        let perm_turn = perm_turn.clone();
                        cx.spawn(async move {
                            let snapshot = {
                                let guard = perm_turn.lock().await;
                                guard.as_ref().map(|s| {
                                    (
                                        s.ctx.bridge.clone(),
                                        s.ctx.outer_session_id.clone(),
                                        s.ctx.tool_prefix.clone(),
                                        s.ctx.yolo_mode,
                                        s.ctx.reviewer_can_run_tests,
                                        s.ctx.forbid_mutations,
                                        s.ctx.cancel.clone(),
                                    )
                                })
                            };

                            let Some((
                                bridge,
                                outer_sid,
                                tool_prefix,
                                yolo_mode,
                                reviewer_can_run_tests,
                                forbid_mutations,
                                cancel,
                            )) = snapshot
                            else {
                                let _ = responder.respond(RequestPermissionResponse::new(
                                    RequestPermissionOutcome::Cancelled,
                                ));
                                return Ok(());
                            };

                            let effective_role = if forbid_mutations {
                                ChildRole::Reviewer
                            } else {
                                role
                            };
                            let effective_rev_tests = if forbid_mutations {
                                false
                            } else {
                                reviewer_can_run_tests
                            };
                            let decision = decide_child_permission(
                                effective_role,
                                &req,
                                yolo_mode,
                                effective_rev_tests,
                            );

                            let response = match decision {
                                PermissionDecision::Auto(outcome) => {
                                    RequestPermissionResponse::new(outcome)
                                }
                                PermissionDecision::ForwardToClient => {
                                    let mut forwarded = req;
                                    forwarded.session_id = outer_sid;
                                    forwarded.tool_call.tool_call_id = ToolCallId::new(format!(
                                        "{tool_prefix}-{}",
                                        forwarded.tool_call.tool_call_id.0
                                    ));
                                    match bridge.request_permission(forwarded, &cancel).await {
                                        Ok(resp) => resp,
                                        Err(err) => {
                                            warn!(error = %err, "Failed forwarding child permission request to Zed");
                                            RequestPermissionResponse::new(
                                                RequestPermissionOutcome::Cancelled,
                                            )
                                        }
                                    }
                                }
                            };
                            let _ = responder.respond(response);
                            Ok(())
                        })
                    },
                    on_receive_request!(),
                )
                .on_receive_request(
                    async move |req: ReadTextFileRequest, responder, cx| {
                        let read_turn = read_turn.clone();
                        let read_cwd = read_cwd.clone();
                        let read_additional = read_additional.clone();
                        let fallback_bridge = read_fallback_bridge.clone();
                        let fallback_sid = read_fallback_sid.clone();
                        cx.spawn(async move {
                            let resolved = match resolve_workspace_path_with_roots(
                                &read_cwd,
                                &read_additional,
                                &req.path.to_string_lossy(),
                            ) {
                                Ok(p) => p,
                                Err(msg) => {
                                    let _ = responder
                                        .respond_with_error(Error::invalid_params().data(msg));
                                    return Ok(());
                                }
                            };

                            let (bridge, outer_sid, cancel) = {
                                let guard = read_turn.lock().await;
                                if let Some(s) = guard.as_ref() {
                                    (
                                        s.ctx.bridge.clone(),
                                        s.ctx.outer_session_id.clone(),
                                        s.ctx.cancel.clone(),
                                    )
                                } else {
                                    (fallback_bridge, fallback_sid, CancellationToken::new())
                                }
                            };

                            if bridge.client_capabilities().fs.read_text_file {
                                let mut fwd = ReadTextFileRequest::new(outer_sid, resolved);
                                if let Some(line) = req.line {
                                    fwd = fwd.line(line);
                                }
                                if let Some(limit) = req.limit {
                                    fwd = fwd.limit(limit);
                                }
                                match bridge.read_text_file(fwd, &cancel).await {
                                    Ok(resp) => {
                                        let _ = responder.respond(resp);
                                    }
                                    Err(err) => {
                                        let _ = responder.respond_with_error(err);
                                    }
                                }
                            } else {
                                match tokio::fs::read_to_string(&resolved).await {
                                    Ok(content) => {
                                        let sliced = slice_lines(&content, req.line, req.limit);
                                        let _ = responder.respond(ReadTextFileResponse::new(sliced));
                                    }
                                    Err(err) => {
                                        let _ = responder.respond_with_error(
                                            Error::internal_error().data(err.to_string()),
                                        );
                                    }
                                }
                            }
                            Ok(())
                        })
                    },
                    on_receive_request!(),
                )
                .on_receive_request(
                    async move |req: WriteTextFileRequest, responder, cx| {
                        if role == ChildRole::Reviewer {
                            return responder.respond_with_error(
                                Error::invalid_params()
                                    .data("Permission denied: Reviewer is strictly read-only"),
                            );
                        }
                        let write_turn = write_turn.clone();
                        let write_cwd = write_cwd.clone();
                        let write_additional = write_additional.clone();
                        let fallback_bridge = write_fallback_bridge.clone();
                        let fallback_sid = write_fallback_sid.clone();
                        cx.spawn(async move {
                            let resolved = match resolve_workspace_path_with_roots(
                                &write_cwd,
                                &write_additional,
                                &req.path.to_string_lossy(),
                            ) {
                                Ok(p) => p,
                                Err(msg) => {
                                    let _ = responder
                                        .respond_with_error(Error::invalid_params().data(msg));
                                    return Ok(());
                                }
                            };

                            let (bridge, outer_sid, forbid_mutations, cancel) = {
                                let guard = write_turn.lock().await;
                                if let Some(s) = guard.as_ref() {
                                    (
                                        s.ctx.bridge.clone(),
                                        s.ctx.outer_session_id.clone(),
                                        s.ctx.forbid_mutations,
                                        s.ctx.cancel.clone(),
                                    )
                                } else {
                                    (
                                        fallback_bridge,
                                        fallback_sid,
                                        false,
                                        CancellationToken::new(),
                                    )
                                }
                            };

                            if forbid_mutations {
                                let _ = responder.respond_with_error(Error::invalid_params().data(
                                    "Permission denied: post-approval final output step is strictly read-only",
                                ));
                                return Ok(());
                            }

                            let old_text = tokio::fs::read_to_string(&resolved).await.ok();
                            let write_res = if bridge.client_capabilities().fs.write_text_file {
                                bridge
                                    .write_text_file(
                                        WriteTextFileRequest::new(
                                            outer_sid,
                                            resolved.clone(),
                                            req.content.clone(),
                                        ),
                                        &cancel,
                                    )
                                    .await
                            } else {
                                if let Some(parent) = resolved.parent() {
                                    let _ = tokio::fs::create_dir_all(parent).await;
                                }
                                tokio::fs::write(&resolved, &req.content)
                                    .await
                                    .map(|()| WriteTextFileResponse::new())
                                    .map_err(|e| Error::internal_error().data(e.to_string()))
                            };

                            match write_res {
                                Ok(resp) => {
                                    let mut guard = write_turn.lock().await;
                                    if let Some(state) = guard.as_mut() {
                                        state.recorded_edits.push(RecordedFileEdit {
                                            path: resolved,
                                            old_text,
                                            new_text: Some(req.content),
                                        });
                                    }
                                    let _ = responder.respond(resp);
                                }
                                Err(err) => {
                                    let _ = responder.respond_with_error(err);
                                }
                            }
                            Ok(())
                        })
                    },
                    on_receive_request!(),
                )
                .on_receive_request(
                    async move |req: CreateTerminalRequest, responder, cx| {
                        let term_turn = term_create_turn.clone();
                        let fallback_bridge = term_create_bridge.clone();
                        let fallback_sid = term_create_sid.clone();
                        cx.spawn(async move {
                            let (bridge, outer_sid, rev_tests, forbid_mutations, cancel) = {
                                let guard = term_turn.lock().await;
                                if let Some(s) = guard.as_ref() {
                                    (
                                        s.ctx.bridge.clone(),
                                        s.ctx.outer_session_id.clone(),
                                        s.ctx.reviewer_can_run_tests,
                                        s.ctx.forbid_mutations,
                                        s.ctx.cancel.clone(),
                                    )
                                } else {
                                    (
                                        fallback_bridge,
                                        fallback_sid,
                                        default_rev_tests,
                                        false,
                                        CancellationToken::new(),
                                    )
                                }
                            };

                            if forbid_mutations {
                                let _ = responder.respond_with_error(Error::invalid_params().data(
                                    "Permission denied: post-approval final output step cannot run terminal commands",
                                ));
                                return Ok(());
                            }

                            if role == ChildRole::Reviewer {
                                if !rev_tests {
                                    let _ = responder.respond_with_error(Error::invalid_params().data(
                                        "Permission denied: Reviewer cannot run terminal commands unless REVIEWER_CAN_RUN_TESTS is enabled",
                                    ));
                                    return Ok(());
                                }
                                let full_cmd = if req.args.is_empty() {
                                    req.command.clone()
                                } else {
                                    format!("{} {}", req.command, req.args.join(" "))
                                };
                                if !is_safe_read_only_command(&full_cmd) {
                                    let _ = responder.respond_with_error(Error::invalid_params().data(
                                        format!("Permission denied: command `{full_cmd}` is not allowed in read-only Reviewer mode"),
                                    ));
                                    return Ok(());
                                }
                            }

                            let mut fwd = req;
                            fwd.session_id = outer_sid;
                            match bridge.create_terminal(fwd, &cancel).await {
                                Ok(resp) => {
                                    let _ = responder.respond(resp);
                                }
                                Err(err) => {
                                    let _ = responder.respond_with_error(err);
                                }
                            }
                            Ok(())
                        })
                    },
                    on_receive_request!(),
                )
                .on_receive_request(
                    async move |mut req: TerminalOutputRequest, responder, cx| {
                        let term_turn = term_out_turn.clone();
                        let fallback_bridge = term_out_bridge.clone();
                        let fallback_sid = term_out_sid.clone();
                        cx.spawn(async move {
                            let (bridge, outer_sid, cancel) = {
                                let guard = term_turn.lock().await;
                                if let Some(s) = guard.as_ref() {
                                    (
                                        s.ctx.bridge.clone(),
                                        s.ctx.outer_session_id.clone(),
                                        s.ctx.cancel.clone(),
                                    )
                                } else {
                                    (fallback_bridge, fallback_sid, CancellationToken::new())
                                }
                            };
                            req.session_id = outer_sid;
                            match bridge.terminal_output(req, &cancel).await {
                                Ok(resp) => {
                                    let _ = responder.respond(resp);
                                }
                                Err(err) => {
                                    let _ = responder.respond_with_error(err);
                                }
                            }
                            Ok(())
                        })
                    },
                    on_receive_request!(),
                )
                .on_receive_request(
                    async move |mut req: WaitForTerminalExitRequest, responder, cx| {
                        let term_turn = term_wait_turn.clone();
                        let fallback_bridge = term_wait_bridge.clone();
                        let fallback_sid = term_wait_sid.clone();
                        cx.spawn(async move {
                            let (bridge, outer_sid, cancel) = {
                                let guard = term_turn.lock().await;
                                if let Some(s) = guard.as_ref() {
                                    (
                                        s.ctx.bridge.clone(),
                                        s.ctx.outer_session_id.clone(),
                                        s.ctx.cancel.clone(),
                                    )
                                } else {
                                    (fallback_bridge, fallback_sid, CancellationToken::new())
                                }
                            };
                            req.session_id = outer_sid;
                            match bridge.wait_for_terminal_exit(req, &cancel).await {
                                Ok(resp) => {
                                    let _ = responder.respond(resp);
                                }
                                Err(err) => {
                                    let _ = responder.respond_with_error(err);
                                }
                            }
                            Ok(())
                        })
                    },
                    on_receive_request!(),
                )
                .on_receive_request(
                    async move |mut req: KillTerminalRequest, responder, cx| {
                        let bridge = term_kill_bridge.clone();
                        let outer_sid = term_kill_sid.clone();
                        cx.spawn(async move {
                            req.session_id = outer_sid;
                            match bridge.kill_terminal(req).await {
                                Ok(resp) => {
                                    let _ = responder.respond(resp);
                                }
                                Err(err) => {
                                    let _ = responder.respond_with_error(err);
                                }
                            }
                            Ok(())
                        })
                    },
                    on_receive_request!(),
                )
                .on_receive_request(
                    async move |mut req: ReleaseTerminalRequest, responder, cx| {
                        let bridge = term_rel_bridge.clone();
                        let outer_sid = term_rel_sid.clone();
                        cx.spawn(async move {
                            req.session_id = outer_sid;
                            match bridge.release_terminal(req).await {
                                Ok(resp) => {
                                    let _ = responder.respond(resp);
                                }
                                Err(err) => {
                                    let _ = responder.respond_with_error(err);
                                }
                            }
                            Ok(())
                        })
                    },
                    on_receive_request!(),
                )
                .connect_with(
                    ByteStreams::new(write_to_child.compat_write(), read_from_child.compat()),
                    async move |cx| {
                        let child_client_caps = build_child_client_capabilities(
                            role,
                            &outer_caps,
                            default_rev_tests,
                        );
                        let init_resp = match cx
                            .send_request(
                                InitializeRequest::new(ProtocolVersion::V1)
                                    .client_info(Implementation::new(
                                        "pingpong-acp",
                                        env!("CARGO_PKG_VERSION"),
                                    ))
                                    .client_capabilities(child_client_caps),
                            )
                            .block_task()
                            .await
                        {
                            Ok(resp) => resp,
                            Err(err) => {
                                if let Some(tx) = init_tx_inner.lock().ok().and_then(|mut g| g.take()) {
                                    let _ = tx.send(Err(format_child_rpc_error(provider, "initialize", &err)));
                                }
                                return Ok(());
                            }
                        };

                        let child_supports_add_dirs = init_resp
                            .agent_capabilities
                            .session_capabilities
                            .additional_directories
                            .is_some();
                        let child_supports_resume = init_resp
                            .agent_capabilities
                            .session_capabilities
                            .resume
                            .is_some();
                        let advertised_auth_methods = init_resp.auth_methods.clone();

                        // If the user configured an explicit ACP auth method, authenticate
                        // proactively before opening a session.
                        let mut authenticated_once = false;
                        if let Some(explicit) = explicit_auth_method.as_deref() {
                            if let Some(method_id) = select_auth_method(
                                provider,
                                Some(explicit),
                                has_explicit_api_key,
                                &advertised_auth_methods,
                            ) {
                                if let Err(msg) = perform_child_authenticate(
                                    &cx,
                                    provider,
                                    &method_id,
                                    &auth_status_bridge,
                                    &auth_status_sid,
                                    auth_status_msg_id.as_ref(),
                                )
                                .await
                                {
                                    if let Some(tx) =
                                        init_tx_inner.lock().ok().and_then(|mut g| g.take())
                                    {
                                        let _ = tx.send(Err(msg));
                                    }
                                    return Ok(());
                                }
                                authenticated_once = true;
                            } else {
                                warn!(
                                    provider = provider.as_str(),
                                    requested = %explicit,
                                    available = ?describe_auth_methods(&advertised_auth_methods),
                                    "Configured ACP auth method not advertised by child; continuing without proactive authenticate"
                                );
                            }
                        }

                        // Open or resume child session. If the child returns AUTH_REQUIRED (-32000)
                        // (e.g. `gemini --acp` needing `authenticate("oauth-personal")` or
                        // `codex-acp` needing `authenticate("chatgpt")`), authenticate once with
                        // the best subscription method and retry cleanly.
                        let (child_session_id, mut child_config_options, was_resumed) = match open_or_resume_child_session(
                            &cx,
                            role,
                            provider,
                            &cwd,
                            &additional_directories,
                            child_supports_add_dirs,
                            child_supports_resume,
                            resume_id.as_deref(),
                        )
                        .await
                        {
                            Ok(opened) => opened,
                            Err((method, err))
                                if !authenticated_once && err.code == ErrorCode::from(-32000) =>
                            {
                                let Some(method_id) = select_auth_method(
                                    provider,
                                    explicit_auth_method.as_deref(),
                                    has_explicit_api_key,
                                    &advertised_auth_methods,
                                ) else {
                                    let available = describe_auth_methods(&advertised_auth_methods);
                                    if let Some(tx) =
                                        init_tx_inner.lock().ok().and_then(|mut g| g.take())
                                    {
                                        let _ = tx.send(Err(format!(
                                            "{} (advertised auth methods: [{}])",
                                            format_child_rpc_error(provider, method, &err),
                                            available.join(", ")
                                        )));
                                    }
                                    return Ok(());
                                };

                                if let Err(msg) = perform_child_authenticate(
                                    &cx,
                                    provider,
                                    &method_id,
                                    &auth_status_bridge,
                                    &auth_status_sid,
                                    auth_status_msg_id.as_ref(),
                                )
                                .await
                                {
                                    if let Some(tx) =
                                        init_tx_inner.lock().ok().and_then(|mut g| g.take())
                                    {
                                        let _ = tx.send(Err(msg));
                                    }
                                    return Ok(());
                                }

                                match open_or_resume_child_session(
                                    &cx,
                                    role,
                                    provider,
                                    &cwd,
                                    &additional_directories,
                                    child_supports_add_dirs,
                                    child_supports_resume,
                                    resume_id.as_deref(),
                                )
                                .await
                                {
                                    Ok(opened) => opened,
                                    Err((retry_method, retry_err)) => {
                                        if let Some(tx) =
                                            init_tx_inner.lock().ok().and_then(|mut g| g.take())
                                        {
                                            let _ = tx.send(Err(format_child_rpc_error(
                                                provider,
                                                retry_method,
                                                &retry_err,
                                            )));
                                        }
                                        return Ok(());
                                    }
                                }
                            }
                            Err((method, err)) => {
                                if let Some(tx) =
                                    init_tx_inner.lock().ok().and_then(|mut g| g.take())
                                {
                                    let _ = tx.send(Err(format_child_rpc_error(
                                        provider, method, &err,
                                    )));
                                }
                                return Ok(());
                            }
                        };

                        // Automatically put a Reviewer child into read-only / plan mode if supported.
                        if role == ChildRole::Reviewer
                            && let Some((cfg_id, val_id)) =
                                find_readonly_mode_option(&child_config_options)
                        {
                            match cx
                                .send_request(SetSessionConfigOptionRequest::new(
                                    child_session_id.clone(),
                                    cfg_id.clone(),
                                    val_id.as_str(),
                                ))
                                .block_task()
                                .await
                            {
                                Ok(resp) => {
                                    info!(
                                        provider = provider.as_str(),
                                        config_id = %cfg_id,
                                        value = %val_id,
                                        "Configured child Reviewer into read-only mode"
                                    );
                                    child_config_options = resp.config_options;
                                }
                                Err(err) => {
                                    debug!(
                                        provider = provider.as_str(),
                                        error = %err,
                                        "Child Reviewer did not accept read-only mode option"
                                    );
                                }
                            }
                        }

                        // Select requested model on the child if it advertises a matching model option.
                        if !requested_model.is_empty()
                            && !requested_model.eq_ignore_ascii_case("default")
                            && !requested_model.eq_ignore_ascii_case("auto")
                            && let Some((cfg_id, val_id)) =
                                find_model_option(&child_config_options, &requested_model)
                        {
                            match cx
                                .send_request(SetSessionConfigOptionRequest::new(
                                    child_session_id.clone(),
                                    cfg_id.clone(),
                                    val_id.as_str(),
                                ))
                                .block_task()
                                .await
                            {
                                Ok(resp) => {
                                    info!(
                                        role = role.as_str(),
                                        provider = provider.as_str(),
                                        model = %val_id,
                                        "Selected model on child ACP agent"
                                    );
                                    child_config_options = resp.config_options;
                                }
                                Err(err) => {
                                    warn!(
                                        role = role.as_str(),
                                        provider = provider.as_str(),
                                        model = %requested_model,
                                        error = %err,
                                        "Child ACP agent rejected model selection; using child default"
                                    );
                                }
                            }
                        }

                        let _ = default_yolo; // per-turn yolo comes from ChildTurnContext
                        if let Some(tx) = init_tx_inner.lock().ok().and_then(|mut g| g.take()) {
                            let _ = tx.send(Ok(ConnectedInfo {
                                child_session_id: child_session_id.0.to_string(),
                                was_resumed,
                            }));
                        }

                        // Command dispatch loop for the lifetime of this child ACP session.
                        while let Some(cmd) = cmd_rx.recv().await {
                            match cmd {
                                ChildCommand::Shutdown => break,
                                ChildCommand::SetModel { model, reply } => {
                                    if model.is_empty()
                                        || model.eq_ignore_ascii_case("default")
                                        || model.eq_ignore_ascii_case("auto")
                                    {
                                        let _ = reply.send(Ok(()));
                                        continue;
                                    }
                                    if let Some((cfg_id, val_id)) =
                                        find_model_option(&child_config_options, &model)
                                    {
                                        match cx
                                            .send_request(SetSessionConfigOptionRequest::new(
                                                child_session_id.clone(),
                                                cfg_id,
                                                val_id.as_str(),
                                            ))
                                            .block_task()
                                            .await
                                        {
                                            Ok(resp) => {
                                                child_config_options = resp.config_options;
                                                let _ = reply.send(Ok(()));
                                            }
                                            Err(err) => {
                                                let _ = reply.send(Err(err.to_string()));
                                            }
                                        }
                                    } else {
                                        // Model not advertised by child; don't fail the session.
                                        let _ = reply.send(Ok(()));
                                    }
                                }
                                ChildCommand::Prompt {
                                    prompt,
                                    turn_ctx,
                                    reply,
                                } => {
                                    let cancel = turn_ctx.cancel.clone();
                                    {
                                        let mut guard = active_turn.lock().await;
                                        *guard = Some(ActiveTurnState {
                                            ctx: turn_ctx,
                                            accumulated_text: String::new(),
                                            recorded_edits: Vec::new(),
                                            command_records: Vec::new(),
                                        });
                                    }

                                    let prompt_req = cx.send_request(PromptRequest::new(
                                        child_session_id.clone(),
                                        prompt,
                                    ));

                                    // Forward cancellation to child immediately while awaiting prompt result.
                                    let cx_cancel = cx.clone();
                                    let sid_cancel = child_session_id.clone();
                                    let cancel_token = cancel.clone();
                                    let cancel_watcher = tokio::spawn(async move {
                                        cancel_token.cancelled().await;
                                        let _ = cx_cancel.send_notification(
                                            CancelNotification::new(sid_cancel),
                                        );
                                    });

                                    let prompt_future = prompt_req.block_task();
                                    tokio::pin!(prompt_future);

                                    let mut force_drop = false;
                                    let stop_result = tokio::select! {
                                        res = &mut prompt_future => match res {
                                            Ok(resp) => Ok(resp.stop_reason),
                                            Err(err) => Err(format_child_rpc_error(provider, "session/prompt", &err)),
                                        },
                                        _ = async {
                                            cancel.cancelled().await;
                                            tokio::time::sleep(CANCEL_GRACE_TIMEOUT).await;
                                        } => {
                                            warn!(
                                                role = role.as_str(),
                                                provider = provider.as_str(),
                                                "Child ACP agent did not finish within cancel grace period; terminating child"
                                            );
                                            force_drop = true;
                                            Ok(StopReason::Cancelled)
                                        }
                                    };

                                    cancel_watcher.abort();

                                    let finished = active_turn.lock().await.take();
                                    let (text, recorded_edits, command_records) = match finished {
                                        Some(s) => (
                                            s.accumulated_text,
                                            s.recorded_edits,
                                            s.command_records,
                                        ),
                                        None => (String::new(), Vec::new(), Vec::new()),
                                    };

                                    if force_drop {
                                        alive_inner.store(false, Ordering::SeqCst);
                                    }

                                    match stop_result {
                                        Ok(stop_reason) => {
                                            let _ = reply.send(Ok(ChildTurnOutput {
                                                text,
                                                stop_reason,
                                                recorded_edits,
                                                command_records,
                                            }));
                                        }
                                        Err(err) => {
                                            let _ = reply.send(Err(err));
                                        }
                                    }

                                    if force_drop {
                                        break;
                                    }
                                }
                            }
                        }

                        Ok(())
                    },
                )
                .await;

            alive_for_task.store(false, Ordering::SeqCst);
            if let Err(err) = res {
                debug!(
                    role = role.as_str(),
                    provider = provider.as_str(),
                    error = %err,
                    "Child ACP connection closed with error"
                );
                if let Some(tx) = init_tx_shared.lock().ok().and_then(|mut g| g.take()) {
                    let _ = tx.send(Err(format!(
                        "child ACP agent `{}` exited during startup: {err}. {}",
                        provider.as_str(),
                        provider.login_hint()
                    )));
                }
            }
        });

        let connected = tokio::select! {
            _ = connect_cancel.cancelled() => {
                driver_handle.abort();
                return Err("cancelled while connecting to child ACP agent".to_string());
            }
            res = tokio::time::timeout(CONNECT_TIMEOUT, init_rx) => match res {
                Ok(Ok(Ok(info))) => info,
                Ok(Ok(Err(msg))) => {
                    driver_handle.abort();
                    return Err(msg);
                }
                Ok(Err(_)) => {
                    driver_handle.abort();
                    return Err(format!(
                        "child ACP agent `{}` closed before completing handshake. {}",
                        provider.as_str(),
                        provider.login_hint()
                    ));
                }
                Err(_) => {
                    driver_handle.abort();
                    return Err(format!(
                        "timed out waiting for child ACP agent `{}` to initialize / authenticate",
                        provider.as_str()
                    ));
                }
            }
        };

        Ok(Self {
            role,
            provider,
            child_session_id: connected.child_session_id,
            was_resumed: connected.was_resumed,
            cmd_tx,
            alive,
            driver_handle,
        })
    }

    pub fn role(&self) -> ChildRole {
        self.role
    }

    pub fn provider(&self) -> ProviderKind {
        self.provider
    }

    pub fn child_session_id(&self) -> &str {
        &self.child_session_id
    }

    pub fn was_resumed(&self) -> bool {
        self.was_resumed
    }

    pub fn is_alive(&self) -> bool {
        self.alive.load(Ordering::SeqCst) && !self.cmd_tx.is_closed()
    }

    pub async fn set_model(&self, model: &str) -> Result<(), String> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.cmd_tx
            .send(ChildCommand::SetModel {
                model: model.to_string(),
                reply: reply_tx,
            })
            .map_err(|_| "child ACP session is closed".to_string())?;
        reply_rx
            .await
            .map_err(|_| "child ACP session closed during set_model".to_string())?
    }

    pub async fn prompt(
        &self,
        prompt: Vec<ContentBlock>,
        turn_ctx: ChildTurnContext,
    ) -> Result<ChildTurnOutput, String> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.cmd_tx
            .send(ChildCommand::Prompt {
                prompt,
                turn_ctx,
                reply: reply_tx,
            })
            .map_err(|_| "child ACP session is closed".to_string())?;
        reply_rx
            .await
            .map_err(|_| "child ACP session closed unexpectedly during prompt".to_string())?
    }

    pub fn shutdown(&self) {
        let _ = self.cmd_tx.send(ChildCommand::Shutdown);
        self.alive.store(false, Ordering::SeqCst);
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ChildIdentityKey {
    provider: ProviderKind,
    acp_command: Option<String>,
    acp_args: Vec<String>,
    acp_auth_method: Option<String>,
    cwd: PathBuf,
}

impl ChildIdentityKey {
    fn from_endpoint(endpoint: &ModelEndpointConfig, cwd: &Path) -> Self {
        Self {
            provider: endpoint.provider,
            acp_command: endpoint.acp_command.clone(),
            acp_args: endpoint.acp_args.clone(),
            acp_auth_method: endpoint.acp_auth_method.clone(),
            cwd: cwd.to_path_buf(),
        }
    }
}

struct LiveChildEntry {
    key: ChildIdentityKey,
    model: String,
    session: Arc<ChildAcpSession>,
}

/// Per-outer-session pool holding persistent live child ACP sessions (Implementer & Reviewer)
/// across review rounds and follow-up turns.
#[derive(Default)]
pub struct ChildSessionPool {
    implementer: Mutex<Option<LiveChildEntry>>,
    reviewer: Mutex<Option<LiveChildEntry>>,
}

impl ChildSessionPool {
    pub fn new() -> Self {
        Self::default()
    }

    fn slot(&self, role: ChildRole) -> &Mutex<Option<LiveChildEntry>> {
        match role {
            ChildRole::Implementer => &self.implementer,
            ChildRole::Reviewer => &self.reviewer,
        }
    }

    /// Return an existing live child session matching this endpoint, or connect a new one.
    /// Returns `(session, is_fresh_unresumed)` so callers know whether to include role instructions.
    pub async fn get_or_connect(
        &self,
        params: ChildConnectParams,
    ) -> Result<(Arc<ChildAcpSession>, bool), String> {
        let role = params.role;
        let desired_key = ChildIdentityKey::from_endpoint(&params.endpoint, &params.cwd);
        let desired_model = params.endpoint.model.clone();

        let mut slot = self.slot(role).lock().await;
        if let Some(existing) = slot.as_mut()
            && existing.key == desired_key
            && existing.session.is_alive()
        {
            if existing.model != desired_model {
                let _ = existing.session.set_model(&desired_model).await;
                existing.model = desired_model;
            }
            return Ok((existing.session.clone(), false));
        }

        // Replace stale/dead entry cleanly.
        if let Some(old) = slot.take() {
            old.session.shutdown();
        }

        let session = Arc::new(ChildAcpSession::connect(params).await?);
        let is_fresh = !session.was_resumed();
        *slot = Some(LiveChildEntry {
            key: desired_key,
            model: desired_model,
            session: session.clone(),
        });
        Ok((session, is_fresh))
    }

    /// Evict and terminate the live child session for a role (e.g. after crash or forced cancel).
    pub async fn invalidate(&self, role: ChildRole) {
        let mut slot = self.slot(role).lock().await;
        if let Some(entry) = slot.take() {
            entry.session.shutdown();
        }
    }

    /// Terminate all live child ACP processes belonging to this outer session.
    pub async fn shutdown_all(&self) {
        self.invalidate(ChildRole::Implementer).await;
        self.invalidate(ChildRole::Reviewer).await;
    }
}

#[allow(clippy::too_many_arguments)]
async fn open_or_resume_child_session(
    cx: &agent_client_protocol::v1::ConnectionTo<agent_client_protocol::Agent>,
    role: ChildRole,
    provider: ProviderKind,
    cwd: &Path,
    additional_directories: &[PathBuf],
    supports_add_dirs: bool,
    supports_resume: bool,
    resume_id: Option<&str>,
) -> Result<(SessionId, Vec<SessionConfigOption>, bool), (&'static str, Error)> {
    if let Some(prev_id) = resume_id
        && supports_resume
    {
        let mut resume_req = ResumeSessionRequest::new(SessionId::new(prev_id), cwd.to_path_buf());
        if supports_add_dirs && !additional_directories.is_empty() {
            resume_req = resume_req.additional_directories(additional_directories.to_vec());
        }
        match cx.send_request(resume_req).block_task().await {
            Ok(resp) => {
                return Ok((
                    SessionId::new(prev_id),
                    resp.config_options.unwrap_or_default(),
                    true,
                ));
            }
            Err(err) if err.code == ErrorCode::from(-32000) => {
                return Err(("session/resume", err));
            }
            Err(err) => {
                debug!(
                    role = role.as_str(),
                    provider = provider.as_str(),
                    error = %err,
                    "Could not resume prior child ACP session; creating fresh session"
                );
            }
        }
    }

    let (sid, opts) = create_fresh_child_session(cx, cwd, additional_directories, supports_add_dirs)
        .await
        .map_err(|err| ("session/new", err))?;
    Ok((sid, opts, false))
}

async fn perform_child_authenticate(
    cx: &agent_client_protocol::v1::ConnectionTo<agent_client_protocol::Agent>,
    provider: ProviderKind,
    method_id: &AuthMethodId,
    bridge: &Arc<dyn AcpClientBridge>,
    outer_sid: &SessionId,
    status_msg_id: Option<&MessageId>,
) -> Result<(), String> {
    info!(
        provider = provider.as_str(),
        method_id = %method_id.0,
        "Authenticating child ACP agent via ACP authenticate"
    );
    if let Some(msg_id) = status_msg_id {
        let notice = format!(
            "*(Authenticating `{}` via `{}` — complete sign-in in your browser if prompted…)*\n\n",
            provider.as_str(),
            method_id.0
        );
        let _ = bridge
            .send_update(
                outer_sid,
                SessionUpdate::AgentMessageChunk(
                    ContentChunk::new(ContentBlock::from(notice)).message_id(msg_id.clone()),
                ),
            )
            .await;
    }

    cx.send_request(AuthenticateRequest::new(method_id.clone()))
        .block_task()
        .await
        .map_err(|err| {
            format!(
                "child ACP agent `{}` failed `authenticate` (method `{}`): {err}. {}",
                provider.as_str(),
                method_id.0,
                provider.login_hint()
            )
        })?;
    Ok(())
}

/// Choose the best `AuthMethod::Agent` ID advertised by a child ACP agent, preferring subscription
/// OAuth methods (`oauth-personal`, `chatgpt`, etc.) unless an explicit API key or method override
/// was configured.
pub fn select_auth_method(
    provider: ProviderKind,
    explicit_method: Option<&str>,
    has_explicit_api_key: bool,
    methods: &[AuthMethod],
) -> Option<AuthMethodId> {
    let agent_methods: Vec<(&AuthMethodId, &str)> = methods
        .iter()
        .filter_map(|m| match m {
            AuthMethod::Agent(a) => Some((&a.id, a.name.as_str())),
            AuthMethod::Terminal(_) => None,
            _ => None,
        })
        .collect();

    if agent_methods.is_empty() {
        return None;
    }

    if let Some(wanted) = explicit_method.map(str::trim).filter(|s| !s.is_empty()) {
        return agent_methods
            .iter()
            .find(|(id, _)| id.0.as_ref().eq_ignore_ascii_case(wanted))
            .map(|(id, _)| (*id).clone());
    }

    let is_api_key_method = |id: &str, name: &str| {
        let il = id.to_ascii_lowercase();
        let nl = name.to_ascii_lowercase();
        il.contains("api-key")
            || il.contains("api_key")
            || il.contains("apikey")
            || nl.contains("api key")
    };

    if has_explicit_api_key {
        let preferred_api: &[&str] = match provider {
            ProviderKind::AntigravityAcp | ProviderKind::GeminiAcp => &["gemini-api-key", "api-key"],
            ProviderKind::CodexAcp => &["openai-api-key", "codex-api-key", "api-key"],
            ProviderKind::ClaudeAcp => &["anthropic-api-key", "api-key"],
            _ => &["api-key"],
        };
        for target in preferred_api {
            if let Some((id, _)) = agent_methods
                .iter()
                .find(|(id, _)| id.0.as_ref().eq_ignore_ascii_case(target))
            {
                return Some((*id).clone());
            }
        }
        return agent_methods
            .iter()
            .find(|(id, name)| is_api_key_method(id.0.as_ref(), name))
            .map(|(id, _)| (*id).clone());
    }

    // Subscription / OAuth mode (default): prefer exact known subscription IDs first.
    let exact_preferred: &[&str] = match provider {
        ProviderKind::AntigravityAcp | ProviderKind::GeminiAcp => {
            &["oauth-personal", "login-with-google", "google-oauth"]
        }
        ProviderKind::CodexAcp => &["chatgpt", "chatgpt-oauth", "oauth"],
        ProviderKind::ClaudeAcp => &["claude-login", "oauth", "subscription"],
        _ => &["oauth-personal", "chatgpt", "oauth"],
    };
    for target in exact_preferred {
        if let Some((id, _)) = agent_methods
            .iter()
            .find(|(id, _)| id.0.as_ref().eq_ignore_ascii_case(target))
        {
            return Some((*id).clone());
        }
    }

    // Next prefer any non-API-key OAuth / login / subscription method.
    if let Some((id, _)) = agent_methods.iter().find(|(id, name)| {
        let il = id.0.to_ascii_lowercase();
        let nl = name.to_ascii_lowercase();
        !is_api_key_method(&il, &nl)
            && !il.contains("vertex")
            && (il.contains("oauth")
                || il.contains("login")
                || il.contains("chatgpt")
                || il.contains("google")
                || il.contains("subscription")
                || nl.contains("log in")
                || nl.contains("login")
                || nl.contains("sign in")
                || nl.contains("google")
                || nl.contains("chatgpt")
                || nl.contains("oauth"))
    }) {
        return Some((*id).clone());
    }

    // Fallback: first non-API-key agent method.
    agent_methods
        .iter()
        .find(|(id, name)| !is_api_key_method(id.0.as_ref(), name))
        .map(|(id, _)| (*id).clone())
}

fn describe_auth_methods(methods: &[AuthMethod]) -> Vec<String> {
    methods
        .iter()
        .map(|m| match m {
            AuthMethod::Agent(a) => a.id.0.to_string(),
            AuthMethod::Terminal(t) => format!("{} (terminal)", t.id.0),
            _ => "unknown".to_string(),
        })
        .collect()
}

async fn create_fresh_child_session(
    cx: &agent_client_protocol::v1::ConnectionTo<agent_client_protocol::Agent>,
    cwd: &Path,
    additional_directories: &[PathBuf],
    supports_add_dirs: bool,
) -> Result<(SessionId, Vec<SessionConfigOption>), Error> {
    let mut req = NewSessionRequest::new(cwd.to_path_buf());
    if supports_add_dirs && !additional_directories.is_empty() {
        req = req.additional_directories(additional_directories.to_vec());
    }
    let resp = cx.send_request(req).block_task().await?;
    Ok((resp.session_id, resp.config_options.unwrap_or_default()))
}

fn build_child_client_capabilities(
    role: ChildRole,
    outer_caps: &ClientCapabilities,
    reviewer_can_run_tests: bool,
) -> ClientCapabilities {
    match role {
        ChildRole::Implementer => ClientCapabilities::new()
            .fs(FileSystemCapabilities::new()
                .read_text_file(true)
                .write_text_file(true))
            .terminal(outer_caps.terminal),
        ChildRole::Reviewer => ClientCapabilities::new()
            .fs(FileSystemCapabilities::new()
                .read_text_file(true)
                .write_text_file(false))
            .terminal(reviewer_can_run_tests && outer_caps.terminal),
    }
}

fn translate_child_notification(
    state: &mut ActiveTurnState,
    update: SessionUpdate,
) -> Option<(Arc<dyn AcpClientBridge>, SessionId, SessionUpdate)> {
    let bridge = state.ctx.bridge.clone();
    let outer_sid = state.ctx.outer_session_id.clone();

    match update {
        SessionUpdate::AgentMessageChunk(chunk) => {
            if let ContentBlock::Text(t) = &chunk.content {
                state.accumulated_text.push_str(&t.text);
            }
            let forwarded =
                ContentChunk::new(chunk.content).message_id(state.ctx.msg_id.clone());
            Some((bridge, outer_sid, SessionUpdate::AgentMessageChunk(forwarded)))
        }
        SessionUpdate::AgentThoughtChunk(chunk) => {
            let forwarded = ContentChunk::new(chunk.content)
                .message_id(state.ctx.thought_msg_id.clone());
            Some((bridge, outer_sid, SessionUpdate::AgentThoughtChunk(forwarded)))
        }
        SessionUpdate::ToolCall(mut tc) => {
            tc.tool_call_id =
                ToolCallId::new(format!("{}-{}", state.ctx.tool_prefix, tc.tool_call_id.0));
            Some((bridge, outer_sid, SessionUpdate::ToolCall(tc)))
        }
        SessionUpdate::ToolCallUpdate(mut upd) => {
            upd.tool_call_id =
                ToolCallId::new(format!("{}-{}", state.ctx.tool_prefix, upd.tool_call_id.0));
            Some((bridge, outer_sid, SessionUpdate::ToolCallUpdate(upd)))
        }
        // Ignore child's internal plan / session_info / config updates so they don't overwrite
        // pingpong-acp's outer round checklist, thread title, or Zed composer controls.
        _ => None,
    }
}

enum PermissionDecision {
    Auto(RequestPermissionOutcome),
    ForwardToClient,
}

fn decide_child_permission(
    role: ChildRole,
    req: &RequestPermissionRequest,
    yolo_mode: bool,
    reviewer_can_run_tests: bool,
) -> PermissionDecision {
    match role {
        ChildRole::Implementer => {
            if yolo_mode {
                PermissionDecision::Auto(select_allow_outcome(&req.options))
            } else {
                PermissionDecision::ForwardToClient
            }
        }
        ChildRole::Reviewer => match req.tool_call.fields.kind {
            Some(ToolKind::Read | ToolKind::Search | ToolKind::Think | ToolKind::Fetch) => {
                PermissionDecision::Auto(select_allow_outcome(&req.options))
            }
            Some(ToolKind::Execute) => {
                if !reviewer_can_run_tests {
                    return PermissionDecision::Auto(select_reject_outcome(&req.options));
                }
                let cmd_text = extract_command_text_from_permission(req);
                if cmd_text
                    .as_deref()
                    .is_some_and(is_safe_read_only_command)
                {
                    if yolo_mode {
                        PermissionDecision::Auto(select_allow_outcome(&req.options))
                    } else {
                        PermissionDecision::ForwardToClient
                    }
                } else {
                    PermissionDecision::Auto(select_reject_outcome(&req.options))
                }
            }
            // Edit, Delete, Move, SwitchMode, Other, or unspecified -> strictly reject for Reviewer.
            _ => PermissionDecision::Auto(select_reject_outcome(&req.options)),
        },
    }
}

fn select_allow_outcome(options: &[PermissionOption]) -> RequestPermissionOutcome {
    let picked = options
        .iter()
        .find(|o| o.kind == PermissionOptionKind::AllowOnce)
        .or_else(|| {
            options
                .iter()
                .find(|o| o.kind == PermissionOptionKind::AllowAlways)
        })
        .or_else(|| options.first());
    match picked {
        Some(opt) => RequestPermissionOutcome::Selected(SelectedPermissionOutcome::new(
            opt.option_id.clone(),
        )),
        None => RequestPermissionOutcome::Selected(SelectedPermissionOutcome::new(
            PermissionOptionId::new("allow_once"),
        )),
    }
}

fn select_reject_outcome(options: &[PermissionOption]) -> RequestPermissionOutcome {
    let picked = options
        .iter()
        .find(|o| o.kind == PermissionOptionKind::RejectOnce)
        .or_else(|| {
            options
                .iter()
                .find(|o| o.kind == PermissionOptionKind::RejectAlways)
        });
    match picked {
        Some(opt) => RequestPermissionOutcome::Selected(SelectedPermissionOutcome::new(
            opt.option_id.clone(),
        )),
        None => RequestPermissionOutcome::Cancelled,
    }
}

fn extract_command_text_from_permission(req: &RequestPermissionRequest) -> Option<String> {
    if let Some(raw) = &req.tool_call.fields.raw_input {
        for key in ["command", "cmd", "script"] {
            if let Some(s) = raw.get(key).and_then(|v| v.as_str())
                && !s.trim().is_empty()
            {
                return Some(s.to_string());
            }
            if let Some(arr) = raw.get(key).and_then(|v| v.as_array()) {
                let parts: Vec<&str> = arr.iter().filter_map(|v| v.as_str()).collect();
                if !parts.is_empty() {
                    return Some(parts.join(" "));
                }
            }
        }
    }
    req.tool_call
        .fields
        .title
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

/// Conservative check for read-only / verification commands allowed for a child Reviewer when
/// `REVIEWER_CAN_RUN_TESTS=true`.
pub fn is_safe_read_only_command(cmd: &str) -> bool {
    let lower = cmd.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }

    // Reject shell output redirections or inline destructive edits.
    if lower.contains('>')
        || lower.contains("sed -i")
        || lower.contains("perl -i")
        || lower.contains("tee ")
    {
        return false;
    }

    // Reject clearly mutating commands anywhere in a compound pipeline.
    for forbidden in [
        "rm ",
        "mv ",
        "cp ",
        "mkdir ",
        "rmdir ",
        "touch ",
        "chmod ",
        "chown ",
        "truncate ",
        "dd ",
        "git add",
        "git commit",
        "git checkout",
        "git switch",
        "git reset",
        "git clean",
        "git apply",
        "git push",
        "git pull",
        "git merge",
        "git rebase",
        "git rm",
        "git mv",
        "git stash",
        "npm install",
        "pnpm install",
        "yarn add",
        "pip install",
    ] {
        if lower.contains(forbidden) {
            return false;
        }
    }

    // Strip leading env assignments or `bash -c` / `sh -c` wrapper quotes for prefix inspection.
    let cleaned = lower
        .trim_start_matches("run `")
        .trim_end_matches('`')
        .trim();

    for allowed_prefix in [
        "cargo test",
        "cargo check",
        "cargo clippy",
        "cargo fmt --check",
        "pytest",
        "python -m pytest",
        "python3 -m pytest",
        "uv run pytest",
        "npm test",
        "npm run test",
        "npm run lint",
        "pnpm test",
        "yarn test",
        "go test",
        "go vet",
        "zig build test",
        "make test",
        "ruff check",
        "mypy",
        "eslint",
        "tsc --noemit",
        "git status",
        "git diff",
        "git log",
        "git show",
        "git grep",
        "rg ",
        "grep ",
        "ls",
        "cat ",
        "head ",
        "tail ",
        "wc ",
        "find ",
        "pwd",
    ] {
        if cleaned == allowed_prefix || cleaned.starts_with(allowed_prefix) {
            return true;
        }
    }

    false
}

fn find_readonly_mode_option(options: &[SessionConfigOption]) -> Option<(String, String)> {
    for opt in options {
        let is_mode = opt.category == Some(SessionConfigOptionCategory::Mode)
            || opt.id.0.as_ref().eq_ignore_ascii_case("mode");
        if !is_mode {
            continue;
        }
        if let SessionConfigKind::Select(select) = &opt.kind {
            let candidates = flatten_select_options(&select.options);
            for preferred in ["read-only", "readonly", "read_only", "plan"] {
                if let Some(found) = candidates
                    .iter()
                    .find(|v| v.eq_ignore_ascii_case(preferred))
                {
                    if select.current_value.0.as_ref() == found.as_str() {
                        return None;
                    }
                    return Some((opt.id.0.to_string(), found.clone()));
                }
            }
        }
    }
    None
}

fn find_model_option(options: &[SessionConfigOption], wanted: &str) -> Option<(String, String)> {
    for opt in options {
        let is_model = opt.category == Some(SessionConfigOptionCategory::Model)
            || opt.id.0.as_ref().eq_ignore_ascii_case("model");
        if !is_model {
            continue;
        }
        if let SessionConfigKind::Select(select) = &opt.kind {
            let candidates = flatten_select_options(&select.options);
            if let Some(exact) = candidates.iter().find(|v| v.eq_ignore_ascii_case(wanted)) {
                if select.current_value.0.as_ref() == exact.as_str() {
                    return None;
                }
                return Some((opt.id.0.to_string(), exact.clone()));
            }
            // Some adapters encode model + effort as `<model>/<effort>` (e.g. `gpt-5.3-codex/high`).
            let prefix = format!("{}/", wanted.to_ascii_lowercase());
            if let Some(prefixed) = candidates
                .iter()
                .find(|v| v.to_ascii_lowercase().starts_with(&prefix))
            {
                if select.current_value.0.as_ref() == prefixed.as_str() {
                    return None;
                }
                return Some((opt.id.0.to_string(), prefixed.clone()));
            }
        }
    }
    None
}

fn flatten_select_options(opts: &SessionConfigSelectOptions) -> Vec<String> {
    match opts {
        SessionConfigSelectOptions::Ungrouped(items) => {
            items.iter().map(|i| i.value.0.to_string()).collect()
        }
        SessionConfigSelectOptions::Grouped(groups) => groups
            .iter()
            .flat_map(|g| g.options.iter().map(|i| i.value.0.to_string()))
            .collect(),
        _ => Vec::new(),
    }
}

fn format_child_rpc_error(provider: ProviderKind, method: &str, err: &Error) -> String {
    if err.code == ErrorCode::from(-32000) {
        format!(
            "child ACP agent `{}` requires authentication ({method}): {}. {}",
            provider.as_str(),
            err,
            provider.login_hint()
        )
    } else {
        format!(
            "child ACP agent `{}` failed during {method}: {err}",
            provider.as_str()
        )
    }
}

fn slice_lines(content: &str, start_line: Option<u32>, limit: Option<u32>) -> String {
    let lines: Vec<&str> = content.lines().collect();
    let start_idx = start_line
        .map(|l| l.saturating_sub(1) as usize)
        .unwrap_or(0)
        .min(lines.len());
    let end_idx = limit
        .map(|n| start_idx.saturating_add(n as usize))
        .unwrap_or(lines.len())
        .min(lines.len());
    lines[start_idx..end_idx].join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_client_protocol::v1::schema::{
        SessionConfigSelectOption, ToolCallUpdate, ToolCallUpdateFields,
    };

    #[test]
    fn read_only_command_classifier_blocks_mutations_and_allows_tests() {
        assert!(is_safe_read_only_command("cargo test"));
        assert!(is_safe_read_only_command("cargo clippy --all-targets"));
        assert!(is_safe_read_only_command("pytest tests/"));
        assert!(is_safe_read_only_command("git diff --stat"));
        assert!(!is_safe_read_only_command("rm -rf src/"));
        assert!(!is_safe_read_only_command("echo hi > file.txt"));
        assert!(!is_safe_read_only_command("git commit -m 'bad'"));
        assert!(!is_safe_read_only_command("sed -i 's/a/b/' src/lib.rs"));
    }

    #[test]
    fn reviewer_permission_policy_rejects_edits_and_allows_reads() {
        let options = vec![
            PermissionOption::new("allow", "Allow", PermissionOptionKind::AllowOnce),
            PermissionOption::new("reject", "Reject", PermissionOptionKind::RejectOnce),
        ];

        let edit_req = RequestPermissionRequest::new(
            SessionId::new("c1"),
            ToolCallUpdate::new(
                ToolCallId::new("t1"),
                ToolCallUpdateFields::new().kind(ToolKind::Edit),
            ),
            options.clone(),
        );
        match decide_child_permission(ChildRole::Reviewer, &edit_req, true, true) {
            PermissionDecision::Auto(RequestPermissionOutcome::Selected(sel)) => {
                assert_eq!(sel.option_id.0.as_ref(), "reject");
            }
            _ => panic!("Reviewer must auto-reject edit permissions even in YOLO mode"),
        }

        let read_req = RequestPermissionRequest::new(
            SessionId::new("c1"),
            ToolCallUpdate::new(
                ToolCallId::new("t2"),
                ToolCallUpdateFields::new().kind(ToolKind::Read),
            ),
            options.clone(),
        );
        match decide_child_permission(ChildRole::Reviewer, &read_req, false, false) {
            PermissionDecision::Auto(RequestPermissionOutcome::Selected(sel)) => {
                assert_eq!(sel.option_id.0.as_ref(), "allow");
            }
            _ => panic!("Reviewer should auto-allow read-only permissions"),
        }

        let exec_req = RequestPermissionRequest::new(
            SessionId::new("c1"),
            ToolCallUpdate::new(
                ToolCallId::new("t3"),
                ToolCallUpdateFields::new()
                    .kind(ToolKind::Execute)
                    .title("cargo test"),
            ),
            options,
        );
        // Rejected when reviewer_can_run_tests == false
        match decide_child_permission(ChildRole::Reviewer, &exec_req, true, false) {
            PermissionDecision::Auto(RequestPermissionOutcome::Selected(sel)) => {
                assert_eq!(sel.option_id.0.as_ref(), "reject");
            }
            _ => panic!("Reviewer must reject execute when reviewer_can_run_tests is false"),
        }
        // Allowed in YOLO when reviewer_can_run_tests == true and command is read-only
        match decide_child_permission(ChildRole::Reviewer, &exec_req, true, true) {
            PermissionDecision::Auto(RequestPermissionOutcome::Selected(sel)) => {
                assert_eq!(sel.option_id.0.as_ref(), "allow");
            }
            _ => panic!("Reviewer should allow safe test command in YOLO when enabled"),
        }
    }

    #[test]
    fn finds_readonly_mode_and_model_options_from_child_schema() {
        let mode_opt = SessionConfigOption::select(
            "mode",
            "Mode",
            "workspace-write",
            vec![
                SessionConfigSelectOption::new("workspace-write", "Workspace Write"),
                SessionConfigSelectOption::new("read-only", "Read Only"),
            ],
        )
        .category(SessionConfigOptionCategory::Mode);

        let model_opt = SessionConfigOption::select(
            "model",
            "Model",
            "gpt-5.2-codex/medium",
            vec![
                SessionConfigSelectOption::new("gpt-5.2-codex/medium", "GPT-5.2 Codex"),
                SessionConfigSelectOption::new("gpt-5.3-codex/high", "GPT-5.3 Codex High"),
            ],
        )
        .category(SessionConfigOptionCategory::Model);

        let opts = vec![mode_opt, model_opt];
        assert_eq!(
            find_readonly_mode_option(&opts),
            Some(("mode".to_string(), "read-only".to_string()))
        );
        assert_eq!(
            find_model_option(&opts, "gpt-5.3-codex"),
            Some(("model".to_string(), "gpt-5.3-codex/high".to_string()))
        );
    }
}
