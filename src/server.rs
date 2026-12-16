use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use agent_client_protocol::schema::ProtocolVersion;
use agent_client_protocol::v1::schema::{
    self, AgentCapabilities, CancelNotification, ClientCapabilities, ContentChunk,
    CreateTerminalRequest, CreateTerminalResponse, DeleteSessionRequest, DeleteSessionResponse,
    Implementation, InitializeRequest, InitializeResponse, KillTerminalRequest,
    KillTerminalResponse, ListSessionsRequest, ListSessionsResponse, LoadSessionRequest,
    LoadSessionResponse, McpServer, NewSessionRequest, NewSessionResponse, PromptCapabilities,
    PromptRequest, PromptResponse, ReadTextFileRequest, ReadTextFileResponse,
    ReleaseTerminalRequest, ReleaseTerminalResponse, RequestPermissionRequest,
    RequestPermissionResponse, ResumeSessionRequest, ResumeSessionResponse,
    SessionAdditionalDirectoriesCapabilities, SessionCapabilities, SessionConfigOption,
    SessionConfigOptionCategory, SessionConfigSelectOption, SessionDeleteCapabilities, SessionId,
    SessionInfoUpdate, SessionListCapabilities, SessionNotification, SessionResumeCapabilities,
    SessionTitleCapabilities, SessionUpdate, SetSessionConfigOptionRequest,
    SetSessionConfigOptionResponse, SetSessionTitleRequest, SetSessionTitleResponse, StopReason,
    TerminalOutputRequest, TerminalOutputResponse, ToolCallStatus, WaitForTerminalExitRequest,
    WaitForTerminalExitResponse, WriteTextFileRequest, WriteTextFileResponse,
};
use agent_client_protocol::{
    Agent, Client, Error, HandleDispatchFrom, NullClose, NullRun, on_receive_notification,
    on_receive_request,
};
use async_trait::async_trait;
use tokio::sync::{Mutex, OnceCell};
use tokio_util::sync::CancellationToken;
use tracing::{debug, error, info, warn};
use uuid::Uuid;

use crate::acp_bridge::{AcpClientBridge, LiveAcpBridge};
use crate::child_acp::ChildSessionPool;
use crate::config::{AgentConfig, ReviewRoundLimit};
use crate::llm::{LlmClientFactory, LlmError};
use crate::mcp::McpManager;
use crate::orchestrator::{
    ConversationHistories, DualModelOrchestrator, HistoryCheckpointHook, OrchestratorError,
};
use crate::storage::{
    PersistedSession, PersistedSessionConfig, SessionStore, adapt_update_for_replay,
    derive_title_from_prompt, finalize_interrupted_tool_calls, normalize_title,
    record_replay_update, utc_now_iso8601,
};
use crate::tools::PermissionPolicy;

pub const CONFIG_ID_IMPLEMENTER_MODEL: &str = "implementer_model";
pub const CONFIG_ID_REVIEWER_MODEL: &str = "reviewer_model";
pub const CONFIG_ID_PINGPONG_ENABLED: &str = "pingpong_enabled";
pub const CONFIG_ID_MAX_REVIEW_ROUNDS: &str = "max_review_rounds";
pub const CONFIG_ID_REVIEWER_CAN_RUN_TESTS: &str = "reviewer_can_run_tests";
pub const CONFIG_ID_YOLO_MODE: &str = "yolo_mode";

const LIST_PAGE_SIZE: usize = 50;
const STREAM_FLUSH_INTERVAL: Duration = Duration::from_secs(2);

struct SessionMeta {
    additional_directories: Vec<PathBuf>,
    title: Option<String>,
    user_set_title: bool,
    updated_at: String,
}

struct SessionState {
    session_id: SessionId,
    cwd: PathBuf,
    meta: Mutex<SessionMeta>,
    mcp_servers: Mutex<Vec<McpServer>>,
    mcp_manager: OnceCell<Arc<McpManager>>,
    config: Mutex<AgentConfig>,
    histories: std::sync::Mutex<ConversationHistories>,
    replay_updates: Mutex<Vec<SessionUpdate>>,
    permissions: Arc<Mutex<PermissionPolicy>>,
    child_pool: Arc<ChildSessionPool>,
    active_cancel: Mutex<Option<CancellationToken>>,
    persist_lock: Mutex<()>,
    is_deleted: AtomicBool,
}

impl SessionState {
    fn from_persisted(mut persisted: PersistedSession, default_config: &AgentConfig) -> Self {
        let cfg = persisted.config.apply_to(default_config);
        finalize_interrupted_tool_calls(&mut persisted.replay_updates);
        Self {
            session_id: SessionId::new(persisted.session_id),
            cwd: persisted.cwd,
            meta: Mutex::new(SessionMeta {
                additional_directories: persisted.additional_directories,
                title: persisted.title,
                user_set_title: persisted.user_set_title,
                updated_at: persisted.updated_at,
            }),
            mcp_servers: Mutex::new(Vec::new()),
            mcp_manager: OnceCell::new(),
            config: Mutex::new(cfg),
            histories: std::sync::Mutex::new(persisted.histories),
            replay_updates: Mutex::new(persisted.replay_updates),
            permissions: Arc::new(Mutex::new(PermissionPolicy::default())),
            child_pool: Arc::new(ChildSessionPool::new()),
            active_cancel: Mutex::new(None),
            persist_lock: Mutex::new(()),
            is_deleted: AtomicBool::new(false),
        }
    }

    async fn snapshot(&self) -> PersistedSession {
        let meta = self.meta.lock().await;
        let cfg = self.config.lock().await;
        let histories = self
            .histories
            .lock()
            .map(|h| h.clone())
            .unwrap_or_default();
        let replay_updates = self.replay_updates.lock().await;
        PersistedSession {
            version: 1,
            session_id: self.session_id.0.to_string(),
            cwd: self.cwd.clone(),
            additional_directories: meta.additional_directories.clone(),
            title: meta.title.clone(),
            user_set_title: meta.user_set_title,
            updated_at: meta.updated_at.clone(),
            config: PersistedSessionConfig::from_agent_config(&cfg),
            histories,
            replay_updates: replay_updates.clone(),
        }
    }
}

struct ServerState {
    client_capabilities: Arc<RwLock<ClientCapabilities>>,
    sessions: RwLock<HashMap<SessionId, Arc<SessionState>>>,
    default_config: AgentConfig,
    llm_factory: Arc<dyn LlmClientFactory>,
    store: SessionStore,
}

impl ServerState {
    fn new(default_config: AgentConfig, llm_factory: Arc<dyn LlmClientFactory>) -> Self {
        let store = SessionStore::new(default_config.sessions_dir.clone());
        Self {
            client_capabilities: Arc::new(RwLock::new(ClientCapabilities::default())),
            sessions: RwLock::new(HashMap::new()),
            default_config,
            llm_factory,
            store,
        }
    }

    fn get_active_session(&self, id: &SessionId) -> Option<Arc<SessionState>> {
        self.sessions
            .read()
            .ok()
            .and_then(|map| map.get(id).cloned())
    }

    /// Look up a session in memory or restore it from disk into the active session table.
    fn get_or_restore_session(&self, id: &SessionId) -> Option<Arc<SessionState>> {
        if let Some(existing) = self.get_active_session(id) {
            return Some(existing);
        }
        match self.store.load(id.0.as_ref()) {
            Ok(Some(persisted)) => {
                let restored = Arc::new(SessionState::from_persisted(
                    persisted,
                    &self.default_config,
                ));
                if let Ok(mut map) = self.sessions.write() {
                    map.insert(id.clone(), restored.clone());
                }
                Some(restored)
            }
            Ok(None) => None,
            Err(err) => {
                warn!(session_id = %id, error = %err, "Failed to load persisted session");
                None
            }
        }
    }

    async fn persist_session(&self, session: &SessionState) {
        let _guard = session.persist_lock.lock().await;
        if session.is_deleted.load(Ordering::SeqCst) {
            return;
        }
        let snap = session.snapshot().await;
        if let Err(err) = self.store.save(&snap) {
            warn!(session_id = %session.session_id, error = %err, "Failed to save session to disk");
        }
    }
}

/// Wraps `LiveAcpBridge` to capture replayable `SessionUpdate`s and flush snapshots incrementally
/// so sessions survive sudden process termination (`pkill` / crash / Zed restart).
struct RecordingAcpBridge {
    inner: LiveAcpBridge,
    session: Arc<SessionState>,
    state: Arc<ServerState>,
    last_flush: Mutex<Instant>,
}

impl RecordingAcpBridge {
    fn new(inner: LiveAcpBridge, session: Arc<SessionState>, state: Arc<ServerState>) -> Self {
        Self {
            inner,
            session,
            state,
            last_flush: Mutex::new(Instant::now()),
        }
    }

    fn should_flush_immediately(update: &SessionUpdate) -> bool {
        match update {
            SessionUpdate::Plan(_) | SessionUpdate::PlanUpdate(_) => true,
            SessionUpdate::ToolCallUpdate(upd) => matches!(
                upd.fields.status,
                Some(ToolCallStatus::Completed | ToolCallStatus::Failed)
            ),
            _ => false,
        }
    }
}

#[async_trait]
impl AcpClientBridge for RecordingAcpBridge {
    fn client_capabilities(&self) -> ClientCapabilities {
        self.inner.client_capabilities()
    }

    async fn send_update(
        &self,
        session_id: &SessionId,
        update: SessionUpdate,
    ) -> Result<(), Error> {
        let flush_now = Self::should_flush_immediately(&update);
        {
            let mut log = self.session.replay_updates.lock().await;
            record_replay_update(&mut log, &update);
        }
        {
            let mut meta = self.session.meta.lock().await;
            meta.updated_at = utc_now_iso8601();
        }

        let res = self.inner.send_update(session_id, update).await;

        let due_periodic = {
            let mut last = self.last_flush.lock().await;
            if flush_now || last.elapsed() >= STREAM_FLUSH_INTERVAL {
                *last = Instant::now();
                true
            } else {
                false
            }
        };
        if due_periodic {
            self.state.persist_session(&self.session).await;
        }

        res
    }

    async fn request_permission(
        &self,
        request: RequestPermissionRequest,
        cancel: &CancellationToken,
    ) -> Result<RequestPermissionResponse, Error> {
        self.inner.request_permission(request, cancel).await
    }

    async fn read_text_file(
        &self,
        request: ReadTextFileRequest,
        cancel: &CancellationToken,
    ) -> Result<ReadTextFileResponse, Error> {
        self.inner.read_text_file(request, cancel).await
    }

    async fn write_text_file(
        &self,
        request: WriteTextFileRequest,
        cancel: &CancellationToken,
    ) -> Result<WriteTextFileResponse, Error> {
        self.inner.write_text_file(request, cancel).await
    }

    async fn create_terminal(
        &self,
        request: CreateTerminalRequest,
        cancel: &CancellationToken,
    ) -> Result<CreateTerminalResponse, Error> {
        self.inner.create_terminal(request, cancel).await
    }

    async fn terminal_output(
        &self,
        request: TerminalOutputRequest,
        cancel: &CancellationToken,
    ) -> Result<TerminalOutputResponse, Error> {
        self.inner.terminal_output(request, cancel).await
    }

    async fn wait_for_terminal_exit(
        &self,
        request: WaitForTerminalExitRequest,
        cancel: &CancellationToken,
    ) -> Result<WaitForTerminalExitResponse, Error> {
        self.inner.wait_for_terminal_exit(request, cancel).await
    }

    async fn kill_terminal(
        &self,
        request: KillTerminalRequest,
    ) -> Result<KillTerminalResponse, Error> {
        self.inner.kill_terminal(request).await
    }

    async fn release_terminal(
        &self,
        request: ReleaseTerminalRequest,
    ) -> Result<ReleaseTerminalResponse, Error> {
        self.inner.release_terminal(request).await
    }
}

fn validate_additional_directories(
    cwd: &std::path::Path,
    dirs: Vec<PathBuf>,
) -> Result<Vec<PathBuf>, Error> {
    let mut cleaned = Vec::new();
    for dir in dirs {
        if !dir.is_absolute() {
            return Err(Error::invalid_params()
                .data("all additionalDirectories entries must be absolute paths"));
        }
        if dir != cwd && !cleaned.contains(&dir) {
            cleaned.push(dir);
        }
    }
    Ok(cleaned)
}

/// Construct the ACP v1 server builder wired with baseline, config-option, multi-root, and
/// persistent session (`load`, `resume`, `list`, `delete`, `set_title`) handlers.
pub fn build_acp_agent(
    default_config: AgentConfig,
    llm_factory: Arc<dyn LlmClientFactory>,
) -> agent_client_protocol::v1::Builder<
    Agent,
    impl HandleDispatchFrom<Client> + 'static,
    NullRun,
    NullClose,
> {
    let state = Arc::new(ServerState::new(default_config, llm_factory));

    let init_state = state.clone();
    let new_session_state = state.clone();
    let load_session_state = state.clone();
    let resume_session_state = state.clone();
    let list_sessions_state = state.clone();
    let delete_session_state = state.clone();
    let set_title_state = state.clone();
    let set_config_state = state.clone();
    let prompt_state = state.clone();
    let cancel_state = state;

    Agent
        .v1()
        .name("pingpong-acp")
        .on_receive_request(
            async move |req: InitializeRequest, responder, _cx| {
                info!(
                    client_protocol = %req.protocol_version,
                    read_text_file = req.client_capabilities.fs.read_text_file,
                    write_text_file = req.client_capabilities.fs.write_text_file,
                    terminal = req.client_capabilities.terminal,
                    "Handling ACP initialize"
                );
                if let Ok(mut caps) = init_state.client_capabilities.write() {
                    *caps = req.client_capabilities;
                }

                let response = InitializeResponse::new(ProtocolVersion::V1)
                    .agent_info(
                        Implementation::new("pingpong-acp", env!("CARGO_PKG_VERSION"))
                            .title("PingPong ACP"),
                    )
                    .auth_methods(vec![])
                    .agent_capabilities(
                        AgentCapabilities::new()
                            .load_session(true)
                            .prompt_capabilities(PromptCapabilities::new().embedded_context(true))
                            .session_capabilities(
                                SessionCapabilities::new()
                                    .additional_directories(
                                        SessionAdditionalDirectoriesCapabilities::new(),
                                    )
                                    .list(SessionListCapabilities::new())
                                    .resume(SessionResumeCapabilities::new())
                                    .delete(SessionDeleteCapabilities::new())
                                    .title(SessionTitleCapabilities::new()),
                            ),
                    );
                responder.respond(response)
            },
            on_receive_request!(),
        )
        .on_receive_request(
            async move |req: NewSessionRequest, responder, _cx| {
                if !req.cwd.is_absolute() {
                    return responder.respond_with_error(
                        Error::invalid_params().data("cwd must be an absolute path"),
                    );
                }

                let additional_directories =
                    match validate_additional_directories(&req.cwd, req.additional_directories) {
                        Ok(dirs) => dirs,
                        Err(err) => return responder.respond_with_error(err),
                    };

                let session_id = SessionId::new(Uuid::new_v4().to_string());
                let config = new_session_state.default_config.clone();
                let options = build_session_config_options(&config);

                info!(
                    session_id = %session_id,
                    cwd = %req.cwd.display(),
                    additional_directories = additional_directories.len(),
                    mcp_servers = req.mcp_servers.len(),
                    implementer = %config.implementer.model,
                    reviewer = %config.reviewer.model,
                    max_rounds = %config.max_review_rounds,
                    yolo_mode = config.yolo_mode,
                    "Created new ACP session"
                );

                let entry = Arc::new(SessionState {
                    session_id: session_id.clone(),
                    cwd: req.cwd.clone(),
                    meta: Mutex::new(SessionMeta {
                        additional_directories,
                        title: None,
                        user_set_title: false,
                        updated_at: utc_now_iso8601(),
                    }),
                    mcp_servers: Mutex::new(req.mcp_servers.clone()),
                    mcp_manager: OnceCell::new(),
                    config: Mutex::new(config),
                    histories: std::sync::Mutex::new(ConversationHistories::default()),
                    replay_updates: Mutex::new(Vec::new()),
                    permissions: Arc::new(Mutex::new(PermissionPolicy::default())),
                    child_pool: Arc::new(ChildSessionPool::new()),
                    active_cancel: Mutex::new(None),
                    persist_lock: Mutex::new(()),
                    is_deleted: AtomicBool::new(false),
                });

                new_session_state.persist_session(&entry).await;

                if !req.mcp_servers.is_empty() {
                    let entry_bg = entry.clone();
                    tokio::spawn(async move {
                        let servers = entry_bg.mcp_servers.lock().await.clone();
                        let _ = entry_bg
                            .mcp_manager
                            .get_or_init(|| async {
                                Arc::new(
                                    McpManager::connect_all(servers, entry_bg.cwd.clone()).await,
                                )
                            })
                            .await;
                    });
                }

                if let Ok(mut map) = new_session_state.sessions.write() {
                    map.insert(session_id.clone(), entry);
                }

                responder.respond(NewSessionResponse::new(session_id).config_options(options))
            },
            on_receive_request!(),
        )
        .on_receive_request(
            async move |req: LoadSessionRequest, responder, cx| {
                if !req.cwd.is_absolute() {
                    return responder.respond_with_error(
                        Error::invalid_params().data("cwd must be an absolute path"),
                    );
                }
                let additional_directories =
                    match validate_additional_directories(&req.cwd, req.additional_directories) {
                        Ok(dirs) => dirs,
                        Err(err) => return responder.respond_with_error(err),
                    };

                let Some(session) = load_session_state.get_or_restore_session(&req.session_id)
                else {
                    return responder.respond_with_error(
                        schema::Error::session_not_found(req.session_id).into(),
                    );
                };

                {
                    let mut meta = session.meta.lock().await;
                    meta.additional_directories = additional_directories;
                }
                if !req.mcp_servers.is_empty() {
                    *session.mcp_servers.lock().await = req.mcp_servers;
                    if session.mcp_manager.get().is_none() {
                        let entry_bg = session.clone();
                        tokio::spawn(async move {
                            let servers = entry_bg.mcp_servers.lock().await.clone();
                            let _ = entry_bg
                                .mcp_manager
                                .get_or_init(|| async {
                                    Arc::new(
                                        McpManager::connect_all(servers, entry_bg.cwd.clone())
                                            .await,
                                    )
                                })
                                .await;
                        });
                    }
                }

                let client_caps = load_session_state
                    .client_capabilities
                    .read()
                    .map(|c| c.clone())
                    .unwrap_or_default();
                let replay_log = session.replay_updates.lock().await.clone();

                info!(
                    session_id = %req.session_id,
                    replayed_updates = replay_log.len(),
                    "Loaded persisted ACP session"
                );

                // Replay all saved history updates BEFORE sending `LoadSessionResponse`.
                for update in &replay_log {
                    if let Some(adapted) = adapt_update_for_replay(update, &client_caps) {
                        let _ = cx.send_notification(SessionNotification::new(
                            req.session_id.clone(),
                            adapted,
                        ));
                    }
                }

                let options = {
                    let cfg = session.config.lock().await;
                    build_session_config_options(&cfg)
                };
                load_session_state.persist_session(&session).await;

                responder.respond(LoadSessionResponse::new().config_options(options))
            },
            on_receive_request!(),
        )
        .on_receive_request(
            async move |req: ResumeSessionRequest, responder, _cx| {
                if !req.cwd.is_absolute() {
                    return responder.respond_with_error(
                        Error::invalid_params().data("cwd must be an absolute path"),
                    );
                }
                let additional_directories =
                    match validate_additional_directories(&req.cwd, req.additional_directories) {
                        Ok(dirs) => dirs,
                        Err(err) => return responder.respond_with_error(err),
                    };

                let Some(session) = resume_session_state.get_or_restore_session(&req.session_id)
                else {
                    return responder.respond_with_error(
                        schema::Error::session_not_found(req.session_id).into(),
                    );
                };

                {
                    let mut meta = session.meta.lock().await;
                    meta.additional_directories = additional_directories;
                }
                if !req.mcp_servers.is_empty() {
                    *session.mcp_servers.lock().await = req.mcp_servers;
                    if session.mcp_manager.get().is_none() {
                        let entry_bg = session.clone();
                        tokio::spawn(async move {
                            let servers = entry_bg.mcp_servers.lock().await.clone();
                            let _ = entry_bg
                                .mcp_manager
                                .get_or_init(|| async {
                                    Arc::new(
                                        McpManager::connect_all(servers, entry_bg.cwd.clone())
                                            .await,
                                    )
                                })
                                .await;
                        });
                    }
                }

                let options = {
                    let cfg = session.config.lock().await;
                    build_session_config_options(&cfg)
                };
                resume_session_state.persist_session(&session).await;

                info!(session_id = %req.session_id, "Resumed persisted ACP session");
                // Per ACP-RESUME-002: do NOT replay history updates on `session/resume`.
                responder.respond(ResumeSessionResponse::new().config_options(options))
            },
            on_receive_request!(),
        )
        .on_receive_request(
            async move |req: ListSessionsRequest, responder, _cx| {
                if let Some(ref cwd) = req.cwd
                    && !cwd.is_absolute()
                {
                    return responder.respond_with_error(
                        Error::invalid_params().data("cwd filter must be an absolute path"),
                    );
                }

                let offset = match req.cursor.as_deref() {
                    None => 0usize,
                    Some(raw) => match parse_list_cursor(raw) {
                        Some(n) => n,
                        None => {
                            return responder.respond_with_error(
                                Error::invalid_params().data("invalid pagination cursor"),
                            );
                        }
                    },
                };

                let all = list_sessions_state.store.list(req.cwd.as_deref());
                if offset > all.len() {
                    return responder.respond_with_error(
                        Error::invalid_params().data("pagination cursor out of range"),
                    );
                }

                let end = (offset + LIST_PAGE_SIZE).min(all.len());
                let page = all[offset..end].to_vec();
                let next_cursor = if end < all.len() {
                    Some(format!("offset:{end}"))
                } else {
                    None
                };

                let mut resp = ListSessionsResponse::new(page);
                if let Some(cur) = next_cursor {
                    resp = resp.next_cursor(cur);
                }
                responder.respond(resp)
            },
            on_receive_request!(),
        )
        .on_receive_request(
            async move |req: DeleteSessionRequest, responder, _cx| {
                if let Some(session) = delete_session_state
                    .sessions
                    .write()
                    .ok()
                    .and_then(|mut map| map.remove(&req.session_id))
                {
                    // Serialize with any in-flight persist_session so a finishing turn cannot
                    // resurrect the deleted file on disk.
                    let _guard = session.persist_lock.lock().await;
                    session.is_deleted.store(true, Ordering::SeqCst);
                    let active = session.active_cancel.lock().await;
                    if let Some(token) = active.as_ref() {
                        token.cancel();
                    }
                    drop(active);
                    session.child_pool.shutdown_all().await;
                }

                if let Err(err) = delete_session_state.store.delete(req.session_id.0.as_ref()) {
                    warn!(session_id = %req.session_id, error = %err, "Failed to delete session file");
                } else {
                    info!(session_id = %req.session_id, "Deleted persisted ACP session");
                }

                responder.respond(DeleteSessionResponse::new())
            },
            on_receive_request!(),
        )
        .on_receive_request(
            async move |req: SetSessionTitleRequest, responder, cx| {
                let Some(normalized) = normalize_title(&req.title) else {
                    return responder.respond_with_error(
                        Error::invalid_params().data("session title must not be empty"),
                    );
                };

                let was_active = set_title_state.get_active_session(&req.session_id).is_some();
                let Some(session) = set_title_state.get_or_restore_session(&req.session_id) else {
                    return responder.respond_with_error(
                        schema::Error::session_not_found(req.session_id).into(),
                    );
                };

                let updated_at = utc_now_iso8601();
                {
                    let mut meta = session.meta.lock().await;
                    meta.title = Some(normalized.clone());
                    meta.user_set_title = true;
                    meta.updated_at = updated_at.clone();
                }
                set_title_state.persist_session(&session).await;

                if was_active {
                    let _ = cx.send_notification(SessionNotification::new(
                        req.session_id.clone(),
                        SessionUpdate::SessionInfoUpdate(
                            SessionInfoUpdate::new()
                                .title(normalized.clone())
                                .updated_at(updated_at),
                        ),
                    ));
                }

                responder.respond(SetSessionTitleResponse::new(normalized))
            },
            on_receive_request!(),
        )
        .on_receive_request(
            async move |req: SetSessionConfigOptionRequest, responder, _cx| {
                let Some(session) = set_config_state.get_or_restore_session(&req.session_id) else {
                    return responder.respond_with_error(
                        schema::Error::session_not_found(req.session_id).into(),
                    );
                };

                let updated = {
                    let mut cfg = session.config.lock().await;
                    let config_id = req.config_id.0.as_ref();

                    let apply_result: Result<(), String> = match config_id {
                        CONFIG_ID_IMPLEMENTER_MODEL => match req.value.as_value_id() {
                            Some(val)
                                if cfg
                                    .implementer_model_options
                                    .iter()
                                    .any(|m| m == val.0.as_ref()) =>
                            {
                                cfg.set_implementer_model(val.0.to_string());
                                Ok(())
                            }
                            Some(val) => Err(format!(
                                "unsupported implementer_model '{}'; must be one of the advertised options",
                                val.0
                            )),
                            None => Err("implementer_model expects a string model id".to_string()),
                        },
                        CONFIG_ID_REVIEWER_MODEL => match req.value.as_value_id() {
                            Some(val)
                                if cfg
                                    .reviewer_model_options
                                    .iter()
                                    .any(|m| m == val.0.as_ref()) =>
                            {
                                cfg.set_reviewer_model(val.0.to_string());
                                Ok(())
                            }
                            Some(val) => Err(format!(
                                "unsupported reviewer_model '{}'; must be one of the advertised options",
                                val.0
                            )),
                            None => Err("reviewer_model expects a string model id".to_string()),
                        },
                        CONFIG_ID_PINGPONG_ENABLED => {
                            if let Some(b) = req.value.as_bool() {
                                cfg.pingpong_enabled = b;
                                Ok(())
                            } else if let Some(val) = req.value.as_value_id() {
                                match val.0.as_ref() {
                                    "on" => {
                                        cfg.pingpong_enabled = true;
                                        Ok(())
                                    }
                                    "off" => {
                                        cfg.pingpong_enabled = false;
                                        Ok(())
                                    }
                                    _ => Err("pingpong_enabled must be 'on' or 'off'".to_string()),
                                }
                            } else {
                                Err("pingpong_enabled must be 'on' or 'off'".to_string())
                            }
                        }
                        CONFIG_ID_MAX_REVIEW_ROUNDS => match req.value.as_value_id() {
                            Some(val) => {
                                let allowed = allowed_round_option_values(cfg.max_review_rounds);
                                if allowed.iter().any(|v| v == val.0.as_ref())
                                    && let Some(parsed) = ReviewRoundLimit::parse(val.0.as_ref())
                                {
                                    cfg.max_review_rounds = parsed;
                                    Ok(())
                                } else {
                                    Err("unsupported max_review_rounds option value".to_string())
                                }
                            }
                            _ => Err("max_review_rounds expects a string value".to_string()),
                        },
                        CONFIG_ID_REVIEWER_CAN_RUN_TESTS => {
                            if let Some(b) = req.value.as_bool() {
                                cfg.reviewer_can_run_tests = b;
                                Ok(())
                            } else if let Some(val) = req.value.as_value_id() {
                                match val.0.as_ref() {
                                    "true" => {
                                        cfg.reviewer_can_run_tests = true;
                                        Ok(())
                                    }
                                    "false" => {
                                        cfg.reviewer_can_run_tests = false;
                                        Ok(())
                                    }
                                    _ => Err(
                                        "reviewer_can_run_tests must be 'true' or 'false'"
                                            .to_string(),
                                    ),
                                }
                            } else {
                                Err("reviewer_can_run_tests must be 'true' or 'false'".to_string())
                            }
                        }
                        CONFIG_ID_YOLO_MODE => {
                            if let Some(b) = req.value.as_bool() {
                                cfg.yolo_mode = b;
                                Ok(())
                            } else if let Some(val) = req.value.as_value_id() {
                                match val.0.as_ref() {
                                    "yolo" => {
                                        cfg.yolo_mode = true;
                                        Ok(())
                                    }
                                    "ask" => {
                                        cfg.yolo_mode = false;
                                        Ok(())
                                    }
                                    _ => Err("yolo_mode must be 'ask' or 'yolo'".to_string()),
                                }
                            } else {
                                Err("yolo_mode must be 'ask' or 'yolo'".to_string())
                            }
                        }
                        other => Err(format!("unknown config option '{other}'")),
                    };

                    match apply_result {
                        Ok(()) => {
                            info!(
                                session_id = %req.session_id,
                                config_id = %config_id,
                                "Updated session config option"
                            );
                            Ok(build_session_config_options(&cfg))
                        }
                        Err(msg) => Err(msg),
                    }
                };

                match updated {
                    Ok(opts) => {
                        set_config_state.persist_session(&session).await;
                        responder.respond(SetSessionConfigOptionResponse::new(opts))
                    }
                    Err(msg) => responder.respond_with_error(Error::invalid_params().data(msg)),
                }
            },
            on_receive_request!(),
        )
        .on_receive_request(
            async move |req: PromptRequest, responder, cx| {
                let Some(session) = prompt_state.get_or_restore_session(&req.session_id) else {
                    return responder.respond_with_error(
                        schema::Error::session_not_found(req.session_id).into(),
                    );
                };

                // Atomically register a turn cancellation token; reject overlapping turns.
                let turn_cancel = CancellationToken::new();
                {
                    let mut active = session.active_cancel.lock().await;
                    if active.is_some() {
                        return responder.respond_with_error(
                            Error::invalid_params()
                                .data("a prompt turn is already active for this session"),
                        );
                    }
                    *active = Some(turn_cancel.clone());
                }

                // Record user prompt chunks into the persisted replay log and derive a default
                // title if none has been set yet.
                let new_auto_title: Option<(String, String)> = {
                    let mut log = session.replay_updates.lock().await;
                    for block in &req.prompt {
                        record_replay_update(
                            &mut log,
                            &SessionUpdate::UserMessageChunk(ContentChunk::new(block.clone())),
                        );
                    }
                    let mut meta = session.meta.lock().await;
                    let now = utc_now_iso8601();
                    meta.updated_at = now.clone();
                    if meta.title.is_none()
                        && !meta.user_set_title
                        && let Some(derived) = derive_title_from_prompt(&req.prompt)
                    {
                        meta.title = Some(derived.clone());
                        Some((derived, now))
                    } else {
                        None
                    }
                };
                if let Some((title, updated_at)) = new_auto_title {
                    let _ = cx.send_notification(SessionNotification::new(
                        req.session_id.clone(),
                        SessionUpdate::SessionInfoUpdate(
                            SessionInfoUpdate::new().title(title).updated_at(updated_at),
                        ),
                    ));
                }
                prompt_state.persist_session(&session).await;

                let config_snapshot = session.config.lock().await.clone();
                let additional_directories = session.meta.lock().await.additional_directories.clone();
                let live_bridge = LiveAcpBridge::new(
                    cx.clone(),
                    prompt_state.client_capabilities.clone(),
                );
                let bridge: Arc<dyn AcpClientBridge> = Arc::new(RecordingAcpBridge::new(
                    live_bridge,
                    session.clone(),
                    prompt_state.clone(),
                ));
                let llm_factory = prompt_state.llm_factory.clone();
                let state_for_task = prompt_state.clone();
                let request_cancellation = responder.cancellation();

                // Spawn outside the dispatch loop so incoming `session/cancel`,
                // `fs/*`, `terminal/*`, and `session/request_permission` responses
                // are processed concurrently without deadlocking.
                cx.spawn(async move {
                    // Propagate protocol-level `$/cancel_request` into the turn token.
                    let cancel_watcher_token = turn_cancel.clone();
                    let cancel_watcher = tokio::spawn(async move {
                        request_cancellation.cancelled().await;
                        cancel_watcher_token.cancel();
                    });

                    // Ensure stdio MCP servers (if any) have completed handshake before the turn starts.
                    let mcp_servers_snapshot = session.mcp_servers.lock().await.clone();
                    let mcp_manager = if !mcp_servers_snapshot.is_empty() {
                        Some(
                            session
                                .mcp_manager
                                .get_or_init(|| async {
                                    Arc::new(
                                        McpManager::connect_all(
                                            mcp_servers_snapshot,
                                            session.cwd.clone(),
                                        )
                                        .await,
                                    )
                                })
                                .await
                                .clone(),
                        )
                    } else {
                        None
                    };

                    // Sync round-level LLM history checkpoints to disk so even a sudden kill
                    // preserves completed rounds' full model memory.
                    let session_for_ckpt = session.clone();
                    let state_for_ckpt = state_for_task.clone();
                    let checkpoint_hook: HistoryCheckpointHook =
                        Arc::new(move |hist: &ConversationHistories| {
                            if let Ok(mut guard) = session_for_ckpt.histories.lock() {
                                *guard = hist.clone();
                            }
                            let sess = session_for_ckpt.clone();
                            let st = state_for_ckpt.clone();
                            tokio::spawn(async move {
                                st.persist_session(&sess).await;
                            });
                        });

                    let orchestrator = DualModelOrchestrator::new(
                        req.session_id.clone(),
                        session.cwd.clone(),
                        config_snapshot,
                        bridge,
                        session.permissions.clone(),
                        llm_factory,
                    )
                    .with_additional_directories(additional_directories)
                    .with_mcp(mcp_manager)
                    .with_child_pool(session.child_pool.clone())
                    .with_history_checkpoint(checkpoint_hook);

                    // Work on a cloned history buffer so `session.histories` stays unlocked for
                    // concurrent incremental persistence during the turn.
                    let mut working_histories = session
                        .histories
                        .lock()
                        .map(|h| h.clone())
                        .unwrap_or_default();
                    let outcome_result = orchestrator
                        .run_turn(&req.prompt, &mut working_histories, &turn_cancel)
                        .await;

                    if let Ok(mut guard) = session.histories.lock() {
                        *guard = working_histories;
                    }
                    {
                        let mut meta = session.meta.lock().await;
                        meta.updated_at = utc_now_iso8601();
                    }
                    state_for_task.persist_session(&session).await;

                    cancel_watcher.abort();
                    {
                        let mut active = session.active_cancel.lock().await;
                        *active = None;
                    }

                    match outcome_result {
                        Ok(outcome) => {
                            info!(
                                session_id = %req.session_id,
                                stop_reason = ?outcome.stop_reason,
                                rounds = outcome.rounds_completed,
                                verdict = ?outcome.final_verdict,
                                "Prompt turn finished"
                            );
                            responder.respond(PromptResponse::new(outcome.stop_reason))
                        }
                        Err(OrchestratorError::Llm(LlmError::Cancelled)) => {
                            debug!(session_id = %req.session_id, "Prompt turn cancelled");
                            responder.respond(PromptResponse::new(StopReason::Cancelled))
                        }
                        Err(err) => {
                            error!(session_id = %req.session_id, error = %err, "Prompt turn failed");
                            responder
                                .respond_with_error(Error::internal_error().data(err.to_string()))
                        }
                    }
                })
            },
            on_receive_request!(),
        )
        .on_receive_notification(
            async move |notif: CancelNotification, _cx| {
                if let Some(session) = cancel_state.get_active_session(&notif.session_id) {
                    let active = session.active_cancel.lock().await;
                    if let Some(token) = active.as_ref() {
                        info!(session_id = %notif.session_id, "Cancelling active prompt turn");
                        token.cancel();
                    } else {
                        debug!(
                            session_id = %notif.session_id,
                            "Received session/cancel for idle session"
                        );
                    }
                } else {
                    warn!(
                        session_id = %notif.session_id,
                        "Received session/cancel for unknown session"
                    );
                }
                Ok(())
            },
            on_receive_notification!(),
        )
}

fn parse_list_cursor(raw: &str) -> Option<usize> {
    let rest = raw.strip_prefix("offset:")?;
    let n: usize = rest.parse().ok()?;
    if n == 0 { None } else { Some(n) }
}

/// Build ACP `SessionConfigOption` descriptors shown in Zed's composer UI.
pub fn build_session_config_options(config: &AgentConfig) -> Vec<SessionConfigOption> {
    let impl_options: Vec<SessionConfigSelectOption> = config
        .implementer_model_options
        .iter()
        .map(|m| SessionConfigSelectOption::new(m.clone(), m.clone()))
        .collect();

    let rev_options: Vec<SessionConfigSelectOption> = config
        .reviewer_model_options
        .iter()
        .map(|m| SessionConfigSelectOption::new(m.clone(), m.clone()))
        .collect();

    let round_options: Vec<SessionConfigSelectOption> =
        allowed_round_option_values(config.max_review_rounds)
            .into_iter()
            .map(|val| match val.as_str() {
                "unlimited" => SessionConfigSelectOption::new(
                    "unlimited",
                    "Unlimited (until approved or stopped)",
                )
                .description("No round limit; stops when Reviewer approves or you cancel"),
                "forever" => SessionConfigSelectOption::new(
                    "forever",
                    "Continuous (until manually stopped)",
                )
                .description(
                    "Never stops automatically; keeps ping-ponging even after approval until cancelled",
                ),
                "1" => SessionConfigSelectOption::new("1", "1 round"),
                other => SessionConfigSelectOption::new(other.to_string(), format!("{other} rounds")),
            })
            .collect();

    let reviewer_test_options = vec![
        SessionConfigSelectOption::new("false", "Disabled (read-only files)")
            .description("Reviewer inspects files and diffs only"),
        SessionConfigSelectOption::new("true", "Enabled (allow test/lint commands)")
            .description("Reviewer may also run read-only test/lint commands"),
    ];

    let pingpong_options = vec![
        SessionConfigSelectOption::new("on", "Ping-Pong (Implementer ↔ Reviewer)")
            .description("Run the full Implementer and read-only Reviewer loop"),
        SessionConfigSelectOption::new("off", "Direct (Implementer only)")
            .description("Skip Reviewer and final synthesis for fast Q&A and lower token usage"),
    ];

    let yolo_options = vec![
        SessionConfigSelectOption::new("ask", "Ask before edits & commands")
            .description("Request user permission before modifying files or running commands"),
        SessionConfigSelectOption::new("yolo", "YOLO (auto-approve all)")
            .description("Automatically allow all file edits, deletions, commands, and MCP tools without prompting"),
    ];

    vec![
        SessionConfigOption::select(
            CONFIG_ID_YOLO_MODE,
            "Permission Mode",
            if config.yolo_mode { "yolo" } else { "ask" },
            yolo_options,
        )
        .description(
            "Control whether file edits and commands require confirmation or run automatically",
        )
        .category(SessionConfigOptionCategory::Mode),
        SessionConfigOption::select(
            CONFIG_ID_PINGPONG_ENABLED,
            "Review Loop",
            if config.pingpong_enabled { "on" } else { "off" },
            pingpong_options,
        )
        .description(
            "Toggle between multi-round Implementer ↔ Reviewer ping-pong and direct Implementer-only responses",
        )
        .category(SessionConfigOptionCategory::ModelConfig),
        SessionConfigOption::select(
            CONFIG_ID_IMPLEMENTER_MODEL,
            "Implementer Model",
            config.implementer.model.clone(),
            impl_options,
        )
        .description("Model A responsible for planning and applying code changes")
        .category(SessionConfigOptionCategory::Model),
        SessionConfigOption::select(
            CONFIG_ID_REVIEWER_MODEL,
            "Reviewer Model",
            config.reviewer.model.clone(),
            rev_options,
        )
        .description("Model B responsible for read-only code review and approval")
        .category(SessionConfigOptionCategory::Other(
            "_reviewer_model".to_string(),
        )),
        SessionConfigOption::select(
            CONFIG_ID_MAX_REVIEW_ROUNDS,
            "Max Review Rounds",
            config.max_review_rounds.config_value(),
            round_options,
        )
        .description("Maximum Implementer-Reviewer iterations before stopping (or Unlimited / Continuous)")
        .category(SessionConfigOptionCategory::ModelConfig),
        SessionConfigOption::select(
            CONFIG_ID_REVIEWER_CAN_RUN_TESTS,
            "Reviewer Test Execution",
            if config.reviewer_can_run_tests {
                "true"
            } else {
                "false"
            },
            reviewer_test_options,
        )
        .description("Allow the Reviewer model to run read-only verification commands")
        .category(SessionConfigOptionCategory::ModelConfig),
    ]
}

fn allowed_round_option_values(current: ReviewRoundLimit) -> Vec<String> {
    let mut nums = vec![1usize, 2, 3, 4, 5, 6, 8, 10];
    if let ReviewRoundLimit::Finite(n) = current {
        let clamped = n.max(1);
        if !nums.contains(&clamped) {
            nums.push(clamped);
            nums.sort_unstable();
        }
    }
    let mut values: Vec<String> = nums.into_iter().map(|n| n.to_string()).collect();
    values.push("unlimited".to_string());
    values.push("forever".to_string());
    values
}
