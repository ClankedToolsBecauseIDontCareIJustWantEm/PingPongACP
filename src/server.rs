use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, RwLock};

use agent_client_protocol::schema::ProtocolVersion;
use agent_client_protocol::v1::schema::{
    self, AgentCapabilities, CancelNotification, ClientCapabilities, Implementation,
    InitializeRequest, InitializeResponse, McpServer, NewSessionRequest, NewSessionResponse,
    PromptCapabilities, PromptRequest, PromptResponse, SessionAdditionalDirectoriesCapabilities,
    SessionCapabilities, SessionConfigOption, SessionConfigOptionCategory,
    SessionConfigSelectOption, SessionId, SetSessionConfigOptionRequest,
    SetSessionConfigOptionResponse, StopReason,
};
use agent_client_protocol::{
    Agent, Client, Error, HandleDispatchFrom, NullClose, NullRun, on_receive_notification,
    on_receive_request,
};
use tokio::sync::{Mutex, OnceCell};
use tokio_util::sync::CancellationToken;
use tracing::{debug, error, info, warn};
use uuid::Uuid;

use crate::acp_bridge::LiveAcpBridge;
use crate::config::AgentConfig;
use crate::llm::{LlmClientFactory, LlmError};
use crate::mcp::McpManager;
use crate::orchestrator::{ConversationHistories, DualModelOrchestrator, OrchestratorError};
use crate::tools::PermissionPolicy;

pub const CONFIG_ID_IMPLEMENTER_MODEL: &str = "implementer_model";
pub const CONFIG_ID_REVIEWER_MODEL: &str = "reviewer_model";
pub const CONFIG_ID_MAX_REVIEW_ROUNDS: &str = "max_review_rounds";
pub const CONFIG_ID_REVIEWER_CAN_RUN_TESTS: &str = "reviewer_can_run_tests";
pub const CONFIG_ID_YOLO_MODE: &str = "yolo_mode";

struct SessionState {
    cwd: PathBuf,
    additional_directories: Vec<PathBuf>,
    mcp_servers: Vec<McpServer>,
    mcp_manager: OnceCell<Arc<McpManager>>,
    config: Mutex<AgentConfig>,
    histories: Mutex<ConversationHistories>,
    permissions: Arc<Mutex<PermissionPolicy>>,
    active_cancel: Mutex<Option<CancellationToken>>,
}

struct ServerState {
    client_capabilities: Arc<RwLock<ClientCapabilities>>,
    sessions: RwLock<HashMap<SessionId, Arc<SessionState>>>,
    default_config: AgentConfig,
    llm_factory: Arc<dyn LlmClientFactory>,
}

impl ServerState {
    fn new(default_config: AgentConfig, llm_factory: Arc<dyn LlmClientFactory>) -> Self {
        Self {
            client_capabilities: Arc::new(RwLock::new(ClientCapabilities::default())),
            sessions: RwLock::new(HashMap::new()),
            default_config,
            llm_factory,
        }
    }

    fn get_session(&self, id: &SessionId) -> Option<Arc<SessionState>> {
        self.sessions
            .read()
            .ok()
            .and_then(|map| map.get(id).cloned())
    }
}

/// Construct the ACP v1 server builder wired with all baseline and config-option handlers.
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
    let set_config_state = state.clone();
    let prompt_state = state.clone();
    let cancel_state = state;

    Agent
        .v1()
        .name("dual-acp")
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
                        Implementation::new("dual-acp", env!("CARGO_PKG_VERSION"))
                            .title("Dual-Model Review Agent"),
                    )
                    .auth_methods(vec![])
                    .agent_capabilities(
                        AgentCapabilities::new()
                            .prompt_capabilities(PromptCapabilities::new().embedded_context(true))
                            .session_capabilities(
                                SessionCapabilities::new().additional_directories(
                                    SessionAdditionalDirectoriesCapabilities::new(),
                                ),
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

                let mut additional_directories = Vec::new();
                for dir in req.additional_directories {
                    if !dir.is_absolute() {
                        return responder.respond_with_error(
                            Error::invalid_params()
                                .data("all additionalDirectories entries must be absolute paths"),
                        );
                    }
                    if dir != req.cwd && !additional_directories.contains(&dir) {
                        additional_directories.push(dir);
                    }
                }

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
                    max_rounds = config.max_review_rounds,
                    yolo_mode = config.yolo_mode,
                    "Created new ACP session"
                );

                let entry = Arc::new(SessionState {
                    cwd: req.cwd.clone(),
                    additional_directories,
                    mcp_servers: req.mcp_servers.clone(),
                    mcp_manager: OnceCell::new(),
                    config: Mutex::new(config),
                    histories: Mutex::new(ConversationHistories::default()),
                    permissions: Arc::new(Mutex::new(PermissionPolicy::default())),
                    active_cancel: Mutex::new(None),
                });

                if !req.mcp_servers.is_empty() {
                    let entry_bg = entry.clone();
                    tokio::spawn(async move {
                        let _ = entry_bg
                            .mcp_manager
                            .get_or_init(|| async {
                                Arc::new(
                                    McpManager::connect_all(
                                        entry_bg.mcp_servers.clone(),
                                        entry_bg.cwd.clone(),
                                    )
                                    .await,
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
            async move |req: SetSessionConfigOptionRequest, responder, _cx| {
                let Some(session) = set_config_state.get_session(&req.session_id) else {
                    return responder.respond_with_error(
                        schema::Error::session_not_found(req.session_id).into(),
                    );
                };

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
                    CONFIG_ID_MAX_REVIEW_ROUNDS => match req.value.as_value_id() {
                        Some(val) => match val.0.parse::<usize>() {
                            Ok(n) if allowed_round_values(cfg.max_review_rounds).contains(&n) => {
                                cfg.max_review_rounds = n;
                                Ok(())
                            }
                            _ => Err("unsupported max_review_rounds option value".to_string()),
                        },
                        _ => Err("max_review_rounds expects a string integer value".to_string()),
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
                                    "reviewer_can_run_tests must be 'true' or 'false'".to_string()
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
                        let updated = build_session_config_options(&cfg);
                        info!(
                            session_id = %req.session_id,
                            config_id = %config_id,
                            "Updated session config option"
                        );
                        responder.respond(SetSessionConfigOptionResponse::new(updated))
                    }
                    Err(msg) => responder.respond_with_error(Error::invalid_params().data(msg)),
                }
            },
            on_receive_request!(),
        )
        .on_receive_request(
            async move |req: PromptRequest, responder, cx| {
                let Some(session) = prompt_state.get_session(&req.session_id) else {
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

                let config_snapshot = session.config.lock().await.clone();
                let bridge = Arc::new(LiveAcpBridge::new(
                    cx.clone(),
                    prompt_state.client_capabilities.clone(),
                ));
                let llm_factory = prompt_state.llm_factory.clone();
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
                    let mcp_manager = if !session.mcp_servers.is_empty() {
                        Some(
                            session
                                .mcp_manager
                                .get_or_init(|| async {
                                    Arc::new(
                                        McpManager::connect_all(
                                            session.mcp_servers.clone(),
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

                    let orchestrator = DualModelOrchestrator::new(
                        req.session_id.clone(),
                        session.cwd.clone(),
                        config_snapshot,
                        bridge,
                        session.permissions.clone(),
                        llm_factory,
                    )
                    .with_additional_directories(session.additional_directories.clone())
                    .with_mcp(mcp_manager);

                    let outcome_result = {
                        let mut histories = session.histories.lock().await;
                        orchestrator
                            .run_turn(&req.prompt, &mut histories, &turn_cancel)
                            .await
                    };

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
                if let Some(session) = cancel_state.get_session(&notif.session_id) {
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

    let round_values = allowed_round_values(config.max_review_rounds);
    let round_options: Vec<SessionConfigSelectOption> = round_values
        .into_iter()
        .map(|n| {
            let label = if n == 1 {
                "1 round".to_string()
            } else {
                format!("{n} rounds")
            };
            SessionConfigSelectOption::new(n.to_string(), label)
        })
        .collect();

    let reviewer_test_options = vec![
        SessionConfigSelectOption::new("false", "Disabled (read-only files)")
            .description("Reviewer inspects files and diffs only"),
        SessionConfigSelectOption::new("true", "Enabled (allow test/lint commands)")
            .description("Reviewer may also run read-only test/lint commands"),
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
        .description("Control whether file edits and commands require confirmation or run automatically")
        .category(SessionConfigOptionCategory::Mode),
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
            config.max_review_rounds.to_string(),
            round_options,
        )
        .description("Maximum Implementer-Reviewer iterations before stopping")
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

fn allowed_round_values(current: usize) -> Vec<usize> {
    let mut round_values = vec![1usize, 2, 3, 4, 5, 6, 8, 10];
    if !round_values.contains(&current) {
        round_values.push(current);
        round_values.sort_unstable();
    }
    round_values
}
