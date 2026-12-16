use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use agent_client_protocol::schema::ProtocolVersion;
use agent_client_protocol::v1::schema::{
    CancelNotification, ClientCapabilities, ContentBlock, DeleteSessionRequest,
    FileSystemCapabilities, InitializeRequest, ListSessionsRequest, LoadSessionRequest,
    NewSessionRequest, PlanCapabilities, PromptRequest, ReadTextFileRequest, ReadTextFileResponse,
    RequestPermissionOutcome, RequestPermissionRequest, RequestPermissionResponse,
    ResumeSessionRequest, SelectedPermissionOutcome, SessionId, SessionNotification, SessionUpdate,
    SetSessionConfigOptionRequest, SetSessionTitleRequest, StopReason, WriteTextFileRequest,
    WriteTextFileResponse,
};
use agent_client_protocol::{
    ByteStreams, Client, ErrorCode, on_receive_notification, on_receive_request,
};
use pingpong_acp::config::{AgentConfig, ProviderKind, ReviewRoundLimit};
use pingpong_acp::llm::DefaultLlmClientFactory;
use pingpong_acp::server::{
    CONFIG_ID_IMPLEMENTER_MODEL, CONFIG_ID_MAX_REVIEW_ROUNDS, CONFIG_ID_PINGPONG_ENABLED,
    CONFIG_ID_REVIEWER_MODEL, CONFIG_ID_YOLO_MODE, build_acp_agent,
};
use tempfile::TempDir;
use tokio::sync::Mutex;
use tokio_util::compat::{TokioAsyncReadCompatExt, TokioAsyncWriteCompatExt};

fn mock_agent_config(scenario: &str, sessions_dir: PathBuf) -> AgentConfig {
    let mut cfg = AgentConfig::default();
    cfg.implementer.model = "mock-implementer".to_string();
    cfg.implementer.provider = ProviderKind::Mock;
    cfg.reviewer.model = "mock-reviewer".to_string();
    cfg.reviewer.provider = ProviderKind::Mock;
    cfg.max_review_rounds = ReviewRoundLimit::Finite(3);
    cfg.mock_scenario = scenario.to_string();
    cfg.sessions_dir = sessions_dir;
    cfg
}

#[tokio::test]
async fn acp_v1_end_to_end_initialize_config_and_prompt() {
    let dir = TempDir::new().unwrap();
    let sessions_dir = TempDir::new().unwrap();
    let cfg = mock_agent_config("revise_once", sessions_dir.path().to_path_buf());
    let factory = Arc::new(DefaultLlmClientFactory::new(cfg.mock_scenario.clone()));

    let (client_io, agent_io) = tokio::io::duplex(64 * 1024);
    let (client_read, client_write) = tokio::io::split(client_io);
    let (agent_read, agent_write) = tokio::io::split(agent_io);

    let agent_task = tokio::spawn(async move {
        build_acp_agent(cfg, factory)
            .connect_to(ByteStreams::new(agent_write.compat_write(), agent_read.compat()))
            .await
    });

    let updates = Arc::new(Mutex::new(Vec::<SessionUpdate>::new()));
    let updates_sink = updates.clone();

    Client
        .v1()
        .name("test-client")
        .on_receive_notification(
            async move |notif: SessionNotification, _cx| {
                updates_sink.lock().await.push(notif.update);
                Ok(())
            },
            on_receive_notification!(),
        )
        .on_receive_request(
            async move |_req: RequestPermissionRequest, responder, _cx| {
                responder.respond(RequestPermissionResponse::new(
                    RequestPermissionOutcome::Selected(SelectedPermissionOutcome::new("allow_once")),
                ))
            },
            on_receive_request!(),
        )
        .on_receive_request(
            async move |req: ReadTextFileRequest, responder, _cx| {
                let text = std::fs::read_to_string(&req.path).unwrap_or_default();
                responder.respond(ReadTextFileResponse::new(text))
            },
            on_receive_request!(),
        )
        .on_receive_request(
            async move |req: WriteTextFileRequest, responder, _cx| {
                let _ = std::fs::write(&req.path, &req.content);
                responder.respond(WriteTextFileResponse::new())
            },
            on_receive_request!(),
        )
        .connect_with(
            ByteStreams::new(client_write.compat_write(), client_read.compat()),
            async move |cx| {
                // 1. initialize
                let init_resp = cx
                    .send_request(
                        InitializeRequest::new(ProtocolVersion::V1).client_capabilities(
                            ClientCapabilities::new().fs(
                                FileSystemCapabilities::new()
                                    .read_text_file(true)
                                    .write_text_file(true),
                            ),
                        ),
                    )
                    .block_task()
                    .await?;
                assert_eq!(init_resp.protocol_version, ProtocolVersion::V1);
                assert!(init_resp.auth_methods.is_empty());
                assert!(init_resp.agent_capabilities.load_session);
                assert!(
                    init_resp
                        .agent_capabilities
                        .session_capabilities
                        .additional_directories
                        .is_some()
                );
                assert!(
                    init_resp
                        .agent_capabilities
                        .session_capabilities
                        .list
                        .is_some()
                );
                assert!(
                    init_resp
                        .agent_capabilities
                        .session_capabilities
                        .resume
                        .is_some()
                );
                assert!(
                    init_resp
                        .agent_capabilities
                        .session_capabilities
                        .delete
                        .is_some()
                );
                assert!(
                    init_resp
                        .agent_capabilities
                        .session_capabilities
                        .title
                        .is_some()
                );
                assert_eq!(
                    init_resp.agent_info.as_ref().map(|i| i.name.as_str()),
                    Some("pingpong-acp")
                );

                // 2. session/new rejects relative cwd and relative additionalDirectories
                let bad_session = cx
                    .send_request(NewSessionRequest::new(PathBuf::from("relative/path")))
                    .block_task()
                    .await;
                assert_eq!(bad_session.unwrap_err().code, ErrorCode::INVALID_PARAMS);

                let bad_extra = cx
                    .send_request(
                        NewSessionRequest::new(dir.path().to_path_buf())
                            .additional_directories(vec![PathBuf::from("relative/extra")]),
                    )
                    .block_task()
                    .await;
                assert_eq!(bad_extra.unwrap_err().code, ErrorCode::INVALID_PARAMS);

                // 3. session/new with absolute cwd + additionalDirectories succeeds and exposes config options
                let extra_dir = TempDir::new().unwrap();
                let new_sess = cx
                    .send_request(
                        NewSessionRequest::new(dir.path().to_path_buf())
                            .additional_directories(vec![extra_dir.path().to_path_buf()]),
                    )
                    .block_task()
                    .await?;
                let opts = new_sess.config_options.expect("config_options present");
                assert!(opts.iter().any(|o| o.id.0.as_ref() == CONFIG_ID_YOLO_MODE));
                assert!(opts.iter().any(|o| o.id.0.as_ref() == CONFIG_ID_PINGPONG_ENABLED));
                assert!(opts.iter().any(|o| o.id.0.as_ref() == CONFIG_ID_IMPLEMENTER_MODEL));
                assert!(opts.iter().any(|o| o.id.0.as_ref() == CONFIG_ID_REVIEWER_MODEL));
                assert!(opts.iter().any(|o| o.id.0.as_ref() == CONFIG_ID_MAX_REVIEW_ROUNDS));

                // 3b. session/set_config_option toggles pingpong_enabled off -> direct turn -> on
                let pp_off = cx
                    .send_request(SetSessionConfigOptionRequest::new(
                        new_sess.session_id.clone(),
                        CONFIG_ID_PINGPONG_ENABLED,
                        "off",
                    ))
                    .block_task()
                    .await?;
                assert!(pp_off.config_options.iter().any(|o| {
                    o.id.0.as_ref() == CONFIG_ID_PINGPONG_ENABLED
                        && serde_json::to_value(o).unwrap()["currentValue"] == "off"
                }));

                let bad_pp = cx
                    .send_request(SetSessionConfigOptionRequest::new(
                        new_sess.session_id.clone(),
                        CONFIG_ID_PINGPONG_ENABLED,
                        "maybe",
                    ))
                    .block_task()
                    .await;
                assert_eq!(bad_pp.unwrap_err().code, ErrorCode::INVALID_PARAMS);

                // Direct prompt with pingpong off completes without Reviewer!
                let direct_resp = cx
                    .send_request(PromptRequest::new(
                        new_sess.session_id.clone(),
                        vec![ContentBlock::from("Quick direct question")],
                    ))
                    .block_task()
                    .await?;
                assert_eq!(direct_resp.stop_reason, StopReason::EndTurn);

                // Re-enable pingpong for the main review loop turn below.
                let pp_on = cx
                    .send_request(SetSessionConfigOptionRequest::new(
                        new_sess.session_id.clone(),
                        CONFIG_ID_PINGPONG_ENABLED,
                        "on",
                    ))
                    .block_task()
                    .await?;
                assert!(pp_on.config_options.iter().any(|o| {
                    o.id.0.as_ref() == CONFIG_ID_PINGPONG_ENABLED
                        && serde_json::to_value(o).unwrap()["currentValue"] == "on"
                }));

                // 4. session/set_config_option toggles YOLO mode and rejects unknown values
                let yolo_updated = cx
                    .send_request(SetSessionConfigOptionRequest::new(
                        new_sess.session_id.clone(),
                        CONFIG_ID_YOLO_MODE,
                        "yolo",
                    ))
                    .block_task()
                    .await?;
                assert!(yolo_updated.config_options.iter().any(|o| {
                    o.id.0.as_ref() == CONFIG_ID_YOLO_MODE
                        && serde_json::to_value(o).unwrap()["currentValue"] == "yolo"
                }));

                let bad_yolo = cx
                    .send_request(SetSessionConfigOptionRequest::new(
                        new_sess.session_id.clone(),
                        CONFIG_ID_YOLO_MODE,
                        "invalid_mode",
                    ))
                    .block_task()
                    .await;
                assert_eq!(bad_yolo.unwrap_err().code, ErrorCode::INVALID_PARAMS);

                // 5. session/set_config_option updates max rounds (including unlimited & forever)
                let unlimited = cx
                    .send_request(SetSessionConfigOptionRequest::new(
                        new_sess.session_id.clone(),
                        CONFIG_ID_MAX_REVIEW_ROUNDS,
                        "unlimited",
                    ))
                    .block_task()
                    .await?;
                assert!(unlimited.config_options.iter().any(|o| {
                    o.id.0.as_ref() == CONFIG_ID_MAX_REVIEW_ROUNDS
                        && serde_json::to_value(o).unwrap()["currentValue"] == "unlimited"
                }));

                let forever = cx
                    .send_request(SetSessionConfigOptionRequest::new(
                        new_sess.session_id.clone(),
                        CONFIG_ID_MAX_REVIEW_ROUNDS,
                        "forever",
                    ))
                    .block_task()
                    .await?;
                assert!(forever.config_options.iter().any(|o| {
                    o.id.0.as_ref() == CONFIG_ID_MAX_REVIEW_ROUNDS
                        && serde_json::to_value(o).unwrap()["currentValue"] == "forever"
                }));

                let updated = cx
                    .send_request(SetSessionConfigOptionRequest::new(
                        new_sess.session_id.clone(),
                        CONFIG_ID_MAX_REVIEW_ROUNDS,
                        "5",
                    ))
                    .block_task()
                    .await?;
                assert!(updated.config_options.iter().any(|o| {
                    o.id.0.as_ref() == CONFIG_ID_MAX_REVIEW_ROUNDS
                        && serde_json::to_value(o).unwrap()["currentValue"] == "5"
                }));

                // 5. session/prompt executes full 2-round revise_once loop and streams updates
                let prompt_resp = cx
                    .send_request(PromptRequest::new(
                        new_sess.session_id.clone(),
                        vec![ContentBlock::from("Draft an implementation plan")],
                    ))
                    .block_task()
                    .await?;
                assert_eq!(prompt_resp.stop_reason, StopReason::EndTurn);

                Ok(())
            },
        )
        .await
        .unwrap();

    let _ = agent_task.await;

    let collected = updates.lock().await;
    assert!(collected.iter().any(|u| matches!(u, SessionUpdate::Plan(_))));
    assert!(
        collected
            .iter()
            .any(|u| matches!(u, SessionUpdate::AgentThoughtChunk(_)))
    );
    let combined_text: String = collected
        .iter()
        .filter_map(|u| match u {
            SessionUpdate::AgentMessageChunk(c) => match &c.content {
                ContentBlock::Text(t) => Some(t.text.as_str()),
                _ => None,
            },
            _ => None,
        })
        .collect();
    assert!(combined_text.contains("[Implementer: mock-implementer · Direct]"));
    assert!(combined_text.contains("[Round 1/5 - Implementer:"));
    assert!(combined_text.contains("[Round 2/5 - Reviewer:"));
    assert!(combined_text.contains("APPROVED"));
}

#[tokio::test]
async fn acp_v1_live_session_cancel_aborts_in_flight_prompt() {
    let dir = TempDir::new().unwrap();
    let sessions_dir = TempDir::new().unwrap();
    let cfg = mock_agent_config("slow_cancel", sessions_dir.path().to_path_buf());
    let factory = Arc::new(DefaultLlmClientFactory::new(cfg.mock_scenario.clone()));

    let (client_io, agent_io) = tokio::io::duplex(64 * 1024);
    let (client_read, client_write) = tokio::io::split(client_io);
    let (agent_read, agent_write) = tokio::io::split(agent_io);

    let agent_task = tokio::spawn(async move {
        build_acp_agent(cfg, factory)
            .connect_to(ByteStreams::new(agent_write.compat_write(), agent_read.compat()))
            .await
    });

    Client
        .v1()
        .name("cancel-test-client")
        .connect_with(
            ByteStreams::new(client_write.compat_write(), client_read.compat()),
            async move |cx| {
                cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
                    .block_task()
                    .await?;

                let new_sess = cx
                    .send_request(NewSessionRequest::new(dir.path().to_path_buf()))
                    .block_task()
                    .await?;

                let prompt_req = cx.send_request(PromptRequest::new(
                    new_sess.session_id.clone(),
                    vec![ContentBlock::from("Take a long time")],
                ));

                // Wait briefly so the turn is actively executing inside the spawned task,
                // then send `session/cancel`.
                tokio::time::sleep(Duration::from_millis(80)).await;
                cx.send_notification(CancelNotification::new(new_sess.session_id.clone()))?;

                let resp = tokio::time::timeout(Duration::from_secs(3), prompt_req.block_task())
                    .await
                    .expect("cancelled prompt must finish promptly without deadlocking")?;

                assert_eq!(resp.stop_reason, StopReason::Cancelled);
                Ok(())
            },
        )
        .await
        .unwrap();

    let _ = agent_task.await;
}

#[tokio::test]
async fn acp_v1_session_persists_across_server_restart_and_replays_on_load() {
    let workspace = TempDir::new().unwrap();
    let extra_dir = TempDir::new().unwrap();
    let other_workspace = TempDir::new().unwrap();
    let sessions_dir = TempDir::new().unwrap();

    let saved_session_id = Arc::new(Mutex::new(Option::<SessionId>::None));

    // ---- Process #1: create session, configure, run prompt turn, set custom title, then exit ----
    {
        let cfg = mock_agent_config("revise_once", sessions_dir.path().to_path_buf());
        let factory = Arc::new(DefaultLlmClientFactory::new(cfg.mock_scenario.clone()));
        let (client_io, agent_io) = tokio::io::duplex(64 * 1024);
        let (client_read, client_write) = tokio::io::split(client_io);
        let (agent_read, agent_write) = tokio::io::split(agent_io);

        let agent_task = tokio::spawn(async move {
            build_acp_agent(cfg, factory)
                .connect_to(ByteStreams::new(agent_write.compat_write(), agent_read.compat()))
                .await
        });

        let p1_updates = Arc::new(Mutex::new(Vec::<SessionUpdate>::new()));
        let p1_sink = p1_updates.clone();
        let saved_id_out = saved_session_id.clone();
        let ws_path = workspace.path().to_path_buf();
        let extra_path = extra_dir.path().to_path_buf();

        Client
            .v1()
            .name("persist-client-1")
            .on_receive_notification(
                async move |notif: SessionNotification, _cx| {
                    p1_sink.lock().await.push(notif.update);
                    Ok(())
                },
                on_receive_notification!(),
            )
            .connect_with(
                ByteStreams::new(client_write.compat_write(), client_read.compat()),
                async move |cx| {
                    cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
                        .block_task()
                        .await?;

                    let new_sess = cx
                        .send_request(
                            NewSessionRequest::new(ws_path)
                                .additional_directories(vec![extra_path]),
                        )
                        .block_task()
                        .await?;
                    *saved_id_out.lock().await = Some(new_sess.session_id.clone());

                    cx.send_request(SetSessionConfigOptionRequest::new(
                        new_sess.session_id.clone(),
                        CONFIG_ID_YOLO_MODE,
                        "yolo",
                    ))
                    .block_task()
                    .await?;
                    cx.send_request(SetSessionConfigOptionRequest::new(
                        new_sess.session_id.clone(),
                        CONFIG_ID_MAX_REVIEW_ROUNDS,
                        "unlimited",
                    ))
                    .block_task()
                    .await?;

                    let resp = cx
                        .send_request(PromptRequest::new(
                            new_sess.session_id.clone(),
                            vec![ContentBlock::from("Implement persistent sessions")],
                        ))
                        .block_task()
                        .await?;
                    assert_eq!(resp.stop_reason, StopReason::EndTurn);

                    // Empty/whitespace title must be rejected.
                    let bad_title = cx
                        .send_request(SetSessionTitleRequest::new(
                            new_sess.session_id.clone(),
                            "   \n\t  ",
                        ))
                        .block_task()
                        .await;
                    assert_eq!(bad_title.unwrap_err().code, ErrorCode::INVALID_PARAMS);

                    let title_resp = cx
                        .send_request(SetSessionTitleRequest::new(
                            new_sess.session_id.clone(),
                            "Persistent Chat Session",
                        ))
                        .block_task()
                        .await?;
                    assert_eq!(title_resp.title, "Persistent Chat Session");

                    // Toggle pingpong_enabled off right before shutting down to verify it persists.
                    cx.send_request(SetSessionConfigOptionRequest::new(
                        new_sess.session_id.clone(),
                        CONFIG_ID_PINGPONG_ENABLED,
                        "off",
                    ))
                    .block_task()
                    .await?;

                    Ok(())
                },
            )
            .await
            .unwrap();

        let _ = agent_task.await;
        let seen = p1_updates.lock().await;
        assert!(
            seen.iter()
                .any(|u| matches!(u, SessionUpdate::SessionInfoUpdate(_))),
            "expected SessionInfoUpdate notification on auto/custom title"
        );
    }

    let session_id = saved_session_id
        .lock()
        .await
        .clone()
        .expect("session id created in process 1");

    // Verify JSON file exists on disk.
    let session_file = sessions_dir
        .path()
        .join(format!("{}.json", session_id.0));
    assert!(session_file.exists(), "session file must be persisted on disk");

    // ---- Process #2: brand-new server instance lists, loads (replays), and runs follow-up ----
    {
        let cfg = mock_agent_config("approve_round_1", sessions_dir.path().to_path_buf());
        let factory = Arc::new(DefaultLlmClientFactory::new(cfg.mock_scenario.clone()));
        let (client_io, agent_io) = tokio::io::duplex(64 * 1024);
        let (client_read, client_write) = tokio::io::split(client_io);
        let (agent_read, agent_write) = tokio::io::split(agent_io);

        let agent_task = tokio::spawn(async move {
            build_acp_agent(cfg, factory)
                .connect_to(ByteStreams::new(agent_write.compat_write(), agent_read.compat()))
                .await
        });

        let replayed = Arc::new(Mutex::new(Vec::<SessionUpdate>::new()));
        let replayed_sink = replayed.clone();
        let replayed_check = replayed.clone();
        let sid = session_id.clone();
        let ws_path = workspace.path().to_path_buf();
        let extra_path = extra_dir.path().to_path_buf();
        let other_ws_path = other_workspace.path().to_path_buf();

        Client
            .v1()
            .name("persist-client-2")
            .on_receive_notification(
                async move |notif: SessionNotification, _cx| {
                    replayed_sink.lock().await.push(notif.update);
                    Ok(())
                },
                on_receive_notification!(),
            )
            .connect_with(
                ByteStreams::new(client_write.compat_write(), client_read.compat()),
                async move |cx| {
                    // Advertise `plan` capability so replay must adapt stored `Plan` -> `PlanUpdate`.
                    cx.send_request(
                        InitializeRequest::new(ProtocolVersion::V1)
                            .client_capabilities(
                                ClientCapabilities::new().plan(PlanCapabilities::new()),
                            ),
                    )
                    .block_task()
                    .await?;

                    // 1. session/list without filter finds the saved session.
                    let listed = cx
                        .send_request(ListSessionsRequest::new())
                        .block_task()
                        .await?;
                    assert_eq!(listed.sessions.len(), 1);
                    assert_eq!(listed.sessions[0].session_id, sid);
                    assert_eq!(
                        listed.sessions[0].title.as_deref(),
                        Some("Persistent Chat Session")
                    );
                    assert_eq!(listed.sessions[0].cwd, ws_path);
                    assert_eq!(listed.sessions[0].additional_directories, vec![extra_path.clone()]);
                    assert!(listed.sessions[0].updated_at.is_some());

                    // 2. session/list with matching & non-matching cwd filters.
                    let matching = cx
                        .send_request(ListSessionsRequest::new().cwd(ws_path.clone()))
                        .block_task()
                        .await?;
                    assert_eq!(matching.sessions.len(), 1);

                    let unmatched = cx
                        .send_request(ListSessionsRequest::new().cwd(other_ws_path))
                        .block_task()
                        .await?;
                    assert!(unmatched.sessions.is_empty());

                    // 3. session/list with unissued cursor returns INVALID_PARAMS.
                    let bad_cursor = cx
                        .send_request(ListSessionsRequest::new().cursor("_never-issued-cursor"))
                        .block_task()
                        .await;
                    assert_eq!(bad_cursor.unwrap_err().code, ErrorCode::INVALID_PARAMS);

                    // 4. session/load with unknown session id returns -32002 (session_not_found).
                    let missing = cx
                        .send_request(LoadSessionRequest::new(
                            SessionId::new("does-not-exist"),
                            ws_path.clone(),
                        ))
                        .block_task()
                        .await;
                    assert_eq!(missing.unwrap_err().code, ErrorCode::from(-32002));

                    // 5. session/load replays saved history BEFORE returning LoadSessionResponse
                    //    and restores saved composer config options (`yolo` & `unlimited`).
                    let load_resp = cx
                        .send_request(
                            LoadSessionRequest::new(sid.clone(), ws_path.clone())
                                .additional_directories(vec![extra_path]),
                        )
                        .block_task()
                        .await?;

                    let opts = load_resp.config_options.expect("restored config_options");
                    assert!(opts.iter().any(|o| {
                        o.id.0.as_ref() == CONFIG_ID_YOLO_MODE
                            && serde_json::to_value(o).unwrap()["currentValue"] == "yolo"
                    }));
                    assert!(opts.iter().any(|o| {
                        o.id.0.as_ref() == CONFIG_ID_MAX_REVIEW_ROUNDS
                            && serde_json::to_value(o).unwrap()["currentValue"] == "unlimited"
                    }));
                    assert!(opts.iter().any(|o| {
                        o.id.0.as_ref() == CONFIG_ID_PINGPONG_ENABLED
                            && serde_json::to_value(o).unwrap()["currentValue"] == "off"
                    }));

                    let before_followup = replayed_check.lock().await.clone();
                    assert!(
                        before_followup
                            .iter()
                            .any(|u| matches!(u, SessionUpdate::UserMessageChunk(_))),
                        "expected replayed user message before LoadSessionResponse"
                    );
                    assert!(
                        before_followup
                            .iter()
                            .any(|u| matches!(u, SessionUpdate::AgentThoughtChunk(_))),
                        "expected replayed thought chunk before LoadSessionResponse"
                    );
                    assert!(
                        before_followup
                            .iter()
                            .any(|u| matches!(u, SessionUpdate::PlanUpdate(_))),
                        "expected Plan adapted to PlanUpdate for plan-capable client"
                    );
                    assert!(
                        !before_followup
                            .iter()
                            .any(|u| matches!(u, SessionUpdate::Plan(_))),
                        "must not emit baseline Plan when client advertises plan capability"
                    );
                    let replayed_text: String = before_followup
                        .iter()
                        .filter_map(|u| match u {
                            SessionUpdate::AgentMessageChunk(c) => match &c.content {
                                ContentBlock::Text(t) => Some(t.text.as_str()),
                                _ => None,
                            },
                            _ => None,
                        })
                        .collect();
                    assert!(replayed_text.contains("[Round 1 - Implementer:"));
                    assert!(replayed_text.contains("[Round 2 - Reviewer:"));
                    assert!(replayed_text.contains("APPROVED"));

                    // 6. Follow-up prompt works cleanly on the reloaded session.
                    let followup = cx
                        .send_request(PromptRequest::new(
                            sid.clone(),
                            vec![ContentBlock::from("Follow-up after restart")],
                        ))
                        .block_task()
                        .await?;
                    assert_eq!(followup.stop_reason, StopReason::EndTurn);

                    Ok(())
                },
            )
            .await
            .unwrap();

        let _ = agent_task.await;
    }

    // ---- Process #3: resume does NOT replay history; delete removes from list & disk ----
    {
        let cfg = mock_agent_config("approve_round_1", sessions_dir.path().to_path_buf());
        let factory = Arc::new(DefaultLlmClientFactory::new(cfg.mock_scenario.clone()));
        let (client_io, agent_io) = tokio::io::duplex(64 * 1024);
        let (client_read, client_write) = tokio::io::split(client_io);
        let (agent_read, agent_write) = tokio::io::split(agent_io);

        let agent_task = tokio::spawn(async move {
            build_acp_agent(cfg, factory)
                .connect_to(ByteStreams::new(agent_write.compat_write(), agent_read.compat()))
                .await
        });

        let resume_notifs = Arc::new(Mutex::new(Vec::<SessionUpdate>::new()));
        let resume_sink = resume_notifs.clone();
        let resume_check = resume_notifs.clone();
        let sid = session_id.clone();
        let ws_path = workspace.path().to_path_buf();

        Client
            .v1()
            .name("persist-client-3")
            .on_receive_notification(
                async move |notif: SessionNotification, _cx| {
                    resume_sink.lock().await.push(notif.update);
                    Ok(())
                },
                on_receive_notification!(),
            )
            .connect_with(
                ByteStreams::new(client_write.compat_write(), client_read.compat()),
                async move |cx| {
                    cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
                        .block_task()
                        .await?;

                    // Unknown session resume returns -32002.
                    let missing = cx
                        .send_request(ResumeSessionRequest::new(
                            SessionId::new("missing-session"),
                            ws_path.clone(),
                        ))
                        .block_task()
                        .await;
                    assert_eq!(missing.unwrap_err().code, ErrorCode::from(-32002));

                    // Valid resume must NOT replay history updates.
                    let resume_resp = cx
                        .send_request(ResumeSessionRequest::new(sid.clone(), ws_path.clone()))
                        .block_task()
                        .await?;
                    assert!(resume_resp.config_options.is_some());
                    assert!(
                        resume_check.lock().await.is_empty(),
                        "session/resume must not emit replayed history updates"
                    );

                    // Delete removes from session/list and disk.
                    cx.send_request(DeleteSessionRequest::new(sid.clone()))
                        .block_task()
                        .await?;

                    let after_del = cx
                        .send_request(ListSessionsRequest::new())
                        .block_task()
                        .await?;
                    assert!(after_del.sessions.is_empty());

                    // Deleting an unknown session succeeds silently (ACP-DELETE-003).
                    cx.send_request(DeleteSessionRequest::new(SessionId::new("never-existed")))
                        .block_task()
                        .await?;

                    // Reloading the deleted session now fails with -32002.
                    let after_del_load = cx
                        .send_request(LoadSessionRequest::new(sid, ws_path))
                        .block_task()
                        .await;
                    assert_eq!(after_del_load.unwrap_err().code, ErrorCode::from(-32002));

                    Ok(())
                },
            )
            .await
            .unwrap();

        let _ = agent_task.await;
    }

    assert!(!session_file.exists(), "deleted session file must be removed");
}
