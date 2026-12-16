use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use agent_client_protocol::schema::ProtocolVersion;
use agent_client_protocol::v1::schema::{
    CancelNotification, ClientCapabilities, ContentBlock, FileSystemCapabilities,
    InitializeRequest, NewSessionRequest, PromptRequest, ReadTextFileRequest, ReadTextFileResponse,
    RequestPermissionOutcome, RequestPermissionRequest, RequestPermissionResponse,
    SelectedPermissionOutcome, SessionNotification, SessionUpdate, SetSessionConfigOptionRequest,
    StopReason, WriteTextFileRequest, WriteTextFileResponse,
};
use agent_client_protocol::{
    ByteStreams, Client, ErrorCode, on_receive_notification, on_receive_request,
};
use dual_acp::config::{AgentConfig, ProviderKind};
use dual_acp::llm::DefaultLlmClientFactory;
use dual_acp::server::{
    CONFIG_ID_IMPLEMENTER_MODEL, CONFIG_ID_MAX_REVIEW_ROUNDS, CONFIG_ID_REVIEWER_MODEL,
    CONFIG_ID_YOLO_MODE, build_acp_agent,
};
use tempfile::TempDir;
use tokio::sync::Mutex;
use tokio_util::compat::{TokioAsyncReadCompatExt, TokioAsyncWriteCompatExt};

fn mock_agent_config(scenario: &str) -> AgentConfig {
    let mut cfg = AgentConfig::default();
    cfg.implementer.model = "mock-implementer".to_string();
    cfg.implementer.provider = ProviderKind::Mock;
    cfg.reviewer.model = "mock-reviewer".to_string();
    cfg.reviewer.provider = ProviderKind::Mock;
    cfg.max_review_rounds = 3;
    cfg.mock_scenario = scenario.to_string();
    cfg
}

#[tokio::test]
async fn acp_v1_end_to_end_initialize_config_and_prompt() {
    let dir = TempDir::new().unwrap();
    let cfg = mock_agent_config("revise_once");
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
                assert!(
                    init_resp
                        .agent_capabilities
                        .session_capabilities
                        .additional_directories
                        .is_some()
                );
                assert_eq!(
                    init_resp.agent_info.as_ref().map(|i| i.name.as_str()),
                    Some("dual-acp")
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
                assert!(opts.iter().any(|o| o.id.0.as_ref() == CONFIG_ID_IMPLEMENTER_MODEL));
                assert!(opts.iter().any(|o| o.id.0.as_ref() == CONFIG_ID_REVIEWER_MODEL));
                assert!(opts.iter().any(|o| o.id.0.as_ref() == CONFIG_ID_MAX_REVIEW_ROUNDS));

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

                // 5. session/set_config_option updates max rounds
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
    assert!(combined_text.contains("[Round 1/5 - Implementer:"));
    assert!(combined_text.contains("[Round 2/5 - Reviewer:"));
    assert!(combined_text.contains("APPROVED"));
}

#[tokio::test]
async fn acp_v1_live_session_cancel_aborts_in_flight_prompt() {
    let dir = TempDir::new().unwrap();
    let cfg = mock_agent_config("slow_cancel");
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
