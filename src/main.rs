use std::sync::Arc;

use agent_client_protocol::Stdio;
use pingpong_acp::config::AgentConfig;
use pingpong_acp::llm::DefaultLlmClientFactory;
use pingpong_acp::server::build_acp_agent;
use tracing::info;
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // CRITICAL ACP transport rule: stdout is exclusively reserved for JSON-RPC 2.0
    // messages. All tracing and diagnostic logs MUST go strictly to stderr.
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .with_ansi(false)
        .init();

    let config = AgentConfig::from_env();
    info!(
        version = env!("CARGO_PKG_VERSION"),
        implementer_model = %config.implementer.model,
        implementer_provider = config.implementer.provider.as_str(),
        reviewer_model = %config.reviewer.model,
        reviewer_provider = config.reviewer.provider.as_str(),
        pingpong_enabled = config.pingpong_enabled,
        max_review_rounds = %config.max_review_rounds,
        reviewer_can_run_tests = config.reviewer_can_run_tests,
        yolo_mode = config.yolo_mode,
        sessions_dir = %config.sessions_dir.display(),
        "Starting pingpong-acp server on stdio"
    );

    let llm_factory = Arc::new(DefaultLlmClientFactory::new(config.mock_scenario.clone()));
    build_acp_agent(config, llm_factory)
        .connect_to(Stdio::new())
        .await?;

    Ok(())
}
