use serde::{Deserialize, Serialize};
use std::env;
use std::fmt;
use std::path::PathBuf;

/// Controls when the Implementer ↔ Reviewer loop terminates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReviewRoundLimit {
    /// Stop once approved or after at most `n` rounds.
    Finite(usize),
    /// No round cap: keep ping-ponging until approved or manually cancelled.
    Unlimited,
    /// Never stop automatically (even after approval): keep ping-ponging until manually cancelled.
    Continuous,
}

impl ReviewRoundLimit {
    pub fn parse(raw: &str) -> Option<Self> {
        let trimmed = raw.trim().to_ascii_lowercase();
        match trimmed.as_str() {
            "0" | "unlimited" | "inf" | "infinite" | "none" => Some(Self::Unlimited),
            "forever" | "continuous" | "loop" | "manual" => Some(Self::Continuous),
            _ => trimmed
                .parse::<usize>()
                .ok()
                .filter(|&n| (1..=100).contains(&n))
                .map(Self::Finite),
        }
    }

    pub fn config_value(self) -> String {
        match self {
            Self::Finite(n) => n.max(1).to_string(),
            Self::Unlimited => "unlimited".to_string(),
            Self::Continuous => "forever".to_string(),
        }
    }

    pub fn format_round_label(self, round: usize) -> String {
        match self {
            Self::Finite(max) => format!("Round {round}/{}", max.max(1)),
            Self::Unlimited => format!("Round {round}"),
            Self::Continuous => format!("Round {round} (Continuous)"),
        }
    }

    pub fn stops_on_approval(self) -> bool {
        !matches!(self, Self::Continuous)
    }

    pub fn is_cap_reached(self, round: usize) -> bool {
        matches!(self, Self::Finite(max) if round >= max.max(1))
    }
}

impl fmt::Display for ReviewRoundLimit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.config_value())
    }
}

/// Supported LLM provider backends (direct APIs and subscription-authenticated child ACP CLIs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ProviderKind {
    Google,
    OpenAi,
    OpenAiCompatible,
    Anthropic,
    /// Google Antigravity CLI via Google account / AI Pro / Ultra subscription (`agy acp`).
    AntigravityAcp,
    /// OpenAI Codex CLI via ChatGPT Plus/Pro subscription (`codex-acp` / `@agentclientprotocol/codex-acp`).
    CodexAcp,
    /// Claude Code CLI via Claude Pro/Max subscription (`claude-agent-acp` / `@agentclientprotocol/claude-agent-acp`).
    ClaudeAcp,
    /// Gemini CLI via GCP/Enterprise (`GOOGLE_CLOUD_PROJECT`) or Gemini API (`gemini --acp`).
    GeminiAcp,
    /// Arbitrary external ACP v1 agent binary (`*_ACP_COMMAND` + `*_ACP_ARGS`).
    Acp,
    /// Deterministic local mock backend for tests and protocol compliance checks (`acp-tck`).
    Mock,
}

impl ProviderKind {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "google" | "gemini" | "google-genai" => Some(Self::Google),
            "openai" => Some(Self::OpenAi),
            "openai-compatible" | "openai_compatible" | "compat" | "litellm" | "openrouter"
            | "gateway" => Some(Self::OpenAiCompatible),
            "anthropic" | "claude" => Some(Self::Anthropic),
            "antigravity-acp" | "antigravity_acp" | "antigravity" | "agy-acp" | "agy_acp"
            | "agy" => Some(Self::AntigravityAcp),
            "codex-acp" | "codex_acp" | "codex" | "chatgpt" | "chatgpt-sub" => Some(Self::CodexAcp),
            "claude-acp" | "claude_acp" | "claude-code" | "claude-agent-acp" | "claude-sub" => {
                Some(Self::ClaudeAcp)
            }
            "gemini-acp" | "gemini_acp" | "gemini-cli" | "gemini-sub" => Some(Self::GeminiAcp),
            "acp" | "child-acp" | "cli-acp" => Some(Self::Acp),
            "mock" | "test" => Some(Self::Mock),
            _ => None,
        }
    }

    pub fn is_acp(self) -> bool {
        matches!(
            self,
            Self::AntigravityAcp | Self::CodexAcp | Self::ClaudeAcp | Self::GeminiAcp | Self::Acp
        )
    }

    pub fn infer_from_model(model: &str) -> Self {
        let m = model.trim().to_ascii_lowercase();
        if m.starts_with("mock") {
            Self::Mock
        } else if m.starts_with("gemini") || m.starts_with("models/gemini") {
            Self::Google
        } else if m.starts_with("claude") {
            Self::Anthropic
        } else {
            Self::OpenAi
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Google => "google",
            Self::OpenAi => "openai",
            Self::OpenAiCompatible => "openai-compatible",
            Self::Anthropic => "anthropic",
            Self::AntigravityAcp => "antigravity-acp",
            Self::CodexAcp => "codex-acp",
            Self::ClaudeAcp => "claude-acp",
            Self::GeminiAcp => "gemini-acp",
            Self::Acp => "acp",
            Self::Mock => "mock",
        }
    }

    pub fn login_hint(&self) -> &'static str {
        match self {
            Self::AntigravityAcp => {
                "Sign in with your Google Antigravity subscription by running `agy login` in a terminal."
            }
            Self::CodexAcp => {
                "Sign in with your ChatGPT Plus/Pro subscription by running `codex login` in a terminal."
            }
            Self::ClaudeAcp => {
                "Sign in with your Claude Pro/Max subscription by running `claude login` in a terminal."
            }
            Self::GeminiAcp => {
                "For individual Google subscriptions, use `antigravity-acp` (`agy acp` + `agy login`). For Google Cloud / Enterprise Gemini CLI accounts, set `GOOGLE_CLOUD_PROJECT` and sign in via `gemini`."
            }
            Self::Acp => "Authenticate the configured child ACP agent CLI in a terminal first.",
            _ => "Check your provider API key configuration.",
        }
    }
}

/// Configuration for a single model role (Implementer or Reviewer).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelEndpointConfig {
    pub model: String,
    pub provider: ProviderKind,
    pub api_key: Option<String>,
    pub base_url: Option<String>,
    /// Optional explicit child ACP command path (overrides built-in preset lookup).
    pub acp_command: Option<String>,
    /// Optional extra arguments passed to the child ACP command.
    pub acp_args: Vec<String>,
    /// Optional explicit ACP `authenticate` methodId override (e.g. `oauth-personal`, `chatgpt`).
    pub acp_auth_method: Option<String>,
}

impl ModelEndpointConfig {
    pub fn resolve_api_key(&self) -> Option<String> {
        if let Some(key) = &self.api_key
            && !key.trim().is_empty()
        {
            return Some(key.clone());
        }
        match self.provider {
            ProviderKind::Google => env_non_empty("GEMINI_API_KEY")
                .or_else(|| env_non_empty("GOOGLE_API_KEY")),
            ProviderKind::OpenAi => env_non_empty("OPENAI_API_KEY"),
            ProviderKind::OpenAiCompatible => env_non_empty("OPENAI_COMPATIBLE_API_KEY")
                .or_else(|| env_non_empty("OPENAI_API_KEY")),
            ProviderKind::Anthropic => env_non_empty("ANTHROPIC_API_KEY"),
            // Subscription ACP CLIs must NOT silently inherit shell API keys unless explicitly set
            // via IMPLEMENTER_API_KEY / REVIEWER_API_KEY, so they use local OAuth subscription quota.
            ProviderKind::AntigravityAcp
            | ProviderKind::CodexAcp
            | ProviderKind::ClaudeAcp
            | ProviderKind::GeminiAcp
            | ProviderKind::Acp => None,
            ProviderKind::Mock => Some("mock-key".to_string()),
        }
    }

    pub fn resolve_base_url(&self) -> String {
        if let Some(url) = &self.base_url
            && !url.trim().is_empty()
        {
            return url.trim_end_matches('/').to_string();
        }
        match self.provider {
            ProviderKind::Google => env_non_empty("GEMINI_BASE_URL")
                .or_else(|| env_non_empty("GOOGLE_BASE_URL"))
                .unwrap_or_else(|| "https://generativelanguage.googleapis.com".to_string())
                .trim_end_matches('/')
                .to_string(),
            ProviderKind::OpenAi => env_non_empty("OPENAI_BASE_URL")
                .unwrap_or_else(|| "https://api.openai.com/v1".to_string())
                .trim_end_matches('/')
                .to_string(),
            ProviderKind::OpenAiCompatible => env_non_empty("OPENAI_COMPATIBLE_BASE_URL")
                .or_else(|| env_non_empty("OPENAI_BASE_URL"))
                .unwrap_or_else(|| "http://127.0.0.1:4000/v1".to_string())
                .trim_end_matches('/')
                .to_string(),
            ProviderKind::Anthropic => env_non_empty("ANTHROPIC_BASE_URL")
                .unwrap_or_else(|| "https://api.anthropic.com".to_string())
                .trim_end_matches('/')
                .to_string(),
            ProviderKind::AntigravityAcp
            | ProviderKind::CodexAcp
            | ProviderKind::ClaudeAcp
            | ProviderKind::GeminiAcp
            | ProviderKind::Acp => format!("acp://{}", self.provider.as_str()),
            ProviderKind::Mock => "mock://local".to_string(),
        }
    }

    /// Resolve the `(program, args)` used to launch a child ACP subprocess for this endpoint.
    pub fn resolve_acp_launch(&self) -> Result<(String, Vec<String>), String> {
        if let Some(cmd) = &self.acp_command
            && !cmd.trim().is_empty()
        {
            return Ok((cmd.trim().to_string(), self.acp_args.clone()));
        }

        match self.provider {
            ProviderKind::AntigravityAcp => {
                if let Some(bin) = resolve_executable("agy") {
                    let mut args = vec!["acp".to_string()];
                    args.extend(self.acp_args.clone());
                    Ok((bin, args))
                } else {
                    Err(
                        "Antigravity CLI (`agy`) not found on PATH. Install from https://antigravity.google (or set *_ACP_COMMAND), then run `agy login`."
                            .to_string(),
                    )
                }
            }
            ProviderKind::CodexAcp => {
                if let Some(bin) = resolve_executable("codex-acp") {
                    Ok((bin, self.acp_args.clone()))
                } else if let Some(npx) = resolve_executable("npx") {
                    let mut args = vec!["-y".to_string(), "@agentclientprotocol/codex-acp".to_string()];
                    args.extend(self.acp_args.clone());
                    Ok((npx, args))
                } else {
                    Err(
                        "codex-acp not found on PATH (and `npx` is unavailable). Install with `brew install codex-acp` or `npm i -g @agentclientprotocol/codex-acp`, or set *_ACP_COMMAND, then run `codex login`."
                            .to_string(),
                    )
                }
            }
            ProviderKind::ClaudeAcp => {
                if let Some(bin) = resolve_executable("claude-agent-acp") {
                    Ok((bin, self.acp_args.clone()))
                } else if let Some(npx) = resolve_executable("npx") {
                    let mut args = vec![
                        "-y".to_string(),
                        "@agentclientprotocol/claude-agent-acp".to_string(),
                    ];
                    args.extend(self.acp_args.clone());
                    Ok((npx, args))
                } else {
                    Err(
                        "claude-agent-acp not found on PATH (and `npx` is unavailable). Install with `npm i -g @agentclientprotocol/claude-agent-acp`, or set *_ACP_COMMAND, then run `claude login`."
                            .to_string(),
                    )
                }
            }
            ProviderKind::GeminiAcp => {
                if let Some(bin) = resolve_executable("gemini") {
                    let mut args = vec!["--acp".to_string()];
                    args.extend(self.acp_args.clone());
                    Ok((bin, args))
                } else if let Some(npx) = resolve_executable("npx") {
                    let mut args = vec![
                        "-y".to_string(),
                        "@google/gemini-cli".to_string(),
                        "--acp".to_string(),
                    ];
                    args.extend(self.acp_args.clone());
                    Ok((npx, args))
                } else {
                    Err(
                        "gemini CLI not found on PATH (and `npx` is unavailable). For individual Google subscriptions use `antigravity-acp` (`agy acp`), or install `@google/gemini-cli`."
                            .to_string(),
                    )
                }
            }
            ProviderKind::Acp => Err(
                "provider `acp` requires IMPLEMENTER_ACP_COMMAND or REVIEWER_ACP_COMMAND to be set"
                    .to_string(),
            ),
            other => Err(format!(
                "provider `{}` is not a child ACP provider",
                other.as_str()
            )),
        }
    }

    /// Human-readable label shown in round headers and summaries.
    pub fn display_label(&self) -> String {
        if self.provider.is_acp() {
            if self.model.is_empty() || self.model.eq_ignore_ascii_case("default") {
                self.provider.as_str().to_string()
            } else {
                format!("{}:{}", self.provider.as_str(), self.model)
            }
        } else {
            self.model.clone()
        }
    }
}

/// Runtime configuration for the Dual-Model ACP agent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentConfig {
    pub implementer: ModelEndpointConfig,
    pub reviewer: ModelEndpointConfig,
    /// When false, bypasses the Reviewer and final synthesis so the Implementer answers directly.
    pub pingpong_enabled: bool,
    pub max_review_rounds: ReviewRoundLimit,
    pub reviewer_can_run_tests: bool,
    pub yolo_mode: bool,
    pub max_tool_steps_per_phase: usize,
    pub implementer_model_options: Vec<String>,
    pub reviewer_model_options: Vec<String>,
    pub mock_scenario: String,
    pub sessions_dir: PathBuf,
}

impl Default for AgentConfig {
    fn default() -> Self {
        let impl_model = "gemini-4-neon".to_string();
        let rev_model = "gpt-6.3-astra".to_string();
        Self {
            implementer: ModelEndpointConfig {
                model: impl_model.clone(),
                provider: ProviderKind::Google,
                api_key: None,
                base_url: None,
                acp_command: None,
                acp_args: Vec::new(),
                acp_auth_method: None,
            },
            reviewer: ModelEndpointConfig {
                model: rev_model.clone(),
                provider: ProviderKind::OpenAi,
                api_key: None,
                base_url: None,
                acp_command: None,
                acp_args: Vec::new(),
                acp_auth_method: None,
            },
            pingpong_enabled: true,
            max_review_rounds: ReviewRoundLimit::Finite(4),
            reviewer_can_run_tests: false,
            yolo_mode: false,
            max_tool_steps_per_phase: 100,
            implementer_model_options: default_model_choices(ProviderKind::Google, &impl_model),
            reviewer_model_options: default_model_choices(ProviderKind::OpenAi, &rev_model),
            mock_scenario: "approve_round_1".to_string(),
            sessions_dir: default_sessions_dir(),
        }
    }
}

impl AgentConfig {
    /// Load configuration from environment variables with sensible defaults.
    pub fn from_env() -> Self {
        let impl_acp_command = env_non_empty("IMPLEMENTER_ACP_COMMAND");
        let impl_acp_args = env_non_empty("IMPLEMENTER_ACP_ARGS")
            .map(|v| parse_acp_args(&v))
            .unwrap_or_default();
        let impl_acp_auth_method = env_non_empty("IMPLEMENTER_ACP_AUTH_METHOD");
        let impl_provider_env = env_non_empty("IMPLEMENTER_PROVIDER")
            .and_then(|p| ProviderKind::parse(&p));
        let impl_model_env = env_non_empty("IMPLEMENTER_MODEL");
        let impl_provider = impl_provider_env.unwrap_or_else(|| {
            if impl_acp_command.is_some() {
                ProviderKind::Acp
            } else {
                ProviderKind::infer_from_model(
                    impl_model_env.as_deref().unwrap_or("gemini-4-neon"),
                )
            }
        });
        let impl_model = impl_model_env.unwrap_or_else(|| {
            if impl_provider.is_acp() {
                "default".to_string()
            } else {
                "gemini-4-neon".to_string()
            }
        });
        let impl_api_key = env_non_empty("IMPLEMENTER_API_KEY");
        let impl_base_url = env_non_empty("IMPLEMENTER_BASE_URL");

        let rev_acp_command = env_non_empty("REVIEWER_ACP_COMMAND");
        let rev_acp_args = env_non_empty("REVIEWER_ACP_ARGS")
            .map(|v| parse_acp_args(&v))
            .unwrap_or_default();
        let rev_acp_auth_method = env_non_empty("REVIEWER_ACP_AUTH_METHOD");
        let rev_provider_env = env_non_empty("REVIEWER_PROVIDER")
            .and_then(|p| ProviderKind::parse(&p));
        let rev_model_env = env_non_empty("REVIEWER_MODEL");
        let rev_provider = rev_provider_env.unwrap_or_else(|| {
            if rev_acp_command.is_some() {
                ProviderKind::Acp
            } else {
                ProviderKind::infer_from_model(rev_model_env.as_deref().unwrap_or("gpt-6.3-astra"))
            }
        });
        let rev_model = rev_model_env.unwrap_or_else(|| {
            if rev_provider.is_acp() {
                "default".to_string()
            } else {
                "gpt-6.3-astra".to_string()
            }
        });
        let rev_api_key = env_non_empty("REVIEWER_API_KEY");
        let rev_base_url = env_non_empty("REVIEWER_BASE_URL");

        let pingpong_enabled = env_non_empty("PINGPONG_ENABLED")
            .or_else(|| env_non_empty("PINGPONG_MODE"))
            .map(|v| !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "no" | "off" | "direct" | "disabled" | "implementer-only"
            ))
            .unwrap_or(true);

        let max_review_rounds = env_non_empty("MAX_REVIEW_ROUNDS")
            .and_then(|v| ReviewRoundLimit::parse(&v))
            .unwrap_or(ReviewRoundLimit::Finite(4));

        let reviewer_can_run_tests = env_non_empty("REVIEWER_CAN_RUN_TESTS")
            .map(|v| parse_bool(&v))
            .unwrap_or(false);

        let yolo_mode = env_non_empty("YOLO_MODE")
            .or_else(|| env_non_empty("PINGPONG_ACP_YOLO"))
            .or_else(|| env_non_empty("DUAL_ACP_YOLO"))
            .map(|v| parse_bool(&v))
            .unwrap_or(false);

        let max_tool_steps_per_phase = env_non_empty("MAX_TOOL_STEPS_PER_PHASE")
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n <= 1000)
            .unwrap_or(100);

        let implementer_model_options = parse_model_options(
            env_non_empty("IMPLEMENTER_MODEL_OPTIONS").as_deref(),
            impl_provider,
            &impl_model,
        );
        let reviewer_model_options = parse_model_options(
            env_non_empty("REVIEWER_MODEL_OPTIONS").as_deref(),
            rev_provider,
            &rev_model,
        );

        let mock_scenario = env_non_empty("PINGPONG_ACP_MOCK_SCENARIO")
            .or_else(|| env_non_empty("DUAL_ACP_MOCK_SCENARIO"))
            .unwrap_or_else(|| "approve_round_1".to_string());

        let sessions_dir = env_non_empty("PINGPONG_ACP_SESSIONS_DIR")
            .or_else(|| env_non_empty("DUAL_ACP_SESSIONS_DIR"))
            .or_else(|| env_non_empty("SESSIONS_DIR"))
            .map(PathBuf::from)
            .unwrap_or_else(default_sessions_dir);

        Self {
            implementer: ModelEndpointConfig {
                model: impl_model,
                provider: impl_provider,
                api_key: impl_api_key,
                base_url: impl_base_url,
                acp_command: impl_acp_command,
                acp_args: impl_acp_args,
                acp_auth_method: impl_acp_auth_method,
            },
            reviewer: ModelEndpointConfig {
                model: rev_model,
                provider: rev_provider,
                api_key: rev_api_key,
                base_url: rev_base_url,
                acp_command: rev_acp_command,
                acp_args: rev_acp_args,
                acp_auth_method: rev_acp_auth_method,
            },
            pingpong_enabled,
            max_review_rounds,
            reviewer_can_run_tests,
            yolo_mode,
            max_tool_steps_per_phase,
            implementer_model_options,
            reviewer_model_options,
            mock_scenario,
            sessions_dir,
        }
    }

    /// Update the implementer model (used by `session/set_config_option`), adjusting the provider
    /// when switching to a model family from a different provider unless using an OpenAI-compatible
    /// gateway or a child ACP subscription CLI.
    pub fn set_implementer_model(&mut self, model: String) {
        if self.implementer.provider != ProviderKind::OpenAiCompatible
            && !self.implementer.provider.is_acp()
        {
            self.implementer.provider = ProviderKind::infer_from_model(&model);
        }
        if !self.implementer_model_options.contains(&model) {
            self.implementer_model_options.push(model.clone());
        }
        self.implementer.model = model;
    }

    /// Update the reviewer model (used by `session/set_config_option`).
    pub fn set_reviewer_model(&mut self, model: String) {
        if self.reviewer.provider != ProviderKind::OpenAiCompatible
            && !self.reviewer.provider.is_acp()
        {
            self.reviewer.provider = ProviderKind::infer_from_model(&model);
        }
        if !self.reviewer_model_options.contains(&model) {
            self.reviewer_model_options.push(model.clone());
        }
        self.reviewer.model = model;
    }
}

fn env_non_empty(key: &str) -> Option<String> {
    env::var(key).ok().and_then(|v| {
        let trimmed = v.trim().to_string();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed)
        }
    })
}

fn parse_bool(raw: &str) -> bool {
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

fn default_model_choices(provider: ProviderKind, active: &str) -> Vec<String> {
    let mut list = match provider {
        ProviderKind::AntigravityAcp => vec![
            active.to_string(),
            "default".to_string(),
            "gemini-4-neon".to_string(),
            "gemini-4-carbon".to_string(),
            "gemini-4-hydrogen".to_string(),
            "claude-opus-5-5".to_string(),
            "claude-sonnet-5-5".to_string(),
        ],
        ProviderKind::CodexAcp => vec![
            active.to_string(),
            "default".to_string(),
            "gpt-5.3-codex".to_string(),
            "gpt-5.2-codex".to_string(),
            "gpt-5.1-codex-max".to_string(),
            "gpt-5.1-codex-mini".to_string(),
        ],
        ProviderKind::ClaudeAcp => vec![
            active.to_string(),
            "default".to_string(),
            "claude-sonnet-4-6".to_string(),
            "claude-opus-4-6".to_string(),
        ],
        ProviderKind::GeminiAcp => vec![
            active.to_string(),
            "default".to_string(),
            "gemini-2.5-pro".to_string(),
            "gemini-2.5-flash".to_string(),
        ],
        ProviderKind::Acp => vec![active.to_string(), "default".to_string()],
        _ => vec![
            active.to_string(),
            "gemini-4-neon".to_string(),
            "gemini-2.5-pro".to_string(),
            "gpt-6.3-astra".to_string(),
            "gpt-5".to_string(),
            "claude-sonnet-4-6".to_string(),
            "claude-opus-4-6".to_string(),
        ],
    };
    dedup_preserve_order(&mut list);
    list
}

fn parse_model_options(raw: Option<&str>, provider: ProviderKind, active: &str) -> Vec<String> {
    let mut list = match raw {
        Some(csv) => csv
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect(),
        None => default_model_choices(provider, active),
    };
    if !list.iter().any(|m| m == active) {
        list.insert(0, active.to_string());
    }
    dedup_preserve_order(&mut list);
    list
}

/// Parse `*_ACP_ARGS` from either a JSON string array (`["--acp", "--model", "foo"]`) or
/// whitespace/quote-delimited shell tokens.
pub fn parse_acp_args(raw: &str) -> Vec<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    if trimmed.starts_with('[')
        && let Ok(parsed) = serde_json::from_str::<Vec<String>>(trimmed)
    {
        return parsed;
    }

    let mut out = Vec::new();
    let mut current = String::new();
    let mut quote: Option<char> = None;
    let mut escaped = false;

    for ch in trimmed.chars() {
        if escaped {
            current.push(ch);
            escaped = false;
            continue;
        }
        if ch == '\\' && quote != Some('\'') {
            escaped = true;
            continue;
        }
        match quote {
            Some(q) if ch == q => quote = None,
            Some(_) => current.push(ch),
            None if ch == '\'' || ch == '"' => quote = Some(ch),
            None if ch.is_whitespace() => {
                if !current.is_empty() {
                    out.push(std::mem::take(&mut current));
                }
            }
            None => current.push(ch),
        }
    }
    if !current.is_empty() {
        out.push(current);
    }
    out
}

/// Resolve an executable on `PATH`, falling back to common macOS/Linux user install directories
/// so GUI-launched processes (like Zed) still locate Homebrew / local CLIs.
fn resolve_executable(bin: &str) -> Option<String> {
    if let Some(path_var) = env::var_os("PATH") {
        for dir in env::split_paths(&path_var) {
            let candidate = dir.join(bin);
            if candidate.is_file() {
                return Some(candidate.to_string_lossy().to_string());
            }
        }
    }
    let mut extra_dirs = vec![
        PathBuf::from("/opt/homebrew/bin"),
        PathBuf::from("/usr/local/bin"),
    ];
    if let Some(home) = env_non_empty("HOME") {
        let h = PathBuf::from(home);
        extra_dirs.push(h.join(".local/bin"));
        extra_dirs.push(h.join(".npm-global/bin"));
        extra_dirs.push(h.join(".volta/bin"));
    }
    for dir in extra_dirs {
        let candidate = dir.join(bin);
        if candidate.is_file() {
            return Some(candidate.to_string_lossy().to_string());
        }
    }
    None
}

fn dedup_preserve_order(items: &mut Vec<String>) {
    let mut seen = std::collections::HashSet::new();
    items.retain(|item| seen.insert(item.clone()));
}

pub fn default_sessions_dir() -> PathBuf {
    if let Some(xdg) = env_non_empty("XDG_DATA_HOME") {
        return PathBuf::from(xdg).join("pingpong-acp").join("sessions");
    }
    if let Some(home) = env_non_empty("HOME") {
        return PathBuf::from(home)
            .join(".local")
            .join("share")
            .join("pingpong-acp")
            .join("sessions");
    }
    std::env::temp_dir().join("pingpong-acp-sessions")
}
