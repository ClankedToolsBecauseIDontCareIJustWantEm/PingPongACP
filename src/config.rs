use serde::{Deserialize, Serialize};
use std::env;

/// Supported LLM provider backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ProviderKind {
    Google,
    OpenAi,
    OpenAiCompatible,
    Anthropic,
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
            "mock" | "test" => Some(Self::Mock),
            _ => None,
        }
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
            Self::Mock => "mock",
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
            ProviderKind::Mock => "mock://local".to_string(),
        }
    }
}

/// Runtime configuration for the Dual-Model ACP agent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentConfig {
    pub implementer: ModelEndpointConfig,
    pub reviewer: ModelEndpointConfig,
    pub max_review_rounds: usize,
    pub reviewer_can_run_tests: bool,
    pub yolo_mode: bool,
    pub max_tool_steps_per_phase: usize,
    pub implementer_model_options: Vec<String>,
    pub reviewer_model_options: Vec<String>,
    pub mock_scenario: String,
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
            },
            reviewer: ModelEndpointConfig {
                model: rev_model.clone(),
                provider: ProviderKind::OpenAi,
                api_key: None,
                base_url: None,
            },
            max_review_rounds: 4,
            reviewer_can_run_tests: false,
            yolo_mode: false,
            max_tool_steps_per_phase: 100,
            implementer_model_options: default_model_choices(&impl_model),
            reviewer_model_options: default_model_choices(&rev_model),
            mock_scenario: "approve_round_1".to_string(),
        }
    }
}

impl AgentConfig {
    /// Load configuration from environment variables with sensible defaults.
    pub fn from_env() -> Self {
        let impl_model = env_non_empty("IMPLEMENTER_MODEL")
            .unwrap_or_else(|| "gemini-4-neon".to_string());
        let impl_provider = env_non_empty("IMPLEMENTER_PROVIDER")
            .and_then(|p| ProviderKind::parse(&p))
            .unwrap_or_else(|| ProviderKind::infer_from_model(&impl_model));
        let impl_api_key = env_non_empty("IMPLEMENTER_API_KEY");
        let impl_base_url = env_non_empty("IMPLEMENTER_BASE_URL");

        let rev_model = env_non_empty("REVIEWER_MODEL")
            .unwrap_or_else(|| "gpt-6.3-astra".to_string());
        let rev_provider = env_non_empty("REVIEWER_PROVIDER")
            .and_then(|p| ProviderKind::parse(&p))
            .unwrap_or_else(|| ProviderKind::infer_from_model(&rev_model));
        let rev_api_key = env_non_empty("REVIEWER_API_KEY");
        let rev_base_url = env_non_empty("REVIEWER_BASE_URL");

        let max_review_rounds = env_non_empty("MAX_REVIEW_ROUNDS")
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| (1..=20).contains(&n))
            .unwrap_or(4);

        let reviewer_can_run_tests = env_non_empty("REVIEWER_CAN_RUN_TESTS")
            .map(|v| parse_bool(&v))
            .unwrap_or(false);

        let yolo_mode = env_non_empty("YOLO_MODE")
            .or_else(|| env_non_empty("DUAL_ACP_YOLO"))
            .map(|v| parse_bool(&v))
            .unwrap_or(false);

        let max_tool_steps_per_phase = env_non_empty("MAX_TOOL_STEPS_PER_PHASE")
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n <= 1000)
            .unwrap_or(100);

        let implementer_model_options = parse_model_options(
            env_non_empty("IMPLEMENTER_MODEL_OPTIONS").as_deref(),
            &impl_model,
        );
        let reviewer_model_options = parse_model_options(
            env_non_empty("REVIEWER_MODEL_OPTIONS").as_deref(),
            &rev_model,
        );

        let mock_scenario = env_non_empty("DUAL_ACP_MOCK_SCENARIO")
            .unwrap_or_else(|| "approve_round_1".to_string());

        Self {
            implementer: ModelEndpointConfig {
                model: impl_model,
                provider: impl_provider,
                api_key: impl_api_key,
                base_url: impl_base_url,
            },
            reviewer: ModelEndpointConfig {
                model: rev_model,
                provider: rev_provider,
                api_key: rev_api_key,
                base_url: rev_base_url,
            },
            max_review_rounds,
            reviewer_can_run_tests,
            yolo_mode,
            max_tool_steps_per_phase,
            implementer_model_options,
            reviewer_model_options,
            mock_scenario,
        }
    }

    /// Update the implementer model (used by `session/set_config_option`), adjusting the provider
    /// when switching to a model family from a different provider unless using an OpenAI-compatible gateway.
    pub fn set_implementer_model(&mut self, model: String) {
        if self.implementer.provider != ProviderKind::OpenAiCompatible {
            self.implementer.provider = ProviderKind::infer_from_model(&model);
        }
        if !self.implementer_model_options.contains(&model) {
            self.implementer_model_options.push(model.clone());
        }
        self.implementer.model = model;
    }

    /// Update the reviewer model (used by `session/set_config_option`).
    pub fn set_reviewer_model(&mut self, model: String) {
        if self.reviewer.provider != ProviderKind::OpenAiCompatible {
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

fn default_model_choices(active: &str) -> Vec<String> {
    let mut list = vec![
        active.to_string(),
        "gemini-4-neon".to_string(),
        "gemini-2.5-pro".to_string(),
        "gpt-6.3-astra".to_string(),
        "gpt-5".to_string(),
        "claude-sonnet-4-6".to_string(),
        "claude-opus-4-6".to_string(),
    ];
    dedup_preserve_order(&mut list);
    list
}

fn parse_model_options(raw: Option<&str>, active: &str) -> Vec<String> {
    let mut list = match raw {
        Some(csv) => csv
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect(),
        None => default_model_choices(active),
    };
    if !list.iter().any(|m| m == active) {
        list.insert(0, active.to_string());
    }
    dedup_preserve_order(&mut list);
    list
}

fn dedup_preserve_order(items: &mut Vec<String>) {
    let mut seen = std::collections::HashSet::new();
    items.retain(|item| seen.insert(item.clone()));
}
