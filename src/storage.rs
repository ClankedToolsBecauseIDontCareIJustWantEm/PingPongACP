use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use agent_client_protocol::v1::schema::{
    ClientCapabilities, ContentBlock, Plan, PlanUpdate, PlanUpdateContent, SessionId, SessionInfo,
    SessionUpdate, TextContent, ToolCallContent, ToolCallStatus,
};
use serde::{Deserialize, Serialize};
use tracing::warn;
use uuid::Uuid;

use crate::config::{AgentConfig, ReviewRoundLimit};
use crate::orchestrator::ConversationHistories;

const PERSISTED_SCHEMA_VERSION: u32 = 1;

/// Per-session configuration overrides saved to disk (never includes API keys or secrets).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersistedSessionConfig {
    pub implementer_model: String,
    pub reviewer_model: String,
    #[serde(default = "default_true")]
    pub pingpong_enabled: bool,
    pub max_review_rounds: ReviewRoundLimit,
    pub reviewer_can_run_tests: bool,
    pub yolo_mode: bool,
}

fn default_true() -> bool {
    true
}

impl PersistedSessionConfig {
    pub fn from_agent_config(cfg: &AgentConfig) -> Self {
        Self {
            implementer_model: cfg.implementer.model.clone(),
            reviewer_model: cfg.reviewer.model.clone(),
            pingpong_enabled: cfg.pingpong_enabled,
            max_review_rounds: cfg.max_review_rounds,
            reviewer_can_run_tests: cfg.reviewer_can_run_tests,
            yolo_mode: cfg.yolo_mode,
        }
    }

    pub fn apply_to(&self, base: &AgentConfig) -> AgentConfig {
        let mut cfg = base.clone();
        cfg.set_implementer_model(self.implementer_model.clone());
        cfg.set_reviewer_model(self.reviewer_model.clone());
        cfg.pingpong_enabled = self.pingpong_enabled;
        cfg.max_review_rounds = self.max_review_rounds;
        cfg.reviewer_can_run_tests = self.reviewer_can_run_tests;
        cfg.yolo_mode = self.yolo_mode;
        cfg
    }
}

/// Complete serializable snapshot of one ACP session stored on disk.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersistedSession {
    #[serde(default = "default_schema_version")]
    pub version: u32,
    pub session_id: String,
    pub cwd: PathBuf,
    #[serde(default)]
    pub additional_directories: Vec<PathBuf>,
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub user_set_title: bool,
    pub updated_at: String,
    pub config: PersistedSessionConfig,
    #[serde(default)]
    pub histories: ConversationHistories,
    #[serde(default)]
    pub replay_updates: Vec<SessionUpdate>,
}

fn default_schema_version() -> u32 {
    PERSISTED_SCHEMA_VERSION
}

impl PersistedSession {
    pub fn new(
        session_id: &SessionId,
        cwd: PathBuf,
        additional_directories: Vec<PathBuf>,
        config: &AgentConfig,
    ) -> Self {
        Self {
            version: PERSISTED_SCHEMA_VERSION,
            session_id: session_id.0.to_string(),
            cwd,
            additional_directories,
            title: None,
            user_set_title: false,
            updated_at: utc_now_iso8601(),
            config: PersistedSessionConfig::from_agent_config(config),
            histories: ConversationHistories::default(),
            replay_updates: Vec::new(),
        }
    }

    pub fn to_session_info(&self) -> SessionInfo {
        let mut info = SessionInfo::new(self.session_id.clone(), self.cwd.clone())
            .additional_directories(self.additional_directories.clone())
            .updated_at(self.updated_at.clone());
        if let Some(title) = &self.title {
            info = info.title(title.clone());
        }
        info
    }
}

/// Atomic JSON-file-per-session disk store.
#[derive(Debug, Clone)]
pub struct SessionStore {
    dir: PathBuf,
}

impl SessionStore {
    pub fn new(dir: PathBuf) -> Self {
        Self { dir }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn session_file_path(&self, session_id: &str) -> Option<PathBuf> {
        if session_id.is_empty()
            || session_id.contains('/')
            || session_id.contains('\\')
            || session_id.contains("..")
            || session_id.starts_with('.')
        {
            return None;
        }
        Some(self.dir.join(format!("{session_id}.json")))
    }

    pub fn save(&self, session: &PersistedSession) -> std::io::Result<()> {
        let Some(target) = self.session_file_path(&session.session_id) else {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "invalid session id for storage path",
            ));
        };
        fs::create_dir_all(&self.dir)?;
        let bytes = serde_json::to_vec(session)
            .map_err(|e| std::io::Error::other(format!("serialize session failed: {e}")))?;
        let tmp = self
            .dir
            .join(format!(".{}.tmp.{}", session.session_id, Uuid::new_v4()));
        fs::write(&tmp, &bytes)?;
        fs::rename(&tmp, &target)?;
        Ok(())
    }

    pub fn load(&self, session_id: &str) -> std::io::Result<Option<PersistedSession>> {
        let Some(path) = self.session_file_path(session_id) else {
            return Ok(None);
        };
        match fs::read(&path) {
            Ok(bytes) => {
                let parsed: PersistedSession = serde_json::from_slice(&bytes).map_err(|e| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!("corrupt session file '{}': {e}", path.display()),
                    )
                })?;
                Ok(Some(parsed))
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(err) => Err(err),
        }
    }

    pub fn delete(&self, session_id: &str) -> std::io::Result<()> {
        let Some(path) = self.session_file_path(session_id) else {
            return Ok(());
        };
        match fs::remove_file(&path) {
            Ok(()) => Ok(()),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(err) => Err(err),
        }
    }

    pub fn list(&self, cwd_filter: Option<&Path>) -> Vec<SessionInfo> {
        let Ok(entries) = fs::read_dir(&self.dir) else {
            return Vec::new();
        };
        let filter_canon = cwd_filter.map(|p| p.canonicalize().unwrap_or_else(|_| p.to_path_buf()));

        let mut sessions: Vec<PersistedSession> = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let Ok(bytes) = fs::read(&path) else {
                continue;
            };
            match serde_json::from_slice::<PersistedSession>(&bytes) {
                Ok(sess) => {
                    if let Some(ref wanted) = filter_canon {
                        let sess_canon = sess
                            .cwd
                            .canonicalize()
                            .unwrap_or_else(|_| sess.cwd.clone());
                        if &sess_canon != wanted && sess.cwd != cwd_filter.unwrap() {
                            continue;
                        }
                    }
                    sessions.push(sess);
                }
                Err(err) => {
                    warn!(path = %path.display(), error = %err, "Skipping unreadable session file");
                }
            }
        }

        // Most recently updated first.
        sessions.sort_by(|a, b| {
            b.updated_at
                .cmp(&a.updated_at)
                .then_with(|| a.session_id.cmp(&b.session_id))
        });

        sessions.iter().map(PersistedSession::to_session_info).collect()
    }
}

/// Append a live `SessionUpdate` to the persisted replay log, coalescing adjacent streamed text
/// chunks and folding `ToolCallUpdate`s into their originating `ToolCall` for compact storage and
/// clean replay.
pub fn record_replay_update(log: &mut Vec<SessionUpdate>, update: &SessionUpdate) {
    match update {
        SessionUpdate::UserMessageChunk(chunk) => {
            log.push(SessionUpdate::UserMessageChunk(chunk.clone()));
        }
        SessionUpdate::AgentMessageChunk(chunk) => {
            if let ContentBlock::Text(new_txt) = &chunk.content
                && let Some(SessionUpdate::AgentMessageChunk(prev)) = log.last_mut()
                && prev.message_id == chunk.message_id
                && let ContentBlock::Text(prev_txt) = &mut prev.content
            {
                prev_txt.text.push_str(&new_txt.text);
                return;
            }
            log.push(SessionUpdate::AgentMessageChunk(chunk.clone()));
        }
        SessionUpdate::AgentThoughtChunk(chunk) => {
            if let ContentBlock::Text(new_txt) = &chunk.content
                && let Some(SessionUpdate::AgentThoughtChunk(prev)) = log.last_mut()
                && prev.message_id == chunk.message_id
                && let ContentBlock::Text(prev_txt) = &mut prev.content
            {
                prev_txt.text.push_str(&new_txt.text);
                return;
            }
            log.push(SessionUpdate::AgentThoughtChunk(chunk.clone()));
        }
        SessionUpdate::ToolCall(tc) => {
            let mut sanitized = tc.clone();
            strip_ephemeral_terminals(&mut sanitized.content);
            log.push(SessionUpdate::ToolCall(sanitized));
        }
        SessionUpdate::ToolCallUpdate(upd) => {
            // Fold into the matching ToolCall if already recorded.
            for existing in log.iter_mut().rev() {
                if let SessionUpdate::ToolCall(tc) = existing
                    && tc.tool_call_id == upd.tool_call_id
                {
                    let mut fields = upd.fields.clone();
                    if let Some(ref mut content) = fields.content {
                        strip_ephemeral_terminals(content);
                    }
                    tc.update(fields);
                    return;
                }
            }
            let mut sanitized = upd.clone();
            if let Some(ref mut content) = sanitized.fields.content {
                strip_ephemeral_terminals(content);
            }
            log.push(SessionUpdate::ToolCallUpdate(sanitized));
        }
        SessionUpdate::Plan(plan) => {
            // Keep only the latest plan snapshot if the previous entry was also a plan.
            if matches!(
                log.last(),
                Some(SessionUpdate::Plan(_)) | Some(SessionUpdate::PlanUpdate(_))
            ) {
                log.pop();
            }
            log.push(SessionUpdate::Plan(plan.clone()));
        }
        SessionUpdate::PlanUpdate(plan_upd) => {
            if matches!(
                log.last(),
                Some(SessionUpdate::Plan(_)) | Some(SessionUpdate::PlanUpdate(_))
            ) {
                log.pop();
            }
            // Store canonically as baseline `Plan` when itemized, then adapt to the replaying
            // client's `clientCapabilities.plan` in `adapt_update_for_replay`.
            if let PlanUpdateContent::Items(items) = &plan_upd.plan {
                log.push(SessionUpdate::Plan(Plan::new(items.entries.clone())));
            } else {
                log.push(SessionUpdate::PlanUpdate(plan_upd.clone()));
            }
        }
        _ => {}
    }
}

/// Adapt a stored history update to match the reconnecting client's advertised capabilities.
pub fn adapt_update_for_replay(
    update: &SessionUpdate,
    client_caps: &ClientCapabilities,
) -> Option<SessionUpdate> {
    match update {
        SessionUpdate::Plan(plan) => {
            if client_caps.plan.is_some() {
                Some(SessionUpdate::PlanUpdate(PlanUpdate::new(
                    PlanUpdateContent::items("pingpong-loop", plan.entries.clone()),
                )))
            } else {
                Some(SessionUpdate::Plan(plan.clone()))
            }
        }
        SessionUpdate::PlanUpdate(plan_upd) => {
            if client_caps.plan.is_some() {
                Some(SessionUpdate::PlanUpdate(plan_upd.clone()))
            } else if let PlanUpdateContent::Items(items) = &plan_upd.plan {
                Some(SessionUpdate::Plan(Plan::new(items.entries.clone())))
            } else {
                None
            }
        }
        SessionUpdate::ToolCall(tc) => {
            let mut cloned = tc.clone();
            strip_ephemeral_terminals(&mut cloned.content);
            Some(SessionUpdate::ToolCall(cloned))
        }
        SessionUpdate::ToolCallUpdate(upd) => {
            let mut cloned = upd.clone();
            if let Some(ref mut content) = cloned.fields.content {
                strip_ephemeral_terminals(content);
            }
            Some(SessionUpdate::ToolCallUpdate(cloned))
        }
        SessionUpdate::UserMessageChunk(_)
        | SessionUpdate::AgentMessageChunk(_)
        | SessionUpdate::AgentThoughtChunk(_) => Some(update.clone()),
        _ => None,
    }
}

fn strip_ephemeral_terminals(content: &mut Vec<ToolCallContent>) {
    content.retain(|item| !matches!(item, ToolCallContent::Terminal(_)));
}

/// Mark any tool calls left `Pending` or `InProgress` (e.g. after a sudden process kill) as
/// `Failed` when restoring from disk so Zed does not display an eternal spinner on reload.
pub fn finalize_interrupted_tool_calls(log: &mut [SessionUpdate]) {
    for update in log.iter_mut() {
        match update {
            SessionUpdate::ToolCall(tc) => {
                if matches!(
                    tc.status,
                    ToolCallStatus::Pending | ToolCallStatus::InProgress
                ) {
                    tc.status = ToolCallStatus::Failed;
                }
            }
            SessionUpdate::ToolCallUpdate(upd) => {
                if matches!(
                    upd.fields.status,
                    Some(ToolCallStatus::Pending | ToolCallStatus::InProgress)
                ) {
                    upd.fields.status = Some(ToolCallStatus::Failed);
                }
            }
            _ => {}
        }
    }
}

/// Normalize a session title (collapse whitespace/newlines, trim, truncate to 120 chars).
pub fn normalize_title(raw: &str) -> Option<String> {
    let collapsed = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.is_empty() {
        return None;
    }
    let truncated: String = collapsed.chars().take(120).collect();
    Some(truncated)
}

/// Derive a default title from the first prompt's content blocks.
pub fn derive_title_from_prompt(blocks: &[ContentBlock]) -> Option<String> {
    for block in blocks {
        if let ContentBlock::Text(TextContent { text, .. }) = block {
            for line in text.lines() {
                if let Some(norm) = normalize_title(line) {
                    let short: String = norm.chars().take(80).collect();
                    return Some(short);
                }
            }
        }
    }
    None
}

/// Format current UTC time as an RFC 3339 / ISO 8601 timestamp with millisecond precision
/// (`YYYY-MM-DDTHH:MM:SS.mmmZ`).
pub fn utc_now_iso8601() -> String {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    format_unix_millis_iso8601(dur.as_secs(), dur.subsec_millis())
}

fn format_unix_millis_iso8601(total_secs: u64, millis: u32) -> String {
    let days = (total_secs / 86_400) as i64;
    let rem = total_secs % 86_400;
    let hour = rem / 3_600;
    let min = (rem % 3_600) / 60;
    let sec = rem % 60;

    // Howard Hinnant's civil-from-days algorithm (exact proleptic Gregorian calendar).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64; // [0, 146096]
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    let year = y + if m <= 2 { 1 } else { 0 };

    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{min:02}:{sec:02}.{millis:03}Z")
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_client_protocol::v1::schema::{ContentChunk, MessageId};
    use tempfile::TempDir;

    #[test]
    fn formats_unix_epoch_and_known_dates_in_iso8601() {
        assert_eq!(format_unix_millis_iso8601(0, 0), "1970-01-01T00:00:00.000Z");
        // 2026-12-16T10:00:00.250Z
        assert_eq!(
            format_unix_millis_iso8601(1_797_415_200, 250),
            "2026-12-16T10:00:00.250Z"
        );
    }

    #[test]
    fn coalesces_adjacent_chunks_with_same_message_id() {
        let mut log = Vec::new();
        let id = MessageId::new("m1");
        record_replay_update(
            &mut log,
            &SessionUpdate::AgentMessageChunk(
                ContentChunk::new(ContentBlock::from("Hello ")).message_id(id.clone()),
            ),
        );
        record_replay_update(
            &mut log,
            &SessionUpdate::AgentMessageChunk(
                ContentChunk::new(ContentBlock::from("world!")).message_id(id),
            ),
        );
        assert_eq!(log.len(), 1);
        if let SessionUpdate::AgentMessageChunk(c) = &log[0]
            && let ContentBlock::Text(t) = &c.content
        {
            assert_eq!(t.text, "Hello world!");
        } else {
            panic!("expected coalesced AgentMessageChunk");
        }
    }

    #[test]
    fn store_round_trips_saves_lists_filters_and_deletes() {
        let dir = TempDir::new().unwrap();
        let store = SessionStore::new(dir.path().to_path_buf());
        let cfg = AgentConfig::default();

        let mut s1 = PersistedSession::new(
            &SessionId::new("sess-a"),
            PathBuf::from("/tmp/proj-a"),
            vec![PathBuf::from("/tmp/extra")],
            &cfg,
        );
        s1.title = Some("First chat".to_string());
        s1.updated_at = "2026-12-16T10:00:00Z".to_string();
        store.save(&s1).unwrap();

        let mut s2 = PersistedSession::new(
            &SessionId::new("sess-b"),
            PathBuf::from("/tmp/proj-b"),
            vec![],
            &cfg,
        );
        s2.title = Some("Second chat".to_string());
        s2.updated_at = "2026-12-16T11:00:00Z".to_string();
        store.save(&s2).unwrap();

        let all = store.list(None);
        assert_eq!(all.len(), 2);
        assert_eq!(all[0].session_id.0.as_ref(), "sess-b");
        assert_eq!(all[1].session_id.0.as_ref(), "sess-a");
        assert_eq!(all[1].additional_directories, vec![PathBuf::from("/tmp/extra")]);

        let filtered = store.list(Some(Path::new("/tmp/proj-a")));
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].session_id.0.as_ref(), "sess-a");

        store.delete("sess-a").unwrap();
        assert!(store.load("sess-a").unwrap().is_none());
        // Deleting nonexistent session is idempotent
        store.delete("sess-never-existed").unwrap();
    }

    #[test]
    fn folds_tool_call_updates_strips_terminals_and_finalizes_interrupted() {
        use agent_client_protocol::v1::schema::{
            Terminal, ToolCall, ToolCallId, ToolCallUpdate, ToolCallUpdateFields,
        };

        let mut log = Vec::new();
        let tc_done = ToolCall::new(ToolCallId::new("tc-1"), "Run tests")
            .status(ToolCallStatus::InProgress)
            .content(vec![ToolCallContent::Terminal(Terminal::new("term-1"))]);
        record_replay_update(&mut log, &SessionUpdate::ToolCall(tc_done));
        record_replay_update(
            &mut log,
            &SessionUpdate::ToolCallUpdate(ToolCallUpdate::new(
                ToolCallId::new("tc-1"),
                ToolCallUpdateFields::new()
                    .status(ToolCallStatus::Completed)
                    .content(vec![
                        ToolCallContent::Terminal(Terminal::new("term-1")),
                        ToolCallContent::from("all tests passed"),
                    ]),
            )),
        );

        // Simulate a second tool call that was interrupted mid-flight when process was killed.
        let tc_stuck = ToolCall::new(ToolCallId::new("tc-2"), "Long build")
            .status(ToolCallStatus::InProgress);
        record_replay_update(&mut log, &SessionUpdate::ToolCall(tc_stuck));

        assert_eq!(log.len(), 2);
        finalize_interrupted_tool_calls(&mut log);

        match &log[0] {
            SessionUpdate::ToolCall(tc) => {
                assert_eq!(tc.status, ToolCallStatus::Completed);
                assert_eq!(tc.content.len(), 1);
                assert!(!matches!(tc.content[0], ToolCallContent::Terminal(_)));
            }
            other => panic!("expected folded ToolCall, got {other:?}"),
        }
        match &log[1] {
            SessionUpdate::ToolCall(tc) => {
                assert_eq!(tc.status, ToolCallStatus::Failed);
            }
            other => panic!("expected interrupted ToolCall marked Failed, got {other:?}"),
        }
    }
}
