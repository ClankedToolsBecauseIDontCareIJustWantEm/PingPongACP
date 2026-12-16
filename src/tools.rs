use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use agent_client_protocol::v1::schema::{
    CreateTerminalRequest, Diff, KillTerminalRequest, PermissionOption, PermissionOptionKind,
    ReadTextFileRequest, ReleaseTerminalRequest, RequestPermissionOutcome,
    RequestPermissionRequest, SessionId, SessionUpdate, Terminal, TerminalOutputRequest, ToolCall,
    ToolCallContent, ToolCallId, ToolCallLocation, ToolCallStatus, ToolCallUpdate,
    ToolCallUpdateFields, ToolKind, WaitForTerminalExitRequest, WriteTextFileRequest,
};
use regex::Regex;
use serde_json::{Value, json};
use tokio::process::Command;
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;
use walkdir::{DirEntry, WalkDir};

use crate::acp_bridge::AcpClientBridge;
use crate::llm::ToolDefinition;
use crate::mcp::McpManager;

const MAX_TOOL_OUTPUT_CHARS: usize = 100_000;
const TERMINAL_OUTPUT_BYTE_LIMIT: u64 = 128 * 1024;

/// Access mode enforced by the tool executor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolAccessMode {
    /// Full workspace access for the Implementer model.
    Implementer,
    /// Strictly read-only access for the Reviewer model (optionally allowing test/lint commands).
    Reviewer { can_run_tests: bool },
}

/// Remembers `allow_always` / `reject_always` permission decisions within a session.
#[derive(Debug, Default)]
pub struct PermissionPolicy {
    decisions: HashMap<String, bool>,
}

impl PermissionPolicy {
    pub fn cached(&self, category: &str) -> Option<bool> {
        self.decisions.get(category).copied()
    }

    pub fn record(&mut self, category: impl Into<String>, allowed: bool) {
        self.decisions.insert(category.into(), allowed);
    }
}

/// Recorded shell command output so the Reviewer sees real test/lint execution evidence.
#[derive(Debug, Clone)]
pub struct CommandExecutionRecord {
    pub command_display: String,
    pub exit_code: Option<i32>,
    pub output: String,
}

/// Recorded file edit executed via the tool layer (used as a fallback diff source if the client
/// keeps edited buffers in memory without flushing to disk).
#[derive(Debug, Clone)]
pub struct RecordedFileEdit {
    pub path: PathBuf,
    pub old_text: Option<String>,
    pub new_text: Option<String>,
}

/// Outcome of executing a single model tool call.
#[derive(Debug, Clone)]
pub struct ToolExecutionOutput {
    pub content: String,
    pub is_error: bool,
    pub cancelled: bool,
    pub command_record: Option<CommandExecutionRecord>,
}

/// Tool schemas exposed to the Implementer model.
pub fn implementer_tool_definitions() -> Vec<ToolDefinition> {
    vec![
        read_file_tool_def(),
        write_file_tool_def(),
        edit_file_tool_def(),
        delete_file_tool_def(),
        list_files_tool_def(),
        search_files_tool_def(),
        run_command_tool_def(false),
    ]
}

/// Tool schemas exposed to the Reviewer model (strictly read-only + mandatory `submit_review`).
pub fn reviewer_tool_definitions(can_run_tests: bool) -> Vec<ToolDefinition> {
    let mut defs = vec![
        read_file_tool_def(),
        list_files_tool_def(),
        search_files_tool_def(),
    ];
    if can_run_tests {
        defs.push(run_command_tool_def(true));
    }
    defs.push(submit_review_tool_def());
    defs
}

fn read_file_tool_def() -> ToolDefinition {
    ToolDefinition {
        name: "read_file".to_string(),
        description: "Read a UTF-8 text file inside the workspace. Supports optional 1-based line offset and line limit.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Relative or absolute path within the workspace root." },
                "start_line": { "type": "integer", "description": "Optional 1-based starting line number." },
                "limit": { "type": "integer", "description": "Optional maximum number of lines to return." }
            },
            "required": ["path"]
        }),
    }
}

fn write_file_tool_def() -> ToolDefinition {
    ToolDefinition {
        name: "write_file".to_string(),
        description: "Create or overwrite a text file inside the workspace.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Relative or absolute path within the workspace root." },
                "content": { "type": "string", "description": "Complete text content to write to the file." }
            },
            "required": ["path", "content"]
        }),
    }
}

fn edit_file_tool_def() -> ToolDefinition {
    ToolDefinition {
        name: "edit_file".to_string(),
        description: "Replace an exact text snippet inside an existing workspace file.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Relative or absolute path within the workspace root." },
                "old_text": { "type": "string", "description": "Exact existing text to replace." },
                "new_text": { "type": "string", "description": "Replacement text." },
                "replace_all": { "type": "boolean", "description": "Replace every occurrence if true (default false)." }
            },
            "required": ["path", "old_text", "new_text"]
        }),
    }
}

fn delete_file_tool_def() -> ToolDefinition {
    ToolDefinition {
        name: "delete_file".to_string(),
        description: "Delete a file inside the workspace.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Relative or absolute path within the workspace root." }
            },
            "required": ["path"]
        }),
    }
}

fn list_files_tool_def() -> ToolDefinition {
    ToolDefinition {
        name: "list_files".to_string(),
        description: "List files and directories inside the workspace (ignoring .git, target, node_modules).".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Optional subdirectory within the workspace (defaults to workspace root)." },
                "max_depth": { "type": "integer", "description": "Maximum directory traversal depth (default 4)." }
            }
        }),
    }
}

fn search_files_tool_def() -> ToolDefinition {
    ToolDefinition {
        name: "search_files".to_string(),
        description: "Search workspace text files using a regular expression and return matching file:line entries.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "pattern": { "type": "string", "description": "Regular expression pattern to search for." },
                "path": { "type": "string", "description": "Optional subdirectory or file within the workspace." },
                "max_results": { "type": "integer", "description": "Maximum number of matches to return (default 50)." }
            },
            "required": ["pattern"]
        }),
    }
}

fn run_command_tool_def(read_only_hint: bool) -> ToolDefinition {
    let desc = if read_only_hint {
        "Run a read-only verification command (such as tests, typecheck, or linter) inside the workspace. Do NOT modify workspace files."
    } else {
        "Execute a command (e.g., build, test, linter, git) inside the workspace."
    };
    ToolDefinition {
        name: "run_command".to_string(),
        description: desc.to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "command": { "type": "string", "description": "Executable name or shell command." },
                "args": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "Optional argument list. If omitted and command contains spaces or shell operators, it is run via `sh -c`."
                },
                "cwd": { "type": "string", "description": "Optional working subdirectory inside the workspace root." }
            },
            "required": ["command"]
        }),
    }
}

pub fn submit_review_tool_def() -> ToolDefinition {
    ToolDefinition {
        name: "submit_review".to_string(),
        description: "Submit the structured final code review verdict for the current round. You MUST call this tool once you have finished inspecting the changes.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "verdict": {
                    "type": "string",
                    "enum": ["APPROVED", "CHANGES_REQUESTED"],
                    "description": "APPROVED only if there are zero blocking issues; otherwise CHANGES_REQUESTED."
                },
                "blocking_issues": {
                    "type": "array",
                    "description": "Concrete bugs, edge cases, security/correctness issues, or unmet requirements that MUST be fixed.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "file": { "type": "string", "description": "Workspace-relative file path (or 'proposal' for non-file proposals)." },
                            "line": { "type": "integer", "description": "Optional 1-based line number." },
                            "severity": { "type": "string", "enum": ["critical", "high", "medium", "low"] },
                            "description": { "type": "string", "description": "Concrete explanation of the defect or unmet requirement." },
                            "suggested_fix": { "type": "string", "description": "Optional actionable fix suggestion." }
                        },
                        "required": ["file", "severity", "description"]
                    }
                },
                "non_blocking_notes": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "Optional non-blocking suggestions or observations that do not require another revision round."
                },
                "summary": {
                    "type": "string",
                    "description": "Concise review rationale summarizing what was checked and why the verdict was reached."
                }
            },
            "required": ["verdict", "blocking_issues", "non_blocking_notes", "summary"]
        }),
    }
}

/// Resolve `raw_path` strictly inside `workspace_root`, rejecting path traversal and symlink escapes.
pub fn resolve_workspace_path(workspace_root: &Path, raw_path: &str) -> Result<PathBuf, String> {
    resolve_workspace_path_with_roots(workspace_root, &[], raw_path)
}

/// Resolve `raw_path` strictly within `primary_cwd` or any of `additional_roots`.
///
/// Relative paths resolve against `primary_cwd`; absolute paths are accepted if they lie within
/// `primary_cwd` or any root in `additional_roots`. Symlink and `..` escapes outside all roots
/// are rejected.
pub fn resolve_workspace_path_with_roots(
    primary_cwd: &Path,
    additional_roots: &[PathBuf],
    raw_path: &str,
) -> Result<PathBuf, String> {
    let trimmed = raw_path.trim();
    if trimmed.is_empty() {
        return Err("path must not be empty".to_string());
    }

    let primary_root = primary_cwd
        .canonicalize()
        .unwrap_or_else(|_| normalize_lexical(primary_cwd));

    let mut allowed_roots: Vec<PathBuf> = vec![primary_root.clone()];
    for extra in additional_roots {
        let canon = extra
            .canonicalize()
            .unwrap_or_else(|_| normalize_lexical(extra));
        if !allowed_roots.contains(&canon) {
            allowed_roots.push(canon);
        }
    }

    let candidate = {
        let p = Path::new(trimmed);
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            primary_root.join(p)
        }
    };

    let normalized = normalize_lexical(&candidate);
    let in_allowed_roots = |path: &Path| allowed_roots.iter().any(|root| path.starts_with(root));

    // Also allow the raw lexical path before canonicalizing macOS `/var` -> `/private/var` aliases
    // when the target exists on disk and its canonical path is inside an allowed root.
    if normalized.exists() {
        let canonical = normalized
            .canonicalize()
            .map_err(|e| format!("failed to canonicalize '{}': {e}", normalized.display()))?;
        if !in_allowed_roots(&canonical) {
            return Err(format!(
                "path '{}' escapes allowed workspace roots",
                raw_path
            ));
        }
        return Ok(canonical);
    }

    // For non-existent files, verify the nearest existing ancestor's canonical path is inside an allowed root.
    let mut ancestor = normalized.parent();
    while let Some(dir) = ancestor {
        if dir.exists() {
            let canonical_dir = dir
                .canonicalize()
                .map_err(|e| format!("failed to canonicalize '{}': {e}", dir.display()))?;
            if !in_allowed_roots(&canonical_dir) {
                return Err(format!(
                    "parent directory '{}' escapes allowed workspace roots",
                    dir.display()
                ));
            }
            let tail = normalized.strip_prefix(dir).unwrap_or(Path::new(""));
            return Ok(canonical_dir.join(tail));
        }
        ancestor = dir.parent();
    }

    if !in_allowed_roots(&normalized) {
        return Err(format!(
            "path '{}' escapes allowed workspace roots",
            raw_path
        ));
    }

    Ok(normalized)
}

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::Prefix(p) => out.push(p.as_os_str()),
            Component::RootDir => out.push(comp.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            Component::Normal(s) => out.push(s),
        }
    }
    out
}

/// Workspace-scoped tool executor that reports every tool call via ACP `session/update`
/// and requests permission via `session/request_permission` before mutating or executing commands.
pub struct ToolExecutor {
    pub session_id: SessionId,
    pub cwd: PathBuf,
    pub additional_roots: Vec<PathBuf>,
    pub bridge: Arc<dyn AcpClientBridge>,
    pub permissions: Arc<Mutex<PermissionPolicy>>,
    pub mode: ToolAccessMode,
    pub yolo_mode: bool,
    pub recorded_edits: Arc<Mutex<Vec<RecordedFileEdit>>>,
    pub mcp: Option<Arc<McpManager>>,
}

impl ToolExecutor {
    pub fn new(
        session_id: SessionId,
        cwd: PathBuf,
        bridge: Arc<dyn AcpClientBridge>,
        permissions: Arc<Mutex<PermissionPolicy>>,
        mode: ToolAccessMode,
    ) -> Self {
        Self {
            session_id,
            cwd,
            additional_roots: Vec::new(),
            bridge,
            permissions,
            mode,
            yolo_mode: false,
            recorded_edits: Arc::new(Mutex::new(Vec::new())),
            mcp: None,
        }
    }

    pub fn with_additional_roots(mut self, roots: Vec<PathBuf>) -> Self {
        self.additional_roots = roots;
        self
    }

    pub fn with_mcp(mut self, mcp: Option<Arc<McpManager>>) -> Self {
        self.mcp = mcp;
        self
    }

    pub fn with_yolo_mode(mut self, yolo_mode: bool) -> Self {
        self.yolo_mode = yolo_mode;
        self
    }

    fn resolve_path(&self, raw_path: &str) -> Result<PathBuf, String> {
        resolve_workspace_path_with_roots(&self.cwd, &self.additional_roots, raw_path)
    }

    pub async fn take_recorded_edits(&self) -> Vec<RecordedFileEdit> {
        let mut guard = self.recorded_edits.lock().await;
        std::mem::take(&mut *guard)
    }

    pub async fn execute(
        &self,
        tool_name: &str,
        args: &Value,
        cancel: &CancellationToken,
    ) -> ToolExecutionOutput {
        if cancel.is_cancelled() {
            return ToolExecutionOutput {
                content: "Tool execution cancelled.".to_string(),
                is_error: true,
                cancelled: true,
                command_record: None,
            };
        }

        // Enforce strict read-only Reviewer boundary in code regardless of model output.
        if let ToolAccessMode::Reviewer { can_run_tests } = self.mode {
            match tool_name {
                "read_file" | "list_files" | "search_files" => {}
                "run_command" if can_run_tests => {}
                "run_command" => {
                    return ToolExecutionOutput {
                        content: "Permission denied: Reviewer is not allowed to run commands when REVIEWER_CAN_RUN_TESTS is disabled.".to_string(),
                        is_error: true,
                        cancelled: false,
                        command_record: None,
                    };
                }
                _ => {
                    return ToolExecutionOutput {
                        content: format!(
                            "Permission denied: tool '{tool_name}' is forbidden in read-only Reviewer mode."
                        ),
                        is_error: true,
                        cancelled: false,
                        command_record: None,
                    };
                }
            }
        }

        match tool_name {
            "read_file" => self.tool_read_file(args, cancel).await,
            "write_file" => self.tool_write_file(args, cancel).await,
            "edit_file" => self.tool_edit_file(args, cancel).await,
            "delete_file" => self.tool_delete_file(args, cancel).await,
            "list_files" => self.tool_list_files(args, cancel).await,
            "search_files" => self.tool_search_files(args, cancel).await,
            "run_command" => self.tool_run_command(args, cancel).await,
            other => {
                if let Some(mcp) = &self.mcp
                    && mcp.has_tool(other)
                {
                    return self.tool_mcp_call(mcp, other, args, cancel).await;
                }
                ToolExecutionOutput {
                    content: format!("Unknown tool '{other}'"),
                    is_error: true,
                    cancelled: false,
                    command_record: None,
                }
            }
        }
    }

    async fn tool_mcp_call(
        &self,
        mcp: &McpManager,
        tool_name: &str,
        args: &Value,
        cancel: &CancellationToken,
    ) -> ToolExecutionOutput {
        let tool_id = new_tool_call_id("mcp");
        let call = ToolCall::new(tool_id.clone(), format!("MCP tool {tool_name}"))
            .name(tool_name.to_string())
            .kind(ToolKind::Other)
            .status(ToolCallStatus::Pending)
            .raw_input(args.clone());
        self.announce_tool_call(call.clone()).await;

        match self.request_permission_for("MCP tools", &call, cancel).await {
            Ok(true) => {}
            Ok(false) => {
                let msg = format!("User rejected permission to call MCP tool '{tool_name}'.");
                self.update_tool_call(
                    &tool_id,
                    ToolCallUpdateFields::new()
                        .status(ToolCallStatus::Failed)
                        .content(vec![ToolCallContent::from(msg.clone())]),
                )
                .await;
                return err_out(msg);
            }
            Err(_) => {
                self.update_tool_call(
                    &tool_id,
                    ToolCallUpdateFields::new().status(ToolCallStatus::Failed),
                )
                .await;
                return cancelled_out();
            }
        }

        self.update_tool_call(
            &tool_id,
            ToolCallUpdateFields::new().status(ToolCallStatus::InProgress),
        )
        .await;

        let res = tokio::select! {
            _ = cancel.cancelled() => {
                self.update_tool_call(&tool_id, ToolCallUpdateFields::new().status(ToolCallStatus::Failed)).await;
                return cancelled_out();
            }
            out = mcp.call_tool(tool_name, args.clone()) => out,
        };

        match res {
            Ok(text) => {
                let truncated = truncate_text(&text, MAX_TOOL_OUTPUT_CHARS);
                self.update_tool_call(
                    &tool_id,
                    ToolCallUpdateFields::new()
                        .status(ToolCallStatus::Completed)
                        .content(vec![ToolCallContent::from(truncated.clone())]),
                )
                .await;
                ToolExecutionOutput {
                    content: truncated,
                    is_error: false,
                    cancelled: false,
                    command_record: None,
                }
            }
            Err(err) => {
                self.update_tool_call(
                    &tool_id,
                    ToolCallUpdateFields::new()
                        .status(ToolCallStatus::Failed)
                        .content(vec![ToolCallContent::from(err.clone())]),
                )
                .await;
                err_out(err)
            }
        }
    }

    /// Read text file directly (routing through ACP `fs/read_text_file` if advertised, else local fs).
    pub async fn read_file_raw(
        &self,
        abs_path: &Path,
        start_line: Option<u32>,
        limit: Option<u32>,
        cancel: &CancellationToken,
    ) -> Result<String, (String, bool)> {
        let caps = self.bridge.client_capabilities();
        if caps.fs.read_text_file {
            let mut req = ReadTextFileRequest::new(self.session_id.clone(), abs_path.to_path_buf());
            if let Some(line) = start_line {
                req = req.line(line);
            }
            if let Some(lim) = limit {
                req = req.limit(lim);
            }
            match self.bridge.read_text_file(req, cancel).await {
                Ok(resp) => Ok(resp.content),
                Err(err) if err.code == agent_client_protocol::ErrorCode::REQUEST_CANCELLED => {
                    Err(("Cancelled".to_string(), true))
                }
                Err(err) => Err((format!("fs/read_text_file failed: {err}"), false)),
            }
        } else {
            let read_res = tokio::select! {
                _ = cancel.cancelled() => return Err(("Cancelled".to_string(), true)),
                r = tokio::fs::read_to_string(abs_path) => r,
            };
            let full = read_res
                .map_err(|e| (format!("failed to read '{}': {e}", abs_path.display()), false))?;
            Ok(slice_lines(&full, start_line, limit))
        }
    }

    async fn write_file_raw(
        &self,
        abs_path: &Path,
        content: &str,
        cancel: &CancellationToken,
    ) -> Result<(), (String, bool)> {
        let caps = self.bridge.client_capabilities();
        if caps.fs.write_text_file {
            if let Some(parent) = abs_path.parent() {
                let _ = tokio::fs::create_dir_all(parent).await;
            }
            let req = WriteTextFileRequest::new(
                self.session_id.clone(),
                abs_path.to_path_buf(),
                content.to_string(),
            );
            match self.bridge.write_text_file(req, cancel).await {
                Ok(_) => Ok(()),
                Err(err) if err.code == agent_client_protocol::ErrorCode::REQUEST_CANCELLED => {
                    Err(("Cancelled".to_string(), true))
                }
                Err(err) => Err((format!("fs/write_text_file failed: {err}"), false)),
            }
        } else {
            if let Some(parent) = abs_path.parent() {
                tokio::fs::create_dir_all(parent)
                    .await
                    .map_err(|e| (format!("failed to create parent directories: {e}"), false))?;
            }
            tokio::select! {
                _ = cancel.cancelled() => Err(("Cancelled".to_string(), true)),
                res = tokio::fs::write(abs_path, content) => res
                    .map_err(|e| (format!("failed to write '{}': {e}", abs_path.display()), false)),
            }
        }
    }

    async fn announce_tool_call(&self, call: ToolCall) {
        let _ = self
            .bridge
            .send_update(&self.session_id, SessionUpdate::ToolCall(call))
            .await;
    }

    async fn update_tool_call(&self, id: &ToolCallId, fields: ToolCallUpdateFields) {
        let _ = self
            .bridge
            .send_update(
                &self.session_id,
                SessionUpdate::ToolCallUpdate(ToolCallUpdate::new(id.clone(), fields)),
            )
            .await;
    }

    async fn request_permission_for(
        &self,
        category: &str,
        tool_call: &ToolCall,
        cancel: &CancellationToken,
    ) -> Result<bool, bool> {
        if self.yolo_mode {
            return Ok(true);
        }

        {
            let policy = self.permissions.lock().await;
            if let Some(cached) = policy.cached(category) {
                return Ok(cached);
            }
        }

        let options = vec![
            PermissionOption::new("allow_once", "Allow once", PermissionOptionKind::AllowOnce),
            PermissionOption::new(
                "allow_always",
                format!("Always allow {category}"),
                PermissionOptionKind::AllowAlways,
            ),
            PermissionOption::new("reject_once", "Reject", PermissionOptionKind::RejectOnce),
            PermissionOption::new(
                "reject_always",
                format!("Always reject {category}"),
                PermissionOptionKind::RejectAlways,
            ),
        ];

        let req = RequestPermissionRequest::new(
            self.session_id.clone(),
            ToolCallUpdate::from(tool_call.clone()),
            options,
        );

        match self.bridge.request_permission(req, cancel).await {
            Ok(resp) => match resp.outcome {
                RequestPermissionOutcome::Cancelled => Err(true),
                RequestPermissionOutcome::Selected(selected) => {
                    let id = selected.option_id.0.as_ref();
                    match id {
                        "allow_once" => Ok(true),
                        "allow_always" => {
                            self.permissions.lock().await.record(category, true);
                            Ok(true)
                        }
                        "reject_always" => {
                            self.permissions.lock().await.record(category, false);
                            Ok(false)
                        }
                        _ => Ok(false),
                    }
                }
                _ => Ok(false),
            },
            Err(err) if err.code == agent_client_protocol::ErrorCode::REQUEST_CANCELLED => {
                Err(true)
            }
            Err(_) => {
                // If the client explicitly rejected the request or does not handle permissions,
                // fail closed so we never mutate files without authorization.
                Ok(false)
            }
        }
    }

    async fn tool_read_file(&self, args: &Value, cancel: &CancellationToken) -> ToolExecutionOutput {
        let Some(raw_path) = args.get("path").and_then(Value::as_str) else {
            return err_out("missing required argument 'path'");
        };
        let start_line = args
            .get("start_line")
            .and_then(Value::as_u64)
            .map(|n| n as u32);
        let limit = args.get("limit").and_then(Value::as_u64).map(|n| n as u32);

        let tool_id = new_tool_call_id("read");
        let abs_path = match self.resolve_path(raw_path) {
            Ok(p) => p,
            Err(e) => return err_out(e),
        };

        let mut loc = ToolCallLocation::new(abs_path.clone());
        if let Some(l) = start_line {
            loc = loc.line(l);
        }

        let title = match (start_line, limit) {
            (Some(s), Some(l)) => format!("Read {raw_path} (lines {s}–{})", s.saturating_add(l).saturating_sub(1)),
            (Some(s), None) => format!("Read {raw_path} (from line {s})"),
            (None, Some(l)) => format!("Read {raw_path} (first {l} lines)"),
            (None, None) => format!("Read {raw_path}"),
        };

        let call = ToolCall::new(tool_id.clone(), title)
            .name("read_file")
            .kind(ToolKind::Read)
            .status(ToolCallStatus::InProgress)
            .locations(vec![loc])
            .raw_input(args.clone());
        self.announce_tool_call(call).await;

        match self.read_file_raw(&abs_path, start_line, limit, cancel).await {
            Ok(content) => {
                let truncated = truncate_text(&content, MAX_TOOL_OUTPUT_CHARS);
                self.update_tool_call(
                    &tool_id,
                    ToolCallUpdateFields::new()
                        .status(ToolCallStatus::Completed)
                        .raw_output(json!({ "bytes": content.len() })),
                )
                .await;
                ToolExecutionOutput {
                    content: truncated,
                    is_error: false,
                    cancelled: false,
                    command_record: None,
                }
            }
            Err((msg, cancelled)) => {
                self.update_tool_call(
                    &tool_id,
                    ToolCallUpdateFields::new()
                        .status(ToolCallStatus::Failed)
                        .content(vec![ToolCallContent::from(msg.clone())]),
                )
                .await;
                ToolExecutionOutput {
                    content: msg,
                    is_error: true,
                    cancelled,
                    command_record: None,
                }
            }
        }
    }

    async fn tool_write_file(
        &self,
        args: &Value,
        cancel: &CancellationToken,
    ) -> ToolExecutionOutput {
        let Some(raw_path) = args.get("path").and_then(Value::as_str) else {
            return err_out("missing required argument 'path'");
        };
        let Some(new_content) = args.get("content").and_then(Value::as_str) else {
            return err_out("missing required argument 'content'");
        };

        let abs_path = match self.resolve_path(raw_path) {
            Ok(p) => p,
            Err(e) => return err_out(e),
        };

        let old_text = self
            .read_file_raw(&abs_path, None, None, cancel)
            .await
            .ok();

        let diff = Diff::new(abs_path.clone(), new_content.to_string()).old_text(old_text);
        let tool_id = new_tool_call_id("write");
        let call = ToolCall::new(tool_id.clone(), format!("Write {raw_path}"))
            .name("write_file")
            .kind(ToolKind::Edit)
            .status(ToolCallStatus::Pending)
            .locations(vec![ToolCallLocation::new(abs_path.clone())])
            .content(vec![ToolCallContent::Diff(diff.clone())])
            .raw_input(json!({ "path": raw_path, "bytes": new_content.len() }));

        self.announce_tool_call(call.clone()).await;

        match self
            .request_permission_for("file edits", &call, cancel)
            .await
        {
            Ok(true) => {}
            Ok(false) => {
                let msg = format!("User rejected permission to write '{raw_path}'.");
                self.update_tool_call(
                    &tool_id,
                    ToolCallUpdateFields::new()
                        .status(ToolCallStatus::Failed)
                        .content(vec![
                            ToolCallContent::Diff(diff),
                            ToolCallContent::from(msg.clone()),
                        ]),
                )
                .await;
                return err_out(msg);
            }
            Err(_cancelled) => {
                self.update_tool_call(
                    &tool_id,
                    ToolCallUpdateFields::new().status(ToolCallStatus::Failed),
                )
                .await;
                return cancelled_out();
            }
        }

        self.update_tool_call(
            &tool_id,
            ToolCallUpdateFields::new().status(ToolCallStatus::InProgress),
        )
        .await;

        match self.write_file_raw(&abs_path, new_content, cancel).await {
            Ok(()) => {
                self.recorded_edits.lock().await.push(RecordedFileEdit {
                    path: abs_path.clone(),
                    old_text: diff.old_text.clone(),
                    new_text: Some(new_content.to_string()),
                });
                self.update_tool_call(
                    &tool_id,
                    ToolCallUpdateFields::new()
                        .status(ToolCallStatus::Completed)
                        .content(vec![ToolCallContent::Diff(diff)])
                        .raw_output(json!({ "written": true, "path": abs_path })),
                )
                .await;
                ToolExecutionOutput {
                    content: format!("Successfully wrote {} bytes to {raw_path}.", new_content.len()),
                    is_error: false,
                    cancelled: false,
                    command_record: None,
                }
            }
            Err((msg, cancelled)) => {
                self.update_tool_call(
                    &tool_id,
                    ToolCallUpdateFields::new()
                        .status(ToolCallStatus::Failed)
                        .content(vec![ToolCallContent::from(msg.clone())]),
                )
                .await;
                ToolExecutionOutput {
                    content: msg,
                    is_error: true,
                    cancelled,
                    command_record: None,
                }
            }
        }
    }

    async fn tool_edit_file(&self, args: &Value, cancel: &CancellationToken) -> ToolExecutionOutput {
        let Some(raw_path) = args.get("path").and_then(Value::as_str) else {
            return err_out("missing required argument 'path'");
        };
        let Some(old_snippet) = args.get("old_text").and_then(Value::as_str) else {
            return err_out("missing required argument 'old_text'");
        };
        let Some(new_snippet) = args.get("new_text").and_then(Value::as_str) else {
            return err_out("missing required argument 'new_text'");
        };
        let replace_all = args
            .get("replace_all")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        let abs_path = match self.resolve_path(raw_path) {
            Ok(p) => p,
            Err(e) => return err_out(e),
        };

        let existing = match self.read_file_raw(&abs_path, None, None, cancel).await {
            Ok(c) => c,
            Err((msg, cancelled)) => {
                return ToolExecutionOutput {
                    content: msg,
                    is_error: true,
                    cancelled,
                    command_record: None,
                };
            }
        };

        let occurrences = existing.matches(old_snippet).count();
        if occurrences == 0 {
            return err_out(format!(
                "old_text was not found in '{raw_path}'. Read the file again and provide an exact match."
            ));
        }
        if occurrences > 1 && !replace_all {
            return err_out(format!(
                "old_text matched {occurrences} locations in '{raw_path}'. Provide more surrounding context or set replace_all: true."
            ));
        }

        let updated = if replace_all {
            existing.replace(old_snippet, new_snippet)
        } else {
            existing.replacen(old_snippet, new_snippet, 1)
        };

        let diff = Diff::new(abs_path.clone(), updated.clone()).old_text(existing);
        let tool_id = new_tool_call_id("edit");
        let call = ToolCall::new(tool_id.clone(), format!("Edit {raw_path}"))
            .name("edit_file")
            .kind(ToolKind::Edit)
            .status(ToolCallStatus::Pending)
            .locations(vec![ToolCallLocation::new(abs_path.clone())])
            .content(vec![ToolCallContent::Diff(diff.clone())])
            .raw_input(json!({ "path": raw_path, "replace_all": replace_all }));

        self.announce_tool_call(call.clone()).await;

        match self
            .request_permission_for("file edits", &call, cancel)
            .await
        {
            Ok(true) => {}
            Ok(false) => {
                let msg = format!("User rejected permission to edit '{raw_path}'.");
                self.update_tool_call(
                    &tool_id,
                    ToolCallUpdateFields::new()
                        .status(ToolCallStatus::Failed)
                        .content(vec![
                            ToolCallContent::Diff(diff),
                            ToolCallContent::from(msg.clone()),
                        ]),
                )
                .await;
                return err_out(msg);
            }
            Err(_) => {
                self.update_tool_call(
                    &tool_id,
                    ToolCallUpdateFields::new().status(ToolCallStatus::Failed),
                )
                .await;
                return cancelled_out();
            }
        }

        self.update_tool_call(
            &tool_id,
            ToolCallUpdateFields::new().status(ToolCallStatus::InProgress),
        )
        .await;

        match self.write_file_raw(&abs_path, &updated, cancel).await {
            Ok(()) => {
                self.recorded_edits.lock().await.push(RecordedFileEdit {
                    path: abs_path.clone(),
                    old_text: diff.old_text.clone(),
                    new_text: Some(updated),
                });
                self.update_tool_call(
                    &tool_id,
                    ToolCallUpdateFields::new()
                        .status(ToolCallStatus::Completed)
                        .content(vec![ToolCallContent::Diff(diff)])
                        .raw_output(json!({ "edited": true, "replacements": if replace_all { occurrences } else { 1 } })),
                )
                .await;
                ToolExecutionOutput {
                    content: format!("Successfully updated '{raw_path}'."),
                    is_error: false,
                    cancelled: false,
                    command_record: None,
                }
            }
            Err((msg, cancelled)) => {
                self.update_tool_call(
                    &tool_id,
                    ToolCallUpdateFields::new()
                        .status(ToolCallStatus::Failed)
                        .content(vec![ToolCallContent::from(msg.clone())]),
                )
                .await;
                ToolExecutionOutput {
                    content: msg,
                    is_error: true,
                    cancelled,
                    command_record: None,
                }
            }
        }
    }

    async fn tool_delete_file(
        &self,
        args: &Value,
        cancel: &CancellationToken,
    ) -> ToolExecutionOutput {
        let Some(raw_path) = args.get("path").and_then(Value::as_str) else {
            return err_out("missing required argument 'path'");
        };
        let abs_path = match self.resolve_path(raw_path) {
            Ok(p) => p,
            Err(e) => return err_out(e),
        };

        let tool_id = new_tool_call_id("delete");
        let call = ToolCall::new(tool_id.clone(), format!("Delete {raw_path}"))
            .name("delete_file")
            .kind(ToolKind::Delete)
            .status(ToolCallStatus::Pending)
            .locations(vec![ToolCallLocation::new(abs_path.clone())])
            .raw_input(args.clone());
        self.announce_tool_call(call.clone()).await;

        match self
            .request_permission_for("file deletions", &call, cancel)
            .await
        {
            Ok(true) => {}
            Ok(false) => {
                let msg = format!("User rejected permission to delete '{raw_path}'.");
                self.update_tool_call(
                    &tool_id,
                    ToolCallUpdateFields::new()
                        .status(ToolCallStatus::Failed)
                        .content(vec![ToolCallContent::from(msg.clone())]),
                )
                .await;
                return err_out(msg);
            }
            Err(_) => {
                self.update_tool_call(
                    &tool_id,
                    ToolCallUpdateFields::new().status(ToolCallStatus::Failed),
                )
                .await;
                return cancelled_out();
            }
        }

        self.update_tool_call(
            &tool_id,
            ToolCallUpdateFields::new().status(ToolCallStatus::InProgress),
        )
        .await;

        let prior_content = tokio::fs::read_to_string(&abs_path).await.ok();
        match tokio::fs::remove_file(&abs_path).await {
            Ok(()) => {
                self.recorded_edits.lock().await.push(RecordedFileEdit {
                    path: abs_path.clone(),
                    old_text: prior_content,
                    new_text: None,
                });
                self.update_tool_call(
                    &tool_id,
                    ToolCallUpdateFields::new()
                        .status(ToolCallStatus::Completed)
                        .raw_output(json!({ "deleted": true })),
                )
                .await;
                ToolExecutionOutput {
                    content: format!("Deleted '{raw_path}'."),
                    is_error: false,
                    cancelled: false,
                    command_record: None,
                }
            }
            Err(e) => {
                let msg = format!("Failed to delete '{raw_path}': {e}");
                self.update_tool_call(
                    &tool_id,
                    ToolCallUpdateFields::new()
                        .status(ToolCallStatus::Failed)
                        .content(vec![ToolCallContent::from(msg.clone())]),
                )
                .await;
                err_out(msg)
            }
        }
    }

    async fn tool_list_files(
        &self,
        args: &Value,
        cancel: &CancellationToken,
    ) -> ToolExecutionOutput {
        let explicit_path = args.get("path").and_then(Value::as_str);
        let raw_path = explicit_path.unwrap_or(".");
        let max_depth = args
            .get("max_depth")
            .and_then(Value::as_u64)
            .unwrap_or(4)
            .min(12) as usize;

        let abs_dir = match self.resolve_path(raw_path) {
            Ok(p) => p,
            Err(e) => return err_out(e),
        };

        let mut dirs_to_walk = vec![abs_dir.clone()];
        if explicit_path.is_none() || explicit_path == Some(".") {
            for extra in &self.additional_roots {
                let extra_canon = extra.canonicalize().unwrap_or_else(|_| extra.clone());
                if !dirs_to_walk.iter().any(|d| extra_canon.starts_with(d)) {
                    dirs_to_walk.push(extra_canon);
                }
            }
        }

        let tool_id = new_tool_call_id("list");
        let call = ToolCall::new(tool_id.clone(), format!("List files in {raw_path}"))
            .name("list_files")
            .kind(ToolKind::Search)
            .status(ToolCallStatus::InProgress)
            .locations(vec![ToolCallLocation::new(abs_dir)])
            .raw_input(args.clone());
        self.announce_tool_call(call).await;

        let root_canonical = self.cwd.canonicalize().unwrap_or_else(|_| self.cwd.clone());
        let list_fut = tokio::task::spawn_blocking(move || {
            let mut entries = Vec::new();
            'outer: for dir in &dirs_to_walk {
                for entry in WalkDir::new(dir)
                    .max_depth(max_depth)
                    .into_iter()
                    .filter_entry(should_descend)
                    .flatten()
                {
                    if entry.depth() == 0 {
                        continue;
                    }
                    let display_path = entry
                        .path()
                        .strip_prefix(&root_canonical)
                        .unwrap_or(entry.path());
                    let suffix = if entry.file_type().is_dir() { "/" } else { "" };
                    entries.push(format!("{}{}", display_path.display(), suffix));
                    if entries.len() >= 500 {
                        entries.push("... [truncated at 500 entries]".to_string());
                        break 'outer;
                    }
                }
            }
            entries.sort();
            entries
        });

        let entries = tokio::select! {
            _ = cancel.cancelled() => {
                self.update_tool_call(&tool_id, ToolCallUpdateFields::new().status(ToolCallStatus::Failed)).await;
                return cancelled_out();
            }
            res = list_fut => res.unwrap_or_default(),
        };

        let output = if entries.is_empty() {
            "(empty directory)".to_string()
        } else {
            entries.join("\n")
        };

        self.update_tool_call(
            &tool_id,
            ToolCallUpdateFields::new()
                .status(ToolCallStatus::Completed)
                .raw_output(json!({ "count": entries.len() })),
        )
        .await;

        ToolExecutionOutput {
            content: truncate_text(&output, MAX_TOOL_OUTPUT_CHARS),
            is_error: false,
            cancelled: false,
            command_record: None,
        }
    }

    async fn tool_search_files(
        &self,
        args: &Value,
        cancel: &CancellationToken,
    ) -> ToolExecutionOutput {
        let Some(pattern) = args.get("pattern").and_then(Value::as_str) else {
            return err_out("missing required argument 'pattern'");
        };
        let explicit_path = args.get("path").and_then(Value::as_str);
        let raw_path = explicit_path.unwrap_or(".");
        let max_results = args
            .get("max_results")
            .and_then(Value::as_u64)
            .unwrap_or(50)
            .min(200) as usize;

        let regex = match Regex::new(pattern) {
            Ok(r) => r,
            Err(e) => return err_out(format!("invalid regex '{pattern}': {e}")),
        };
        let abs_target = match self.resolve_path(raw_path) {
            Ok(p) => p,
            Err(e) => return err_out(e),
        };

        let mut targets_to_search = vec![abs_target];
        if explicit_path.is_none() || explicit_path == Some(".") {
            for extra in &self.additional_roots {
                let extra_canon = extra.canonicalize().unwrap_or_else(|_| extra.clone());
                if !targets_to_search.iter().any(|t| extra_canon.starts_with(t)) {
                    targets_to_search.push(extra_canon);
                }
            }
        }

        let tool_id = new_tool_call_id("search");
        let call = ToolCall::new(tool_id.clone(), format!("Search `{pattern}` in {raw_path}"))
            .name("search_files")
            .kind(ToolKind::Search)
            .status(ToolCallStatus::InProgress)
            .raw_input(args.clone());
        self.announce_tool_call(call).await;

        let root_canonical = self.cwd.canonicalize().unwrap_or_else(|_| self.cwd.clone());
        let search_fut = tokio::task::spawn_blocking(move || {
            let mut matches = Vec::new();
            for target in &targets_to_search {
                for entry in WalkDir::new(target)
                    .into_iter()
                    .filter_entry(should_descend)
                    .flatten()
                {
                    if !entry.file_type().is_file() {
                        continue;
                    }
                    let Ok(meta) = entry.metadata() else {
                        continue;
                    };
                    if meta.len() > 512 * 1024 {
                        continue;
                    }
                    let Ok(content) = std::fs::read_to_string(entry.path()) else {
                        continue;
                    };
                    let display_path = entry
                        .path()
                        .strip_prefix(&root_canonical)
                        .unwrap_or(entry.path());
                    for (idx, line) in content.lines().enumerate() {
                        if regex.is_match(line) {
                            matches.push(format!(
                                "{}:{}: {}",
                                display_path.display(),
                                idx + 1,
                                line
                            ));
                            if matches.len() >= max_results {
                                return matches;
                            }
                        }
                    }
                }
            }
            matches
        });

        let matches = tokio::select! {
            _ = cancel.cancelled() => {
                self.update_tool_call(&tool_id, ToolCallUpdateFields::new().status(ToolCallStatus::Failed)).await;
                return cancelled_out();
            }
            res = search_fut => res.unwrap_or_default(),
        };

        let output = if matches.is_empty() {
            format!("No matches found for `{pattern}`.")
        } else {
            matches.join("\n")
        };

        self.update_tool_call(
            &tool_id,
            ToolCallUpdateFields::new()
                .status(ToolCallStatus::Completed)
                .raw_output(json!({ "matches": matches.len() })),
        )
        .await;

        ToolExecutionOutput {
            content: truncate_text(&output, MAX_TOOL_OUTPUT_CHARS),
            is_error: false,
            cancelled: false,
            command_record: None,
        }
    }

    async fn tool_run_command(
        &self,
        args: &Value,
        cancel: &CancellationToken,
    ) -> ToolExecutionOutput {
        let Some(command_str) = args.get("command").and_then(Value::as_str) else {
            return err_out("missing required argument 'command'");
        };
        let explicit_args: Option<Vec<String>> = args.get("args").and_then(Value::as_array).map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(ToString::to_string))
                .collect()
        });

        let exec_cwd = match args.get("cwd").and_then(Value::as_str) {
            Some(sub) => match self.resolve_path(sub) {
                Ok(p) => p,
                Err(e) => return err_out(e),
            },
            None => self.cwd.clone(),
        };

        let (program, cmd_args, display) = match explicit_args {
            Some(a) if !a.is_empty() => {
                let disp = format!("{command_str} {}", a.join(" "));
                (command_str.to_string(), a, disp)
            }
            _ => {
                // Run via sh -c so shell pipelines/flags work seamlessly
                (
                    "/bin/sh".to_string(),
                    vec!["-c".to_string(), command_str.to_string()],
                    command_str.to_string(),
                )
            }
        };

        let tool_id = new_tool_call_id("exec");
        let call = ToolCall::new(tool_id.clone(), format!("Run `{display}`"))
            .name("run_command")
            .kind(ToolKind::Execute)
            .status(ToolCallStatus::Pending)
            .raw_input(json!({ "command": display, "cwd": exec_cwd }));
        self.announce_tool_call(call.clone()).await;

        match self
            .request_permission_for("shell commands", &call, cancel)
            .await
        {
            Ok(true) => {}
            Ok(false) => {
                let msg = format!("User rejected permission to run `{display}`.");
                self.update_tool_call(
                    &tool_id,
                    ToolCallUpdateFields::new()
                        .status(ToolCallStatus::Failed)
                        .content(vec![ToolCallContent::from(msg.clone())]),
                )
                .await;
                return err_out(msg);
            }
            Err(_) => {
                self.update_tool_call(
                    &tool_id,
                    ToolCallUpdateFields::new().status(ToolCallStatus::Failed),
                )
                .await;
                return cancelled_out();
            }
        }

        self.update_tool_call(
            &tool_id,
            ToolCallUpdateFields::new().status(ToolCallStatus::InProgress),
        )
        .await;

        let caps = self.bridge.client_capabilities();
        if caps.terminal {
            self.run_via_acp_terminal(&tool_id, &program, cmd_args, exec_cwd, &display, cancel)
                .await
        } else {
            self.run_via_local_process(&tool_id, &program, &cmd_args, &exec_cwd, &display, cancel)
                .await
        }
    }

    async fn run_via_acp_terminal(
        &self,
        tool_id: &ToolCallId,
        program: &str,
        args: Vec<String>,
        cwd: PathBuf,
        display: &str,
        cancel: &CancellationToken,
    ) -> ToolExecutionOutput {
        let create_req = CreateTerminalRequest::new(self.session_id.clone(), program.to_string())
            .args(args)
            .cwd(cwd)
            .output_byte_limit(TERMINAL_OUTPUT_BYTE_LIMIT);

        let term_id = match self.bridge.create_terminal(create_req, cancel).await {
            Ok(resp) => resp.terminal_id,
            Err(err) if err.code == agent_client_protocol::ErrorCode::REQUEST_CANCELLED => {
                self.update_tool_call(
                    tool_id,
                    ToolCallUpdateFields::new().status(ToolCallStatus::Failed),
                )
                .await;
                return cancelled_out();
            }
            Err(err) => {
                let msg = format!("terminal/create failed: {err}");
                self.update_tool_call(
                    tool_id,
                    ToolCallUpdateFields::new()
                        .status(ToolCallStatus::Failed)
                        .content(vec![ToolCallContent::from(msg.clone())]),
                )
                .await;
                return err_out(msg);
            }
        };

        // Embed the live terminal into the tool call before waiting/releasing (per ACP spec).
        self.update_tool_call(
            tool_id,
            ToolCallUpdateFields::new()
                .status(ToolCallStatus::InProgress)
                .content(vec![ToolCallContent::Terminal(Terminal::new(
                    term_id.clone(),
                ))]),
        )
        .await;

        let wait_req = WaitForTerminalExitRequest::new(self.session_id.clone(), term_id.clone());
        let exit_res = self.bridge.wait_for_terminal_exit(wait_req, cancel).await;

        if let Err(err) = &exit_res
            && err.code == agent_client_protocol::ErrorCode::REQUEST_CANCELLED
        {
            let _ = self
                .bridge
                .kill_terminal(KillTerminalRequest::new(
                    self.session_id.clone(),
                    term_id.clone(),
                ))
                .await;
            let _ = self
                .bridge
                .release_terminal(ReleaseTerminalRequest::new(
                    self.session_id.clone(),
                    term_id.clone(),
                ))
                .await;
            self.update_tool_call(
                tool_id,
                ToolCallUpdateFields::new().status(ToolCallStatus::Failed),
            )
            .await;
            return cancelled_out();
        }

        let output_resp = self
            .bridge
            .terminal_output(
                TerminalOutputRequest::new(self.session_id.clone(), term_id.clone()),
                cancel,
            )
            .await;

        let _ = self
            .bridge
            .release_terminal(ReleaseTerminalRequest::new(
                self.session_id.clone(),
                term_id.clone(),
            ))
            .await;

        let exit_code = exit_res
            .ok()
            .and_then(|r| r.exit_status.exit_code)
            .map(|c| c as i32);
        let output_text = output_resp
            .map(|r| r.output)
            .unwrap_or_else(|e| format!("(failed to read terminal output: {e})"));

        let succeeded = exit_code == Some(0);
        let status = if succeeded {
            ToolCallStatus::Completed
        } else {
            ToolCallStatus::Failed
        };

        self.update_tool_call(
            tool_id,
            ToolCallUpdateFields::new()
                .status(status)
                .raw_output(json!({ "exit_code": exit_code })),
        )
        .await;

        let formatted = format!(
            "exit_code: {}\noutput:\n{}",
            exit_code
                .map(|c| c.to_string())
                .unwrap_or_else(|| "unknown".to_string()),
            truncate_text(&output_text, MAX_TOOL_OUTPUT_CHARS)
        );

        ToolExecutionOutput {
            content: formatted,
            is_error: !succeeded,
            cancelled: false,
            command_record: Some(CommandExecutionRecord {
                command_display: display.to_string(),
                exit_code,
                output: truncate_text(&output_text, 8_000),
            }),
        }
    }

    async fn run_via_local_process(
        &self,
        tool_id: &ToolCallId,
        program: &str,
        args: &[String],
        cwd: &Path,
        display: &str,
        cancel: &CancellationToken,
    ) -> ToolExecutionOutput {
        let mut child = match Command::new(program)
            .args(args)
            .current_dir(cwd)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true)
            .spawn()
        {
            Ok(c) => c,
            Err(e) => {
                let msg = format!("Failed to spawn `{display}`: {e}");
                self.update_tool_call(
                    tool_id,
                    ToolCallUpdateFields::new()
                        .status(ToolCallStatus::Failed)
                        .content(vec![ToolCallContent::from(msg.clone())]),
                )
                .await;
                return err_out(msg);
            }
        };

        let mut stdout_pipe = child.stdout.take();
        let mut stderr_pipe = child.stderr.take();
        let stdout_task = tokio::spawn(async move {
            let mut buf = Vec::new();
            if let Some(ref mut out) = stdout_pipe {
                let _ = tokio::io::AsyncReadExt::read_to_end(out, &mut buf).await;
            }
            buf
        });
        let stderr_task = tokio::spawn(async move {
            let mut buf = Vec::new();
            if let Some(ref mut err) = stderr_pipe {
                let _ = tokio::io::AsyncReadExt::read_to_end(err, &mut buf).await;
            }
            buf
        });

        let status = tokio::select! {
            _ = cancel.cancelled() => {
                let _ = child.kill().await;
                let _ = child.wait().await;
                stdout_task.abort();
                stderr_task.abort();
                self.update_tool_call(
                    tool_id,
                    ToolCallUpdateFields::new().status(ToolCallStatus::Failed),
                ).await;
                return cancelled_out();
            }
            res = child.wait() => match res {
                Ok(status) => status,
                Err(e) => {
                    stdout_task.abort();
                    stderr_task.abort();
                    let msg = format!("Command `{display}` failed: {e}");
                    self.update_tool_call(
                        tool_id,
                        ToolCallUpdateFields::new()
                            .status(ToolCallStatus::Failed)
                            .content(vec![ToolCallContent::from(msg.clone())]),
                    ).await;
                    return err_out(msg);
                }
            }
        };

        let stdout_bytes = stdout_task.await.unwrap_or_default();
        let stderr_bytes = stderr_task.await.unwrap_or_default();
        let exit_code = status.code();
        let stdout = String::from_utf8_lossy(&stdout_bytes);
        let stderr = String::from_utf8_lossy(&stderr_bytes);
        let mut combined = String::new();
        if !stdout.is_empty() {
            combined.push_str(&stdout);
        }
        if !stderr.is_empty() {
            if !combined.is_empty() && !combined.ends_with('\n') {
                combined.push('\n');
            }
            combined.push_str(&stderr);
        }

        let succeeded = status.success();
        let truncated = truncate_text(&combined, MAX_TOOL_OUTPUT_CHARS);

        self.update_tool_call(
            tool_id,
            ToolCallUpdateFields::new()
                .status(if succeeded {
                    ToolCallStatus::Completed
                } else {
                    ToolCallStatus::Failed
                })
                .content(vec![ToolCallContent::from(truncated.clone())])
                .raw_output(json!({ "exit_code": exit_code })),
        )
        .await;

        let formatted = format!(
            "exit_code: {}\noutput:\n{}",
            exit_code
                .map(|c| c.to_string())
                .unwrap_or_else(|| "unknown".to_string()),
            truncated
        );

        ToolExecutionOutput {
            content: formatted,
            is_error: !succeeded,
            cancelled: false,
            command_record: Some(CommandExecutionRecord {
                command_display: display.to_string(),
                exit_code,
                output: truncate_text(&combined, 8_000),
            }),
        }
    }
}

fn new_tool_call_id(prefix: &str) -> ToolCallId {
    ToolCallId::new(format!("{prefix}-{}", Uuid::new_v4()))
}

fn err_out(msg: impl Into<String>) -> ToolExecutionOutput {
    ToolExecutionOutput {
        content: msg.into(),
        is_error: true,
        cancelled: false,
        command_record: None,
    }
}

fn cancelled_out() -> ToolExecutionOutput {
    ToolExecutionOutput {
        content: "Operation cancelled.".to_string(),
        is_error: true,
        cancelled: true,
        command_record: None,
    }
}

fn should_descend(entry: &DirEntry) -> bool {
    if entry.depth() == 0 {
        return true;
    }
    let name = entry.file_name().to_string_lossy();
    !matches!(
        name.as_ref(),
        ".git" | "target" | "node_modules" | ".venv" | "venv" | "__pycache__" | ".next" | "dist"
    )
}

fn slice_lines(content: &str, start_line: Option<u32>, limit: Option<u32>) -> String {
    if start_line.is_none() && limit.is_none() {
        return content.to_string();
    }
    let start_idx = start_line.unwrap_or(1).saturating_sub(1) as usize;
    let iter = content.lines().skip(start_idx);
    let lines: Vec<&str> = match limit {
        Some(lim) => iter.take(lim as usize).collect(),
        None => iter.collect(),
    };
    lines.join("\n")
}

fn truncate_text(input: &str, max_chars: usize) -> String {
    if input.chars().count() <= max_chars {
        return input.to_string();
    }
    let mut out: String = input.chars().take(max_chars).collect();
    out.push_str("\n... [output truncated] ...");
    out
}
