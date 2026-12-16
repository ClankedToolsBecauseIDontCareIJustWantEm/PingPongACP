use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use agent_client_protocol::v1::schema::{McpServer, McpServerStdio};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::Mutex;
use tracing::{debug, info, warn};

use crate::llm::ToolDefinition;

const MCP_REQUEST_TIMEOUT: Duration = Duration::from_secs(10);

struct StdioMcpConnection {
    server_name: String,
    _child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: AtomicU64,
}

impl StdioMcpConnection {
    async fn connect(cfg: &McpServerStdio, cwd: &PathBuf) -> Result<Self, String> {
        let mut cmd = Command::new(&cfg.command);
        cmd.args(&cfg.args)
            .current_dir(cwd)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .kill_on_drop(true);
        for env_var in &cfg.env {
            cmd.env(&env_var.name, &env_var.value);
        }

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("failed to spawn MCP server '{}': {e}", cfg.name))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| format!("MCP server '{}' missing stdin", cfg.name))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| format!("MCP server '{}' missing stdout", cfg.name))?;

        let mut conn = Self {
            server_name: cfg.name.clone(),
            _child: child,
            stdin,
            stdout: BufReader::new(stdout),
            next_id: AtomicU64::new(1),
        };

        // MCP handshake: initialize -> notifications/initialized
        let _init_resp = conn
            .send_request(
                "initialize",
                json!({
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {
                        "name": "pingpong-acp",
                        "version": env!("CARGO_PKG_VERSION"),
                    }
                }),
            )
            .await?;

        conn.send_notification("notifications/initialized", json!({}))
            .await?;

        info!(mcp_server = %conn.server_name, "Connected to stdio MCP server");
        Ok(conn)
    }

    async fn send_request(&mut self, method: &str, params: Value) -> Result<Value, String> {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let msg = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        let mut line = serde_json::to_string(&msg).map_err(|e| e.to_string())?;
        line.push('\n');

        tokio::time::timeout(MCP_REQUEST_TIMEOUT, async {
            self.stdin
                .write_all(line.as_bytes())
                .await
                .map_err(|e| format!("write to MCP '{}' failed: {e}", self.server_name))?;
            self.stdin
                .flush()
                .await
                .map_err(|e| format!("flush to MCP '{}' failed: {e}", self.server_name))?;

            let mut buf = String::new();
            loop {
                buf.clear();
                let n = self
                    .stdout
                    .read_line(&mut buf)
                    .await
                    .map_err(|e| format!("read from MCP '{}' failed: {e}", self.server_name))?;
                if n == 0 {
                    return Err(format!("MCP server '{}' closed stdout", self.server_name));
                }
                let trimmed = buf.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
                    continue;
                };
                if val.get("id").and_then(Value::as_u64) == Some(id) {
                    if let Some(err) = val.get("error") {
                        return Err(format!("MCP '{}' error: {err}", self.server_name));
                    }
                    return Ok(val.get("result").cloned().unwrap_or(Value::Null));
                }
            }
        })
        .await
        .map_err(|_| format!("MCP request '{method}' to '{}' timed out", self.server_name))?
    }

    async fn send_notification(&mut self, method: &str, params: Value) -> Result<(), String> {
        let msg = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
        });
        let mut line = serde_json::to_string(&msg).map_err(|e| e.to_string())?;
        line.push('\n');
        self.stdin
            .write_all(line.as_bytes())
            .await
            .map_err(|e| format!("write notification to MCP '{}' failed: {e}", self.server_name))?;
        self.stdin
            .flush()
            .await
            .map_err(|e| format!("flush notification to MCP '{}' failed: {e}", self.server_name))?;
        Ok(())
    }

    async fn list_tools(&mut self) -> Result<Vec<(String, ToolDefinition)>, String> {
        let result = self.send_request("tools/list", json!({})).await?;
        let mut out = Vec::new();
        if let Some(tools) = result.get("tools").and_then(Value::as_array) {
            for t in tools {
                let Some(raw_name) = t.get("name").and_then(Value::as_str) else {
                    continue;
                };
                let description = t
                    .get("description")
                    .and_then(Value::as_str)
                    .unwrap_or("MCP tool")
                    .to_string();
                let schema = t
                    .get("inputSchema")
                    .cloned()
                    .unwrap_or_else(|| json!({ "type": "object", "properties": {} }));
                let qualified = format!(
                    "mcp__{}__{}",
                    sanitize_tool_segment(&self.server_name),
                    sanitize_tool_segment(raw_name)
                );
                out.push((
                    raw_name.to_string(),
                    ToolDefinition {
                        name: qualified,
                        description: format!("[MCP:{}] {description}", self.server_name),
                        parameters: schema,
                    },
                ));
            }
        }
        Ok(out)
    }

    async fn call_tool(&mut self, raw_tool_name: &str, arguments: Value) -> Result<String, String> {
        let result = self
            .send_request(
                "tools/call",
                json!({
                    "name": raw_tool_name,
                    "arguments": arguments,
                }),
            )
            .await?;

        if let Some(blocks) = result.get("content").and_then(Value::as_array) {
            let texts: Vec<String> = blocks
                .iter()
                .filter_map(|b| b.get("text").and_then(Value::as_str).map(ToString::to_string))
                .collect();
            if !texts.is_empty() {
                return Ok(texts.join("\n"));
            }
        }
        Ok(result.to_string())
    }
}

struct RegisteredMcpTool {
    conn: Arc<Mutex<StdioMcpConnection>>,
    raw_name: String,
    definition: ToolDefinition,
}

/// Manages session-scoped stdio MCP servers forwarded by the ACP client in `session/new`.
#[derive(Default)]
pub struct McpManager {
    tools: HashMap<String, RegisteredMcpTool>,
    _connections: Vec<Arc<Mutex<StdioMcpConnection>>>,
}

impl McpManager {
    pub async fn connect_all(servers: Vec<McpServer>, cwd: PathBuf) -> Self {
        let mut manager = Self::default();
        for server in servers {
            match server {
                McpServer::Stdio(stdio_cfg) => {
                    match StdioMcpConnection::connect(&stdio_cfg, &cwd).await {
                        Ok(mut conn) => {
                            let discovered = match conn.list_tools().await {
                                Ok(t) => t,
                                Err(e) => {
                                    debug!(
                                        mcp_server = %stdio_cfg.name,
                                        error = %e,
                                        "MCP tools/list returned no tools"
                                    );
                                    Vec::new()
                                }
                            };
                            let shared = Arc::new(Mutex::new(conn));
                            for (raw_name, def) in discovered {
                                manager.tools.insert(
                                    def.name.clone(),
                                    RegisteredMcpTool {
                                        conn: shared.clone(),
                                        raw_name,
                                        definition: def,
                                    },
                                );
                            }
                            manager._connections.push(shared);
                        }
                        Err(e) => {
                            warn!(
                                mcp_server = %stdio_cfg.name,
                                error = %e,
                                "Failed to connect to stdio MCP server"
                            );
                        }
                    }
                }
                other => {
                    debug!(?other, "Skipping non-stdio MCP server transport");
                }
            }
        }
        manager
    }

    pub fn tool_definitions(&self) -> Vec<ToolDefinition> {
        self.tools.values().map(|t| t.definition.clone()).collect()
    }

    pub fn has_tool(&self, qualified_name: &str) -> bool {
        self.tools.contains_key(qualified_name)
    }

    pub async fn call_tool(&self, qualified_name: &str, args: Value) -> Result<String, String> {
        let Some(entry) = self.tools.get(qualified_name) else {
            return Err(format!("Unknown MCP tool '{qualified_name}'"));
        };
        let mut conn = entry.conn.lock().await;
        conn.call_tool(&entry.raw_name, args).await
    }
}

fn sanitize_tool_segment(raw: &str) -> String {
    raw.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}
