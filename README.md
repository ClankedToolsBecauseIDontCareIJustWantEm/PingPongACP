# PingPong ACP

A Rust [Agent Client Protocol (ACP)](https://agentclientprotocol.com/) coding agent that deterministically automates a multi-round loop between an **Implementer** LLM and a strictly read-only **Reviewer** LLM inside a single Agent Panel thread.

## Features

- **Deterministic Implementer ↔ Reviewer loop** — Model A implements changes in your workspace, `pingpong-acp` collects the real file/git diff and test output, and Model B reviews it with read-only tools until it explicitly returns `APPROVED` (or reaches the configured max rounds).
- **API keys or provider subscriptions** — Supports direct streaming APIs (Google Gemini, OpenAI, Anthropic, and OpenAI-compatible gateways) **and** subscription-authenticated child ACP CLIs (`antigravity-acp` / `agy` for Google Antigravity, `codex-acp` for ChatGPT Plus/Pro, `claude-acp` for Claude Pro/Max, `gemini-acp` for GCP/Enterprise Gemini CLI, or any custom ACP v1 binary). You can mix and match per role.
- **Native Zed integration** — Streams thoughts, messages, live diffs, terminal runs, checklists, permission prompts, cancellation (`session/cancel`), stdio MCP servers, and multi-root workspaces.
- **YOLO mode & composer controls** — Toggle between interactive permission prompts and YOLO auto-approval, switch **Review Loop** between **Ping-Pong** and **Direct (Implementer only)** between any two prompts, and change models or max rounds right inside Zed's Agent Panel composer.
- **Persistent chat history** — Atomically saves transcripts, tool calls/diffs, composer settings, and both models' LLM histories on disk and implements ACP `session/load`, `session/resume`, `session/list`, `session/delete`, and `session/set_title` so threads survive `pingpong-acp` restarts and appear in Zed's thread history.

## How It Works

```text
User Prompt
   │
   ▼
[Implementer (Model A)] ── edits files / runs commands ──► [Ground-Truth Diff Collector]
   ▲                                                                    │
   │                                                                    ▼
   └────────── blocking issues (round < max) ───────────── [Reviewer (Model B, read-only)]
                                                                        │
                                                           APPROVED or max rounds reached
                                                                        ▼
                                                                 Final Summary
```

## Quick Start

### 1. Build

Requires Rust 1.88+.

```bash
cargo build --release
```

### 2. Add to Zed

Add an entry to `~/.config/zed/settings.json` pointing to the compiled binary.

#### Option A — Provider Subscriptions (no API keys required)

Sign in once with the official CLIs you want to use (`agy login`, `codex login`, or `claude login`), then select `antigravity-acp`, `codex-acp`, or `claude-acp` per role (either role can also use an API key provider):

```json
{
  "agent_servers": {
    "PingPong ACP": {
      "type": "custom",
      "command": "/absolute/path/to/pingpong-acp/target/release/pingpong-acp",
      "args": [],
      "env": {
        "IMPLEMENTER_PROVIDER": "antigravity-acp",
        "IMPLEMENTER_MODEL": "gemini-4-neon",
        "REVIEWER_PROVIDER": "codex-acp",
        "MAX_REVIEW_ROUNDS": "4",
        "YOLO_MODE": "false"
      }
    }
  }
}
```

> **Note:** Subscription providers automatically resolve the installed CLI (`agy acp`, `codex-acp`, `claude-agent-acp`, `gemini --acp`) or fall back to `npx`, and strip shell `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `GEMINI_API_KEY` unless you explicitly set `IMPLEMENTER_API_KEY` / `REVIEWER_API_KEY` so your subscription quota is used instead of API credits.

#### Option B — Direct API Keys

```json
{
  "agent_servers": {
    "PingPong ACP": {
      "type": "custom",
      "command": "/absolute/path/to/pingpong-acp/target/release/pingpong-acp",
      "args": [],
      "env": {
        "IMPLEMENTER_MODEL": "gemini-4-neon",
        "IMPLEMENTER_PROVIDER": "google",
        "GEMINI_API_KEY": "your-gemini-api-key",
        "REVIEWER_MODEL": "gpt-6.3-astra",
        "REVIEWER_PROVIDER": "openai",
        "OPENAI_API_KEY": "your-openai-api-key",
        "MAX_REVIEW_ROUNDS": "4",
        "YOLO_MODE": "false"
      }
    }
  }
}
```

Open Zed's Agent Panel, start a new thread, and select **PingPong ACP**.

## Configuration

| Environment Variable | Default | Description |
|---|---|---|
| `IMPLEMENTER_MODEL` | `gemini-4-neon` (or `default` for ACP) | Model ID for the Implementer |
| `IMPLEMENTER_PROVIDER` | *(inferred)* | Direct API: `google`, `openai`, `openai-compatible`, `anthropic`, `mock` · Subscription CLI: `antigravity-acp`, `codex-acp`, `claude-acp`, `gemini-acp`, `acp` |
| `IMPLEMENTER_API_KEY` | *(provider key)* | Explicit API key for the Implementer |
| `IMPLEMENTER_BASE_URL` | *(provider default)* | Custom API base URL |
| `IMPLEMENTER_ACP_COMMAND` | *(preset lookup)* | Custom executable for a child ACP Implementer (overrides preset lookup) |
| `IMPLEMENTER_ACP_ARGS` | *(empty)* | Extra args for the child ACP Implementer (JSON array or shell-split string) |
| `IMPLEMENTER_ACP_AUTH_METHOD` | *(auto)* | Explicit ACP `authenticate` methodId override (e.g. `oauth-personal`, `chatgpt`, `vertex-ai`) |
| `REVIEWER_MODEL` | `gpt-6.3-astra` (or `default` for ACP) | Model ID for the Reviewer |
| `REVIEWER_PROVIDER` | *(inferred)* | Direct API: `google`, `openai`, `openai-compatible`, `anthropic`, `mock` · Subscription CLI: `antigravity-acp`, `codex-acp`, `claude-acp`, `gemini-acp`, `acp` |
| `REVIEWER_API_KEY` | *(provider key)* | Explicit API key for the Reviewer |
| `REVIEWER_BASE_URL` | *(provider default)* | Custom API base URL |
| `REVIEWER_ACP_COMMAND` | *(preset lookup)* | Custom executable for a child ACP Reviewer (overrides preset lookup) |
| `REVIEWER_ACP_ARGS` | *(empty)* | Extra args for the child ACP Reviewer (JSON array or shell-split string) |
| `REVIEWER_ACP_AUTH_METHOD` | *(auto)* | Explicit ACP `authenticate` methodId override (e.g. `oauth-personal`, `chatgpt`, `vertex-ai`) |
| `PINGPONG_ENABLED` | `true` | Set to `false` / `off` / `direct` to start in Direct (Implementer-only) mode; also toggleable per prompt via **Review Loop** in Zed's composer |
| `MAX_REVIEW_ROUNDS` | `4` | Max rounds (`1`–`100`), `unlimited` / `0` (no cap — runs until approved or stopped), or `forever` / `continuous` (never stops automatically — keeps ping-ponging until manually stopped) |
| `REVIEWER_CAN_RUN_TESTS` | `false` | Allow Reviewer to run read-only test/lint commands |
| `YOLO_MODE` | `false` | Auto-approve edits, deletions, commands, and MCP tools without prompting |
| `MAX_TOOL_STEPS_PER_PHASE` | `100` | Tool-call budget per phase (`0` = unlimited); wraps up gracefully if hit |
| `OPENAI_API_MODE` | *(auto)* | Force `responses` or `chat_completions` (`openai` defaults to `/v1/responses`, `openai-compatible` defaults to `/v1/chat/completions`) |
| `OPENAI_REASONING_EFFORT` | *(model default)* | Optional OpenAI reasoning effort (`low`, `medium`, `high`, etc.) |
| `IMPLEMENTER_MODEL_OPTIONS` | *(built-in list)* | Comma-separated model choices for Zed's composer dropdown |
| `REVIEWER_MODEL_OPTIONS` | *(built-in list)* | Comma-separated reviewer choices for Zed's composer dropdown |
| `PINGPONG_ACP_SESSIONS_DIR` | `~/.local/share/pingpong-acp/sessions` | Directory where persistent session JSON files are stored (also respects `XDG_DATA_HOME`) |
| `RUST_LOG` | `info` | Log verbosity (written strictly to `stderr`) |

Fallback API key variables (`GEMINI_API_KEY` / `GOOGLE_API_KEY`, `OPENAI_API_KEY`, `OPENAI_COMPATIBLE_API_KEY`, `ANTHROPIC_API_KEY`) are read automatically.

## Development & Testing

```bash
# Run unit and ACP integration tests
cargo test

# Run official ACP v1 compliance checks (offline mock mode)
uvx --from git+https://github.com/agentclientprotocol/acp-tck acp-tck \
  --protocol-version 1 \
  --agent-env IMPLEMENTER_PROVIDER=mock \
  --agent-env REVIEWER_PROVIDER=mock \
  --agent-env PINGPONG_ACP_SESSIONS_DIR=/tmp/pingpong-acp-tck-sessions \
  --cancel-prompt "ACP_TCK_CANCEL please wait" \
  -- ./target/release/pingpong-acp
```

To inspect live JSON-RPC messages inside Zed, run **`dev: open acp logs`** from the Command Palette.
