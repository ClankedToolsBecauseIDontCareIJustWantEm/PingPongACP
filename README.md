# dual-acp

A Rust [Agent Client Protocol (ACP)](https://agentclientprotocol.com/) coding agent for [Zed](https://zed.dev) that deterministically automates a multi-round loop between an **Implementer** LLM and a strictly read-only **Reviewer** LLM inside a single Agent Panel thread.

## Features

- **Deterministic Implementer ↔ Reviewer loop** — Model A implements changes in your workspace, `dual-acp` collects the real file/git diff and test output, and Model B reviews it with read-only tools until it explicitly returns `APPROVED` (or reaches the configured max rounds).
- **Direct multi-provider support** — Built-in streaming adapters for Google Gemini, OpenAI, Anthropic, and OpenAI-compatible gateways (LiteLLM, OpenRouter, vLLM, etc.).
- **Native Zed integration** — Streams thoughts, messages, live diffs, terminal runs, checklists, permission prompts, cancellation (`session/cancel`), stdio MCP servers, and multi-root workspaces.
- **YOLO mode & composer controls** — Toggle between interactive permission prompts and YOLO auto-approval (plus models and max rounds) right inside Zed's Agent Panel composer.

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

Add an entry to `~/.config/zed/settings.json` pointing to the compiled binary:

```json
{
  "agent_servers": {
    "Dual-Model Review Agent": {
      "type": "custom",
      "command": "/absolute/path/to/dual-acp/target/release/dual-acp",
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

Open Zed's Agent Panel, start a new thread, and select **Dual-Model Review Agent**.

## Configuration

| Environment Variable | Default | Description |
|---|---|---|
| `IMPLEMENTER_MODEL` | `gemini-4-neon` | Model ID for the Implementer |
| `IMPLEMENTER_PROVIDER` | *(inferred)* | `google`, `openai`, `openai-compatible`, `anthropic`, or `mock` |
| `IMPLEMENTER_API_KEY` | *(provider key)* | Explicit API key for the Implementer |
| `IMPLEMENTER_BASE_URL` | *(provider default)* | Custom API base URL |
| `REVIEWER_MODEL` | `gpt-6.3-astra` | Model ID for the Reviewer |
| `REVIEWER_PROVIDER` | *(inferred)* | `google`, `openai`, `openai-compatible`, `anthropic`, or `mock` |
| `REVIEWER_API_KEY` | *(provider key)* | Explicit API key for the Reviewer |
| `REVIEWER_BASE_URL` | *(provider default)* | Custom API base URL |
| `MAX_REVIEW_ROUNDS` | `4` | Maximum Implementer ↔ Reviewer rounds (`1`–`20`) |
| `REVIEWER_CAN_RUN_TESTS` | `false` | Allow Reviewer to run read-only test/lint commands |
| `YOLO_MODE` | `false` | Auto-approve edits, deletions, commands, and MCP tools without prompting |
| `MAX_TOOL_STEPS_PER_PHASE` | `100` | Tool-call budget per phase (`0` = unlimited); wraps up gracefully if hit |
| `OPENAI_API_MODE` | *(auto)* | Force `responses` or `chat_completions` (`openai` defaults to `/v1/responses`, `openai-compatible` defaults to `/v1/chat/completions`) |
| `OPENAI_REASONING_EFFORT` | *(model default)* | Optional OpenAI reasoning effort (`low`, `medium`, `high`, etc.) |
| `IMPLEMENTER_MODEL_OPTIONS` | *(built-in list)* | Comma-separated model choices for Zed's composer dropdown |
| `REVIEWER_MODEL_OPTIONS` | *(built-in list)* | Comma-separated reviewer choices for Zed's composer dropdown |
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
  --cancel-prompt "ACP_TCK_CANCEL please wait" \
  -- ./target/release/dual-acp
```

To inspect live JSON-RPC messages inside Zed, run **`dev: open acp logs`** from the Command Palette.
