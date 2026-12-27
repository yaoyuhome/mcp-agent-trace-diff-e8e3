# [MCP/CLI] AI Agent 轨迹与 MCP 调用回归对比分析器 (`mcp-agent-trace-diff-e8e3`)

Zero-dependency Python 3.11+ CLI and JSON-RPC 2.0 stdio MCP server for diffing AI agent JSONL transcripts and MCP stdio logs to pinpoint tool-call regressions, retry loops, latency spikes, and tool-sequence drift.

## Features

- **Zero external dependencies**: 100% Python 3.11+ standard library.
- **Dual format parser**: Automatically parses both AI agent JSONL transcripts (`tool_call`/`tool_result`, OpenAI/Anthropic `tool_calls`) and raw MCP JSON-RPC 2.0 stdio request/response logs (pairing `id`s to compute latency and `isError` status).
- **Regression pinpointing**:
  - Tool-call error regressions (new errors or increased error rate).
  - Latency spikes (per-tool p95 ratio and absolute delta thresholds).
  - Retry loops: consecutive identical repeats, error retry streaks, and `A <-> B` oscillation loops.
  - Tool invocation sequence diff and similarity scoring.
- **Dual interface**: Standalone CLI (`diff`, `analyze`, `mcp`) and full JSON-RPC 2.0 stdio MCP server (supporting both NDJSON and `Content-Length` framing).

## Installation

Run directly with Python 3.11+ (no installation required):

```bash
python3 server.py --help
```

Or install as an editable package with CLI console scripts (`mcp-agent-trace-diff` / `agent-trace-diff`):

```bash
pip install -e .
```

## MCP Configuration (`mcp_config.json`)

Add the server to your MCP client configuration:

```json
{
  "mcpServers": {
    "agent-trace-diff": {
      "command": "python3",
      "args": ["/absolute/path/to/server.py", "mcp"]
    }
  }
}
```

### Exposed MCP Tools

| Tool | Description |
| :--- | :--- |
| `diff_agent_traces` | Diff baseline vs candidate traces (file paths or inline text) for error regressions, latency spikes, retry loops, and sequence drift. |
| `analyze_agent_trace` | Summarize a single trace: per-tool call counts, error rates, p50/p95/max latency, token usage, and retry loops. |
| `detect_retry_loops` | Pinpoint consecutive repeat loops, error retry streaks, and `A-B-A-B` oscillation loops. |

## CLI Usage

```bash
# Diff a baseline and candidate agent transcript or MCP log
python3 server.py diff baseline.jsonl candidate.jsonl --format markdown

# Fail CI (exit code 2) when regressions are detected
python3 server.py diff baseline.jsonl candidate.jsonl --format json --fail-on-regression

# Analyze a single trace for latency and retry loops
python3 server.py analyze trace.jsonl --format markdown

# Start the JSON-RPC 2.0 stdio MCP server
python3 server.py mcp
```

## Running Tests

```bash
python3 -m unittest discover -q
```

## Support & Open Source

If this tool helps you debug and stabilize your AI agents, consider supporting the open-source ecosystem via [Open Collective](https://opencollective.com/opensource).
