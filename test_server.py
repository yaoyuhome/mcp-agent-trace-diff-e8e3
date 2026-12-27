"""Focused unit tests for core trace-diff logic, CLI, and MCP JSON-RPC 2.0 stdio."""

from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import unittest

import server


BASELINE_AGENT_JSONL = "\n".join(
    [
        json.dumps(
            {
                "type": "tool_call",
                "call_id": "c1",
                "tool": "search_docs",
                "arguments": {"q": "mcp"},
                "status": "ok",
                "latency_ms": 80,
                "usage": {"input_tokens": 120, "output_tokens": 40},
            }
        ),
        json.dumps(
            {
                "type": "tool_call",
                "call_id": "c2",
                "tool": "read_file",
                "arguments": {"path": "README.md"},
                "status": "ok",
                "latency_ms": 50,
            }
        ),
        json.dumps(
            {
                "type": "tool_call",
                "call_id": "c3",
                "tool": "run_tests",
                "arguments": {"suite": "unit"},
                "status": "ok",
                "latency_ms": 200,
            }
        ),
    ]
)

CANDIDATE_REGRESSION_JSONL = "\n".join(
    [
        json.dumps(
            {
                "type": "tool_call",
                "call_id": "c1",
                "tool": "search_docs",
                "arguments": {"q": "mcp"},
                "status": "ok",
                "latency_ms": 380,
                "usage": {"input_tokens": 150, "output_tokens": 60},
            }
        ),
        json.dumps(
            {
                "type": "tool_call",
                "call_id": "c2",
                "tool": "read_file",
                "arguments": {"path": "README.md"},
                "status": "error",
                "error": "PermissionError",
                "latency_ms": 60,
            }
        ),
        json.dumps(
            {
                "type": "tool_call",
                "call_id": "c3",
                "tool": "read_file",
                "arguments": {"path": "README.md"},
                "status": "error",
                "error": "PermissionError",
                "latency_ms": 55,
            }
        ),
        json.dumps(
            {
                "type": "tool_call",
                "call_id": "c4",
                "tool": "read_file",
                "arguments": {"path": "README.md"},
                "status": "ok",
                "latency_ms": 50,
            }
        ),
        json.dumps(
            {
                "type": "tool_call",
                "call_id": "c5",
                "tool": "run_tests",
                "arguments": {"suite": "unit"},
                "status": "ok",
                "latency_ms": 210,
            }
        ),
    ]
)

MCP_STDIO_LOG = "\n".join(
    [
        json.dumps(
            {
                "ts": 1700000000.0,
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "query_db", "arguments": {"sql": "SELECT 1"}},
            }
        ),
        json.dumps(
            {
                "ts": 1700000000.25,
                "jsonrpc": "2.0",
                "id": 1,
                "result": {"content": [{"type": "text", "text": "ok"}], "isError": False},
            }
        ),
        json.dumps(
            {
                "ts": 1700000001.0,
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "query_db", "arguments": {"sql": "SELECT * FROM missing"}},
            }
        ),
        json.dumps(
            {
                "ts": 1700000001.5,
                "jsonrpc": "2.0",
                "id": 2,
                "result": {"content": [{"type": "text", "text": "table not found"}], "isError": True},
            }
        ),
    ]
)


class CoreLogicTests(unittest.TestCase):
    def test_parse_mcp_stdio_pairs_latency_and_error(self) -> None:
        events = server.parse_trace_text(MCP_STDIO_LOG)
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0].tool, "query_db")
        self.assertEqual(events[0].status, "ok")
        self.assertAlmostEqual(events[0].latency_ms or 0.0, 250.0, places=1)
        self.assertEqual(events[1].status, "error")
        self.assertIn("table not found", events[1].error_message or "")
        self.assertAlmostEqual(events[1].latency_ms or 0.0, 500.0, places=1)

    def test_detect_retry_and_oscillation_loops(self) -> None:
        osc_jsonl = "\n".join(
            json.dumps({"type": "tool_call", "tool": t, "arguments": {"k": 1}, "status": "ok", "latency_ms": 10})
            for t in ["lint", "edit", "lint", "edit", "lint", "edit"]
        )
        loops = server.detect_retry_loops(server.parse_trace_text(osc_jsonl), min_repeats=2)
        self.assertTrue(any(lp["kind"] == "oscillation_loop" and lp["tools"] == ["lint", "edit"] for lp in loops))

    def test_diff_pinpoints_errors_latency_spikes_and_retry_loops(self) -> None:
        base = server.parse_trace_text(BASELINE_AGENT_JSONL)
        cand = server.parse_trace_text(CANDIDATE_REGRESSION_JSONL)
        report = server.diff_traces(base, cand)

        self.assertEqual(report["verdict"], "regression")
        regs = report["regressions"]
        self.assertEqual(len(regs["error_regressions"]), 1)
        self.assertEqual(regs["error_regressions"][0]["tool"], "read_file")
        self.assertEqual(len(regs["latency_spikes"]), 1)
        self.assertEqual(regs["latency_spikes"][0]["tool"], "search_docs")
        self.assertEqual(len(regs["retry_loop_regressions"]), 1)
        self.assertEqual(regs["retry_loop_regressions"][0]["tools"], ["read_file"])

    def test_diff_identical_traces_passes(self) -> None:
        base = server.parse_trace_text(BASELINE_AGENT_JSONL)
        report = server.diff_traces(base, base)
        self.assertEqual(report["verdict"], "pass")
        self.assertEqual(report["deltas"]["sequence_similarity"], 1.0)


class CLITests(unittest.TestCase):
    def test_cli_diff_and_fail_on_regression(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base_path = Path(tmp) / "base.jsonl"
            cand_path = Path(tmp) / "cand.jsonl"
            base_path.write_text(BASELINE_AGENT_JSONL, encoding="utf-8")
            cand_path.write_text(CANDIDATE_REGRESSION_JSONL, encoding="utf-8")

            buf = io.StringIO()
            rc = server.main(
                ["diff", str(base_path), str(cand_path), "--format", "json", "--fail-on-regression"],
                stdout=buf,
            )
            self.assertEqual(rc, 2)
            parsed = json.loads(buf.getvalue())
            self.assertEqual(parsed["verdict"], "regression")

            buf2 = io.StringIO()
            rc2 = server.main(["analyze", str(cand_path), "--format", "markdown"], stdout=buf2)
            self.assertEqual(rc2, 0)
            self.assertIn("Agent Trace Analysis", buf2.getvalue())


class MCPJsonRpcTests(unittest.TestCase):
    def _run_stdio_session(self, requests: list[dict], content_length: bool = False) -> list[dict]:
        chunks: list[bytes] = []
        for req in requests:
            body = json.dumps(req).encode("utf-8")
            if content_length:
                chunks.append(f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body)
            else:
                chunks.append(body + b"\n")

        in_buf = io.BytesIO(b"".join(chunks))
        out_buf = io.BytesIO()
        server.serve_stdio(in_buf, out_buf)
        raw = out_buf.getvalue()

        responses: list[dict] = []
        if content_length:
            stream = io.BytesIO(raw)
            while True:
                hdr = stream.readline()
                if not hdr:
                    break
                length = int(hdr.decode("ascii").split(":", 1)[1].strip())
                stream.readline()
                responses.append(json.loads(stream.read(length).decode("utf-8")))
        else:
            for line in raw.decode("utf-8").splitlines():
                if line.strip():
                    responses.append(json.loads(line))
        return responses

    def test_mcp_initialize_tools_list_and_tools_call_ndjson(self) -> None:
        responses = self._run_stdio_session(
            [
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "diff_agent_traces",
                        "arguments": {
                            "baseline_content": BASELINE_AGENT_JSONL,
                            "candidate_content": CANDIDATE_REGRESSION_JSONL,
                        },
                    },
                },
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "analyze_agent_trace",
                        "arguments": {"trace_content": MCP_STDIO_LOG},
                    },
                },
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {
                        "name": "detect_retry_loops",
                        "arguments": {"trace_content": CANDIDATE_REGRESSION_JSONL},
                    },
                },
            ]
        )

        # Notification yields no response -> 5 responses total
        self.assertEqual(len(responses), 5)
        self.assertEqual(responses[0]["result"]["serverInfo"]["name"], server.SERVER_NAME)

        tools = responses[1]["result"]["tools"]
        tool_names = {t["name"] for t in tools}
        self.assertEqual(tool_names, {"diff_agent_traces", "analyze_agent_trace", "detect_retry_loops"})

        diff_res = responses[2]["result"]
        self.assertFalse(diff_res["isError"])
        self.assertEqual(diff_res["structuredContent"]["verdict"], "regression")

        analyze_res = responses[3]["result"]
        self.assertEqual(analyze_res["structuredContent"]["total_calls"], 2)
        self.assertEqual(analyze_res["structuredContent"]["error_calls"], 1)

        loops_res = responses[4]["result"]
        self.assertEqual(loops_res["structuredContent"]["retry_loop_count"], 1)

    def test_mcp_content_length_framing_and_error_handling(self) -> None:
        responses = self._run_stdio_session(
            [
                {"jsonrpc": "2.0", "id": 10, "method": "tools/list"},
                {"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "no_such_tool", "arguments": {}}},
            ],
            content_length=True,
        )
        self.assertEqual(len(responses), 2)
        self.assertEqual(responses[0]["id"], 10)
        self.assertEqual(responses[1]["error"]["code"], -32601)


if __name__ == "__main__":
    unittest.main()
