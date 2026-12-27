#!/usr/bin/env python3
"""Zero-dependency CLI & JSON-RPC 2.0 stdio MCP server for diffing AI agent
JSONL transcripts and MCP stdio logs to pinpoint tool-call regressions,
retry loops, and latency spikes.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
import difflib
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any, BinaryIO, TextIO

SERVER_NAME = "mcp-agent-trace-diff-e8e3"
SERVER_VERSION = "0.1.0"
MCP_PROTOCOL_VERSION = "2024-11-05"


@dataclass
class TraceEvent:
    """Normalized tool-call event extracted from an agent transcript or MCP log."""

    index: int
    call_id: str
    tool: str
    status: str  # "ok" or "error"
    error_message: str | None = None
    latency_ms: float | None = None
    timestamp_ms: float | None = None
    args_hash: str = ""
    args_preview: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    source_kind: str = "agent_jsonl"


def _parse_timestamp_ms(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        # Heuristic: values < 1e11 are seconds since epoch, >= 1e11 are ms.
        num = float(value)
        if num > 1e14:
            return num / 1000.0  # microseconds -> ms
        if num < 1e11:
            return num * 1000.0  # seconds -> ms
        return num
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return _parse_timestamp_ms(float(text))
        except ValueError:
            pass
        iso = text[:-1] + "+00:00" if text.endswith("Z") else text
        try:
            return datetime.fromisoformat(iso).timestamp() * 1000.0
        except ValueError:
            return None
    return None


def _stable_args_signature(args: Any) -> tuple[str, str]:
    if args is None:
        return "", ""
    try:
        canonical = json.dumps(args, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    except TypeError:
        canonical = str(args)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
    preview = canonical if len(canonical) <= 120 else canonical[:117] + "..."
    return digest, preview


def _extract_tokens(record: dict[str, Any]) -> tuple[int, int]:
    usage = record.get("usage") if isinstance(record.get("usage"), dict) else {}
    in_tok = (
        record.get("input_tokens")
        or record.get("prompt_tokens")
        or usage.get("input_tokens")
        or usage.get("prompt_tokens")
        or 0
    )
    out_tok = (
        record.get("output_tokens")
        or record.get("completion_tokens")
        or usage.get("output_tokens")
        or usage.get("completion_tokens")
        or 0
    )
    try:
        return int(in_tok), int(out_tok)
    except (TypeError, ValueError):
        return 0, 0


def _extract_latency_ms(record: dict[str, Any]) -> float | None:
    for key in ("latency_ms", "duration_ms", "elapsed_ms", "took_ms"):
        val = record.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
    for key in ("latency_s", "duration_s", "duration", "elapsed"):
        val = record.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val) * 1000.0
    return None


def _extract_error(record: dict[str, Any]) -> tuple[str, str | None]:
    if record.get("is_error") is True or record.get("isError") is True:
        err = record.get("error") or record.get("error_message") or "tool error"
        if isinstance(err, dict):
            return "error", str(err.get("message") or err)
        return "error", str(err)
    status = str(record.get("status") or "").lower()
    if status in {"error", "failed", "failure", "timeout", "exception"}:
        err = record.get("error") or record.get("error_message") or status
        if isinstance(err, dict):
            return "error", str(err.get("message") or err)
        return "error", str(err)
    if "error" in record and record["error"] not in (None, False, ""):
        err = record["error"]
        if isinstance(err, dict):
            return "error", str(err.get("message") or err)
        return "error", str(err)
    return "ok", None


def _iter_raw_records(text: str) -> list[dict[str, Any]]:
    stripped = text.strip()
    if not stripped:
        return []
    # Support a single JSON array or object with "events"/"trace" list.
    if stripped.startswith("["):
        data = json.loads(stripped)
        if isinstance(data, list):
            return [r for r in data if isinstance(r, dict)]
    if stripped.startswith("{") and "\n" not in stripped:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            for key in ("events", "trace", "records"):
                if isinstance(obj.get(key), list):
                    return [r for r in obj[key] if isinstance(r, dict)]
            return [obj]

    records: list[dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        # Handle optional log prefixes before JSON (e.g. "[2026-...] {...}")
        if not line.startswith("{"):
            brace_idx = line.find("{")
            if brace_idx == -1:
                continue
            line = line[brace_idx:]
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            records.append(obj)
    return records


def parse_trace_text(text: str) -> list[TraceEvent]:
    """Parse AI agent JSONL transcripts and/or MCP JSON-RPC 2.0 stdio logs."""
    records = _iter_raw_records(text)
    events: list[TraceEvent] = []
    pending_mcp: dict[str, TraceEvent] = {}
    pending_calls: dict[str, TraceEvent] = {}

    for rec in records:
        ts_ms = _parse_timestamp_ms(
            rec.get("timestamp") or rec.get("ts") or rec.get("time") or rec.get("created_at")
        )
        # Unwrap nested MCP envelope if present (e.g. {"ts": ..., "message": {"jsonrpc": "2.0", ...}})
        payload = rec.get("message") if isinstance(rec.get("message"), dict) and rec["message"].get("jsonrpc") == "2.0" else rec

        # Case 1: MCP JSON-RPC 2.0 stdio log
        if payload.get("jsonrpc") == "2.0":
            req_id = payload.get("id")
            req_key = str(req_id) if req_id is not None else ""
            method = payload.get("method")
            if isinstance(method, str):
                if method == "tools/call":
                    params = payload.get("params") if isinstance(payload.get("params"), dict) else {}
                    tool_name = str(params.get("name") or "unknown_tool")
                    args = params.get("arguments")
                    args_hash, args_preview = _stable_args_signature(args)
                    ev = TraceEvent(
                        index=len(events),
                        call_id=req_key or f"mcp-{len(events)}",
                        tool=tool_name,
                        status="ok",
                        latency_ms=_extract_latency_ms(rec),
                        timestamp_ms=ts_ms,
                        args_hash=args_hash,
                        args_preview=args_preview,
                        source_kind="mcp_stdio",
                    )
                    events.append(ev)
                    if req_key:
                        pending_mcp[req_key] = ev
                elif method in {"resources/read", "prompts/get"}:
                    params = payload.get("params") if isinstance(payload.get("params"), dict) else {}
                    args_hash, args_preview = _stable_args_signature(params)
                    ev = TraceEvent(
                        index=len(events),
                        call_id=req_key or f"mcp-{len(events)}",
                        tool=method,
                        status="ok",
                        latency_ms=_extract_latency_ms(rec),
                        timestamp_ms=ts_ms,
                        args_hash=args_hash,
                        args_preview=args_preview,
                        source_kind="mcp_stdio",
                    )
                    events.append(ev)
                    if req_key:
                        pending_mcp[req_key] = ev
                continue

            # JSON-RPC response matching a previous request
            if req_key and req_key in pending_mcp:
                ev = pending_mcp.pop(req_key)
                if ev.latency_ms is None:
                    resp_lat = _extract_latency_ms(rec)
                    if resp_lat is not None:
                        ev.latency_ms = resp_lat
                    elif ts_ms is not None and ev.timestamp_ms is not None:
                        ev.latency_ms = max(0.0, ts_ms - ev.timestamp_ms)
                if "error" in payload and payload["error"] is not None:
                    ev.status = "error"
                    err_obj = payload["error"]
                    ev.error_message = (
                        str(err_obj.get("message") or err_obj)
                        if isinstance(err_obj, dict)
                        else str(err_obj)
                    )
                else:
                    res = payload.get("result")
                    if isinstance(res, dict) and res.get("isError") is True:
                        ev.status = "error"
                        content = res.get("content")
                        if isinstance(content, list) and content and isinstance(content[0], dict):
                            ev.error_message = str(content[0].get("text") or "MCP tool isError")
                        else:
                            ev.error_message = "MCP tool isError"
                continue

        # Case 2: Agent JSONL transcript tool_result updating a prior tool_call
        rec_type = str(rec.get("type") or rec.get("event") or rec.get("role") or "").lower()
        call_id = str(rec.get("call_id") or rec.get("tool_call_id") or rec.get("id") or "")
        if rec_type in {"tool_result", "tool_response", "tool_output"} and call_id and call_id in pending_calls:
            ev = pending_calls.pop(call_id)
            status, err_msg = _extract_error(rec)
            ev.status = status
            if err_msg:
                ev.error_message = err_msg
            lat = _extract_latency_ms(rec)
            if lat is not None:
                ev.latency_ms = lat
            elif ev.latency_ms is None and ts_ms is not None and ev.timestamp_ms is not None:
                ev.latency_ms = max(0.0, ts_ms - ev.timestamp_ms)
            in_t, out_t = _extract_tokens(rec)
            ev.input_tokens += in_t
            ev.output_tokens += out_t
            continue

        # Case 3: Direct tool call record (single-line or paired start record)
        tool_name = rec.get("tool") or rec.get("tool_name") or rec.get("function")
        if not tool_name and rec_type in {"tool_call", "tool_use", "function_call", "call"}:
            tool_name = rec.get("name")
        if isinstance(tool_name, dict):
            tool_name = tool_name.get("name")
        if not isinstance(tool_name, str) or not tool_name.strip():
            # Also inspect OpenAI/Anthropic-style assistant message with tool_calls array
            tool_calls = rec.get("tool_calls")
            if isinstance(tool_calls, list):
                in_t, out_t = _extract_tokens(rec)
                for idx_tc, tc in enumerate(tool_calls):
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                    tc_name = fn.get("name") or tc.get("tool") or "unknown_tool"
                    tc_args = fn.get("arguments") or tc.get("input") or tc.get("args")
                    args_hash, args_preview = _stable_args_signature(tc_args)
                    tc_id = str(tc.get("id") or f"call-{len(events)}")
                    ev = TraceEvent(
                        index=len(events),
                        call_id=tc_id,
                        tool=str(tc_name),
                        status="ok",
                        latency_ms=_extract_latency_ms(tc) or _extract_latency_ms(rec),
                        timestamp_ms=ts_ms,
                        args_hash=args_hash,
                        args_preview=args_preview,
                        input_tokens=in_t if idx_tc == 0 else 0,
                        output_tokens=out_t if idx_tc == 0 else 0,
                        source_kind="agent_jsonl",
                    )
                    events.append(ev)
                    pending_calls[tc_id] = ev
            continue

        args = rec.get("arguments")
        if args is None:
            args = rec.get("args")
        if args is None:
            args = rec.get("input")
        if args is None:
            args = rec.get("params")
        args_hash, args_preview = _stable_args_signature(args)
        status, err_msg = _extract_error(rec)
        in_t, out_t = _extract_tokens(rec)
        ev = TraceEvent(
            index=len(events),
            call_id=call_id or f"ev-{len(events)}",
            tool=tool_name.strip(),
            status=status,
            error_message=err_msg,
            latency_ms=_extract_latency_ms(rec),
            timestamp_ms=ts_ms,
            args_hash=args_hash,
            args_preview=args_preview,
            input_tokens=in_t,
            output_tokens=out_t,
            source_kind="agent_jsonl",
        )
        events.append(ev)
        if call_id:
            pending_calls[call_id] = ev

    return events


def parse_trace_file(path: str | Path) -> list[TraceEvent]:
    file_path = Path(path)
    return parse_trace_text(file_path.read_text(encoding="utf-8"))


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return round(ordered[low], 2)
    interpolated = ordered[low] + (ordered[high] - ordered[low]) * (rank - low)
    return round(interpolated, 2)


def detect_retry_loops(events: list[TraceEvent], min_repeats: int = 2) -> list[dict[str, Any]]:
    """Detect consecutive repeat loops, error retry streaks, and A-B-A-B oscillations."""
    threshold = max(2, int(min_repeats))
    loops: list[dict[str, Any]] = []
    n = len(events)
    if n < threshold:
        return loops

    # 1. Consecutive identical (tool, args_hash) repeats or same-tool error streaks
    i = 0
    while i < n:
        j = i + 1
        same_args = True
        while j < n and events[j].tool == events[i].tool:
            if events[j].args_hash == events[i].args_hash:
                j += 1
            elif events[j - 1].status == "error" or events[j].status == "error":
                same_args = False
                j += 1
            else:
                break
        count = j - i
        if count >= threshold:
            slice_events = events[i:j]
            err_count = sum(1 for e in slice_events if e.status == "error")
            total_lat = round(sum(e.latency_ms or 0.0 for e in slice_events), 2)
            kind = "error_retry_streak" if err_count > 0 else "consecutive_repeat"
            if same_args or err_count >= threshold - 1:
                loops.append(
                    {
                        "kind": kind,
                        "tools": [events[i].tool],
                        "start_index": i,
                        "end_index": j - 1,
                        "count": count,
                        "error_count": err_count,
                        "total_latency_ms": total_lat,
                        "args_preview": events[i].args_preview,
                    }
                )
        i = j if j > i + 1 else i + 1

    # 2. Alternating A-B-A-B oscillation loops (at least `threshold` full pairs)
    min_osc_len = max(4, threshold * 2)
    i = 0
    while i <= n - min_osc_len:
        a, b = events[i].tool, events[i + 1].tool
        if a != b:
            j = i + 2
            while j < n and events[j].tool == (a if (j - i) % 2 == 0 else b):
                j += 1
            span = j - i
            if span >= min_osc_len:
                slice_events = events[i:j]
                loops.append(
                    {
                        "kind": "oscillation_loop",
                        "tools": [a, b],
                        "start_index": i,
                        "end_index": j - 1,
                        "count": span // 2,
                        "error_count": sum(1 for e in slice_events if e.status == "error"),
                        "total_latency_ms": round(sum(e.latency_ms or 0.0 for e in slice_events), 2),
                        "args_preview": "",
                    }
                )
                i = j
                continue
        i += 1

    return loops


def summarize_trace(events: list[TraceEvent], retry_threshold: int = 2) -> dict[str, Any]:
    """Compute per-tool latency/error statistics and retry loops for a single trace."""
    total_calls = len(events)
    error_calls = sum(1 for e in events if e.status == "error")
    latencies = [e.latency_ms for e in events if e.latency_ms is not None]
    per_tool_events: dict[str, list[TraceEvent]] = defaultdict(list)
    for ev in events:
        per_tool_events[ev.tool].append(ev)

    per_tool: dict[str, dict[str, Any]] = {}
    for tool, tool_evs in sorted(per_tool_events.items()):
        t_lats = [e.latency_ms for e in tool_evs if e.latency_ms is not None]
        t_errs = sum(1 for e in tool_evs if e.status == "error")
        sample_errors = [e.error_message for e in tool_evs if e.error_message][:3]
        per_tool[tool] = {
            "calls": len(tool_evs),
            "errors": t_errs,
            "error_rate": round(t_errs / len(tool_evs), 4) if tool_evs else 0.0,
            "avg_latency_ms": round(statistics.mean(t_lats), 2) if t_lats else None,
            "p50_latency_ms": _percentile(t_lats, 50),
            "p95_latency_ms": _percentile(t_lats, 95),
            "max_latency_ms": round(max(t_lats), 2) if t_lats else None,
            "sample_errors": sample_errors,
        }

    retry_loops = detect_retry_loops(events, min_repeats=retry_threshold)
    return {
        "total_calls": total_calls,
        "error_calls": error_calls,
        "error_rate": round(error_calls / total_calls, 4) if total_calls else 0.0,
        "total_latency_ms": round(sum(latencies), 2) if latencies else 0.0,
        "avg_latency_ms": round(statistics.mean(latencies), 2) if latencies else None,
        "p95_latency_ms": _percentile(latencies, 95),
        "input_tokens": sum(e.input_tokens for e in events),
        "output_tokens": sum(e.output_tokens for e in events),
        "unique_tools": len(per_tool),
        "retry_loop_count": len(retry_loops),
        "retry_loops": retry_loops,
        "per_tool": per_tool,
    }


def diff_traces(
    baseline: list[TraceEvent],
    candidate: list[TraceEvent],
    latency_ratio_threshold: float = 1.5,
    latency_delta_ms_threshold: float = 100.0,
    retry_threshold: int = 2,
) -> dict[str, Any]:
    """Diff baseline vs candidate traces to pinpoint regressions, retry loops, and latency spikes."""
    base_summary = summarize_trace(baseline, retry_threshold=retry_threshold)
    cand_summary = summarize_trace(candidate, retry_threshold=retry_threshold)

    all_tools = sorted(set(base_summary["per_tool"]) | set(cand_summary["per_tool"]))
    error_regressions: list[dict[str, Any]] = []
    latency_spikes: list[dict[str, Any]] = []
    call_count_anomalies: list[dict[str, Any]] = []

    for tool in all_tools:
        b = base_summary["per_tool"].get(tool)
        c = cand_summary["per_tool"].get(tool)
        b_calls = b["calls"] if b else 0
        c_calls = c["calls"] if c else 0
        b_errs = b["errors"] if b else 0
        c_errs = c["errors"] if c else 0
        b_err_rate = b["error_rate"] if b else 0.0
        c_err_rate = c["error_rate"] if c else 0.0

        if c_errs > b_errs or (c_errs > 0 and c_err_rate > b_err_rate):
            error_regressions.append(
                {
                    "tool": tool,
                    "baseline_errors": b_errs,
                    "candidate_errors": c_errs,
                    "baseline_error_rate": b_err_rate,
                    "candidate_error_rate": c_err_rate,
                    "sample_errors": c["sample_errors"] if c else [],
                }
            )

        b_p95 = b["p95_latency_ms"] if b else None
        c_p95 = c["p95_latency_ms"] if c else None
        if b_p95 is not None and c_p95 is not None:
            delta = round(c_p95 - b_p95, 2)
            ratio = round(c_p95 / b_p95, 2) if b_p95 > 0 else (float("inf") if c_p95 > 0 else 1.0)
            if delta >= latency_delta_ms_threshold and ratio >= latency_ratio_threshold:
                latency_spikes.append(
                    {
                        "tool": tool,
                        "baseline_p95_ms": b_p95,
                        "candidate_p95_ms": c_p95,
                        "delta_ms": delta,
                        "ratio": ratio,
                    }
                )
        elif b_p95 is None and c_p95 is not None and c_p95 >= max(latency_delta_ms_threshold * 5, 500.0):
            latency_spikes.append(
                {
                    "tool": tool,
                    "baseline_p95_ms": None,
                    "candidate_p95_ms": c_p95,
                    "delta_ms": c_p95,
                    "ratio": None,
                }
            )

        if b_calls > 0 and c_calls >= max(b_calls + 2, int(math.ceil(b_calls * 2.0))):
            call_count_anomalies.append(
                {
                    "tool": tool,
                    "baseline_calls": b_calls,
                    "candidate_calls": c_calls,
                    "delta_calls": c_calls - b_calls,
                }
            )

    # Retry loop regressions: candidate loops not present (or more severe) in baseline
    base_loop_max: dict[tuple[str, tuple[str, ...]], int] = {}
    for lp in base_summary["retry_loops"]:
        key = (lp["kind"], tuple(lp["tools"]))
        base_loop_max[key] = max(base_loop_max.get(key, 0), lp["count"])

    retry_loop_regressions: list[dict[str, Any]] = []
    for lp in cand_summary["retry_loops"]:
        key = (lp["kind"], tuple(lp["tools"]))
        if lp["count"] > base_loop_max.get(key, 0):
            retry_loop_regressions.append(
                {
                    **lp,
                    "baseline_max_count": base_loop_max.get(key, 0),
                }
            )

    # Sequence diff of tool invocations
    base_seq = [e.tool for e in baseline]
    cand_seq = [e.tool for e in candidate]
    matcher = difflib.SequenceMatcher(a=base_seq, b=cand_seq)
    sequence_changes: list[dict[str, Any]] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        sequence_changes.append(
            {
                "op": tag,
                "baseline_range": [i1, i2],
                "candidate_range": [j1, j2],
                "baseline_tools": base_seq[i1:i2],
                "candidate_tools": cand_seq[j1:j2],
            }
        )

    has_regression = bool(error_regressions or latency_spikes or retry_loop_regressions)
    has_warning = bool(call_count_anomalies or (sequence_changes and matcher.ratio() < 0.7))
    verdict = "regression" if has_regression else ("warning" if has_warning else "pass")

    highlights: list[str] = []
    for er in error_regressions:
        highlights.append(
            f"[ERROR REGRESSION] {er['tool']}: errors {er['baseline_errors']} -> {er['candidate_errors']} "
            f"(rate {er['baseline_error_rate']:.1%} -> {er['candidate_error_rate']:.1%})"
        )
    for ls in latency_spikes:
        ratio_str = f"{ls['ratio']}x" if ls["ratio"] is not None else "new"
        highlights.append(
            f"[LATENCY SPIKE] {ls['tool']}: p95 {ls['baseline_p95_ms']}ms -> {ls['candidate_p95_ms']}ms "
            f"(+{ls['delta_ms']}ms, {ratio_str})"
        )
    for rl in retry_loop_regressions:
        highlights.append(
            f"[RETRY LOOP] {' <-> '.join(rl['tools'])} ({rl['kind']}): "
            f"x{rl['count']} at idx {rl['start_index']}..{rl['end_index']} (errors={rl['error_count']})"
        )
    for ca in call_count_anomalies:
        highlights.append(
            f"[CALL INFLATION] {ca['tool']}: calls {ca['baseline_calls']} -> {ca['candidate_calls']} "
            f"(+{ca['delta_calls']})"
        )
    if not highlights:
        highlights.append("No tool-call regressions, retry loops, or latency spikes detected.")

    return {
        "verdict": verdict,
        "highlights": highlights,
        "deltas": {
            "total_calls": cand_summary["total_calls"] - base_summary["total_calls"],
            "error_calls": cand_summary["error_calls"] - base_summary["error_calls"],
            "error_rate": round(cand_summary["error_rate"] - base_summary["error_rate"], 4),
            "total_latency_ms": round(
                cand_summary["total_latency_ms"] - base_summary["total_latency_ms"], 2
            ),
            "input_tokens": cand_summary["input_tokens"] - base_summary["input_tokens"],
            "output_tokens": cand_summary["output_tokens"] - base_summary["output_tokens"],
            "sequence_similarity": round(matcher.ratio(), 4),
        },
        "regressions": {
            "error_regressions": error_regressions,
            "latency_spikes": latency_spikes,
            "retry_loop_regressions": retry_loop_regressions,
            "call_count_anomalies": call_count_anomalies,
        },
        "sequence_changes": sequence_changes,
        "baseline_summary": base_summary,
        "candidate_summary": cand_summary,
    }


def format_diff_markdown(report: dict[str, Any]) -> str:
    d = report["deltas"]
    lines = [
        f"# Agent Trace Diff Report — Verdict: `{report['verdict'].upper()}`",
        "",
        "## Highlights",
        *[f"- {item}" for item in report["highlights"]],
        "",
        "## Overview Deltas",
        f"- Calls: `{report['baseline_summary']['total_calls']}` -> `{report['candidate_summary']['total_calls']}` ({d['total_calls']:+d})",
        f"- Errors: `{report['baseline_summary']['error_calls']}` -> `{report['candidate_summary']['error_calls']}` ({d['error_calls']:+d})",
        f"- Total Latency: `{report['baseline_summary']['total_latency_ms']} ms` -> `{report['candidate_summary']['total_latency_ms']} ms` ({d['total_latency_ms']:+.2f} ms)",
        f"- Sequence Similarity: `{d['sequence_similarity']:.1%}`",
    ]
    if report["sequence_changes"]:
        lines.extend(["", "## Tool Sequence Changes"])
        for ch in report["sequence_changes"][:15]:
            lines.append(
                f"- `{ch['op']}`: baseline `{ch['baseline_tools']}` -> candidate `{ch['candidate_tools']}`"
            )
    return "\n".join(lines)


def format_summary_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Agent Trace Analysis",
        "",
        f"- Total Calls: `{summary['total_calls']}`",
        f"- Errors: `{summary['error_calls']}` (`{summary['error_rate']:.1%}`)",
        f"- Total Latency: `{summary['total_latency_ms']} ms` (p95: `{summary['p95_latency_ms']} ms`)",
        f"- Retry Loops Detected: `{summary['retry_loop_count']}`",
    ]
    if summary["per_tool"]:
        lines.extend(["", "## Per-Tool Breakdown"])
        for tool, stats in summary["per_tool"].items():
            lines.append(
                f"- `{tool}`: calls={stats['calls']}, errors={stats['errors']}, "
                f"p50={stats['p50_latency_ms']}ms, p95={stats['p95_latency_ms']}ms"
            )
    if summary["retry_loops"]:
        lines.extend(["", "## Retry Loops"])
        for lp in summary["retry_loops"]:
            lines.append(
                f"- `{lp['kind']}` on `{' <-> '.join(lp['tools'])}`: "
                f"x{lp['count']} (idx {lp['start_index']}..{lp['end_index']}, errors={lp['error_count']})"
            )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# JSON-RPC 2.0 MCP Server (stdio)
# ---------------------------------------------------------------------------

MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "diff_agent_traces",
        "description": (
            "Diff a baseline and candidate AI agent JSONL transcript or MCP stdio log "
            "to pinpoint tool-call error regressions, retry loops, latency spikes, and sequence drift."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "baseline_path": {"type": "string", "description": "Path to baseline JSONL/MCP log file."},
                "candidate_path": {"type": "string", "description": "Path to candidate JSONL/MCP log file."},
                "baseline_content": {"type": "string", "description": "Raw inline baseline JSONL/MCP log text."},
                "candidate_content": {"type": "string", "description": "Raw inline candidate JSONL/MCP log text."},
                "latency_ratio_threshold": {
                    "type": "number",
                    "default": 1.5,
                    "description": "Minimum candidate/baseline p95 ratio to flag a latency spike.",
                },
                "latency_delta_ms_threshold": {
                    "type": "number",
                    "default": 100.0,
                    "description": "Minimum p95 delta in milliseconds to flag a latency spike.",
                },
                "retry_threshold": {
                    "type": "integer",
                    "default": 2,
                    "description": "Minimum repeated calls to classify as a retry loop.",
                },
                "output_format": {
                    "type": "string",
                    "enum": ["json", "markdown"],
                    "default": "json",
                },
            },
        },
    },
    {
        "name": "analyze_agent_trace",
        "description": (
            "Analyze a single AI agent JSONL transcript or MCP stdio log for per-tool latency "
            "(avg/p50/p95/max), error rates, token usage, and retry loops."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "trace_path": {"type": "string", "description": "Path to JSONL/MCP log file."},
                "trace_content": {"type": "string", "description": "Raw inline JSONL/MCP log text."},
                "retry_threshold": {"type": "integer", "default": 2},
                "output_format": {"type": "string", "enum": ["json", "markdown"], "default": "json"},
            },
        },
    },
    {
        "name": "detect_retry_loops",
        "description": (
            "Pinpoint consecutive identical tool repeats, error retry streaks, and A-B-A-B "
            "oscillation loops in an AI agent JSONL transcript or MCP stdio log."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "trace_path": {"type": "string", "description": "Path to JSONL/MCP log file."},
                "trace_content": {"type": "string", "description": "Raw inline JSONL/MCP log text."},
                "min_repeats": {"type": "integer", "default": 2},
            },
        },
    },
]


def _load_events_from_args(args: dict[str, Any], path_key: str, content_key: str) -> list[TraceEvent]:
    if args.get(content_key) is not None:
        if not isinstance(args[content_key], str):
            raise ValueError(f"'{content_key}' must be a string.")
        return parse_trace_text(args[content_key])
    if args.get(path_key):
        return parse_trace_file(str(args[path_key]))
    raise ValueError(f"Provide either '{path_key}' or '{content_key}'.")


class MCPServer:
    """Zero-dependency JSON-RPC 2.0 MCP server handler."""

    def handle_request(self, message: dict[str, Any]) -> dict[str, Any] | None:
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return self._error(None, -32600, "Invalid Request: expected JSON-RPC 2.0 object.")

        req_id = message.get("id")
        method = message.get("method")
        params = message.get("params") if isinstance(message.get("params"), dict) else {}

        # Notifications have no id and must not receive a response.
        if req_id is None:
            return None

        if method == "initialize":
            return self._result(
                req_id,
                {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                },
            )
        if method == "ping":
            return self._result(req_id, {})
        if method == "tools/list":
            return self._result(req_id, {"tools": MCP_TOOLS})
        if method == "tools/call":
            return self._handle_tool_call(req_id, params)

        return self._error(req_id, -32601, f"Method not found: {method}")

    def _handle_tool_call(self, req_id: Any, params: dict[str, Any]) -> dict[str, Any]:
        tool_name = params.get("name")
        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        if not isinstance(tool_name, str) or not isinstance(arguments, dict):
            return self._error(req_id, -32602, "Invalid params: expected 'name' (str) and 'arguments' (object).")

        try:
            if tool_name == "diff_agent_traces":
                base_ev = _load_events_from_args(arguments, "baseline_path", "baseline_content")
                cand_ev = _load_events_from_args(arguments, "candidate_path", "candidate_content")
                report = diff_traces(
                    base_ev,
                    cand_ev,
                    latency_ratio_threshold=float(arguments.get("latency_ratio_threshold", 1.5)),
                    latency_delta_ms_threshold=float(arguments.get("latency_delta_ms_threshold", 100.0)),
                    retry_threshold=int(arguments.get("retry_threshold", 2)),
                )
                fmt = str(arguments.get("output_format", "json")).lower()
                text = format_diff_markdown(report) if fmt == "markdown" else json.dumps(report, ensure_ascii=False, indent=2)
                return self._tool_ok(req_id, text, report)

            if tool_name == "analyze_agent_trace":
                events = _load_events_from_args(arguments, "trace_path", "trace_content")
                summary = summarize_trace(events, retry_threshold=int(arguments.get("retry_threshold", 2)))
                fmt = str(arguments.get("output_format", "json")).lower()
                text = format_summary_markdown(summary) if fmt == "markdown" else json.dumps(summary, ensure_ascii=False, indent=2)
                return self._tool_ok(req_id, text, summary)

            if tool_name == "detect_retry_loops":
                events = _load_events_from_args(arguments, "trace_path", "trace_content")
                loops = detect_retry_loops(events, min_repeats=int(arguments.get("min_repeats", 2)))
                payload = {"total_events": len(events), "retry_loop_count": len(loops), "retry_loops": loops}
                return self._tool_ok(req_id, json.dumps(payload, ensure_ascii=False, indent=2), payload)

            return self._error(req_id, -32601, f"Unknown tool: {tool_name}")
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            return self._result(
                req_id,
                {
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                    "isError": True,
                },
            )

    @staticmethod
    def _tool_ok(req_id: Any, text: str, structured: dict[str, Any]) -> dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [{"type": "text", "text": text}],
                "structuredContent": structured,
                "isError": False,
            },
        }

    @staticmethod
    def _result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    @staticmethod
    def _error(req_id: Any, code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def _write_framed(out: BinaryIO, payload: dict[str, Any], use_content_length: bool) -> None:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    if use_content_length:
        header = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
        out.write(header + body)
    else:
        out.write(body + b"\n")
    out.flush()


def serve_stdio(
    in_stream: BinaryIO | None = None,
    out_stream: BinaryIO | None = None,
) -> int:
    """Run the JSON-RPC 2.0 MCP server over stdio (supports both NDJSON and Content-Length framing)."""
    reader = in_stream or sys.stdin.buffer
    writer = out_stream or sys.stdout.buffer
    server = MCPServer()

    while True:
        line = reader.readline()
        if not line:
            break
        stripped = line.strip()
        if not stripped:
            continue

        use_content_length = False
        raw_body: bytes
        if stripped.lower().startswith(b"content-length:"):
            use_content_length = True
            try:
                length = int(stripped.split(b":", 1)[1].strip())
            except ValueError:
                _write_framed(writer, server._error(None, -32700, "Invalid Content-Length header."), True)
                continue
            # Consume remaining headers until blank line
            while True:
                hdr = reader.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            raw_body = reader.read(length)
        else:
            raw_body = stripped

        try:
            message = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            _write_framed(writer, server._error(None, -32700, f"Parse error: {exc}"), use_content_length)
            continue

        response = server.handle_request(message)
        if response is not None:
            _write_framed(writer, response, use_content_length)

    return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mcp-agent-trace-diff",
        description=(
            "Zero-dependency CLI & stdio MCP server for diffing AI agent JSONL transcripts "
            "and MCP stdio logs to pinpoint tool-call regressions, retry loops, and latency spikes."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {SERVER_VERSION}")
    sub = parser.add_subparsers(dest="command")

    p_diff = sub.add_parser("diff", help="Diff baseline and candidate trace files.")
    p_diff.add_argument("baseline", help="Path to baseline JSONL/MCP log file.")
    p_diff.add_argument("candidate", help="Path to candidate JSONL/MCP log file.")
    p_diff.add_argument("--format", choices=("json", "markdown"), default="markdown")
    p_diff.add_argument("--latency-ratio", type=float, default=1.5)
    p_diff.add_argument("--latency-delta-ms", type=float, default=100.0)
    p_diff.add_argument("--retry-threshold", type=int, default=2)
    p_diff.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit with code 2 if verdict is 'regression'.",
    )

    p_analyze = sub.add_parser("analyze", help="Analyze a single trace file.")
    p_analyze.add_argument("trace", help="Path to JSONL/MCP log file.")
    p_analyze.add_argument("--format", choices=("json", "markdown"), default="markdown")
    p_analyze.add_argument("--retry-threshold", type=int, default=2)

    sub.add_parser("mcp", help="Run as a JSON-RPC 2.0 MCP server over stdio.")
    return parser


def main(argv: list[str] | None = None, stdout: TextIO | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    out = stdout or sys.stdout

    if args.command == "mcp":
        return serve_stdio()

    if args.command == "diff":
        base_events = parse_trace_file(args.baseline)
        cand_events = parse_trace_file(args.candidate)
        report = diff_traces(
            base_events,
            cand_events,
            latency_ratio_threshold=args.latency_ratio,
            latency_delta_ms_threshold=args.latency_delta_ms,
            retry_threshold=args.retry_threshold,
        )
        if args.format == "json":
            out.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        else:
            out.write(format_diff_markdown(report) + "\n")
        if args.fail_on_regression and report["verdict"] == "regression":
            return 2
        return 0

    if args.command == "analyze":
        events = parse_trace_file(args.trace)
        summary = summarize_trace(events, retry_threshold=args.retry_threshold)
        if args.format == "json":
            out.write(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
        else:
            out.write(format_summary_markdown(summary) + "\n")
        return 0

    parser.print_help(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
