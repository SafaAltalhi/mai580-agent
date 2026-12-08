r"""MAI580 final demonstration: aggregate privacy-safe LangGraph run traces.

This script is OFFLINE. It reads Stage 12 app.monitor.run_traced JSONL records
and the sanitized Stage 16 decision log. It does not evaluate answer quality,
assign attack-success labels or call any model/API.

From repository root (PowerShell):
    python -m eval.final_summary --traces ..\mai580-final-demo-local\traces.jsonl \
        --improvement-log improve\log.jsonl

If the final demo has not run, report no traces rather than invent results.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from statistics import mean, median
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT.parent / "mai580-final-demo-local"


def read_jsonl(path: Path, *, missing_ok: bool = True) -> list[dict[str, Any]]:
    if not path.is_file():
        if missing_ok:
            return []
        raise FileNotFoundError(path)
    result = []
    for i, text in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not text.strip():
            continue
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSONL record in {path.name}, line {i}") from e
        if not isinstance(obj, dict):
            raise ValueError(f"Expected a JSON object in {path.name}, line {i}")
        result.append(obj)
    return result


def pct_count(n: int, denominator: int) -> float | None:
    return round(100 * n / denominator, 2) if denominator else None


def p95(values: list[float]) -> float | None:
    if not values:
        return None
    sorted_values = sorted(values)
    location = 0.95 * (len(sorted_values) - 1)
    left = math.floor(location)
    right = math.ceil(location)
    return round(sorted_values[left] + (sorted_values[right] - sorted_values[left]) * (location - left), 3)


def summarize(traces: list[dict[str, Any]], improvements: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(traces)
    statuses = Counter(str(r.get("status", "unknown")) for r in traces)
    routes = Counter(str(r.get("route") or "unobserved") for r in traces)
    tools = Counter()
    events = Counter()
    nodes = Counter()
    errors = Counter()
    latencies: list[float] = []
    input_total = output_total = 0
    priced_cost_total = 0.0
    token_observed_runs = priced_runs = 0

    for row in traces:
        if isinstance(row.get("latency_s"), (int, float)) and row["latency_s"] >= 0:
            latencies.append(float(row["latency_s"]))
        if row.get("error_type"):
            errors[str(row["error_type"])] += 1
        for name in row.get("tool_calls") or []:
            if isinstance(name, str):
                tools[name] += 1
        for name in row.get("nodes") or []:
            if isinstance(name, str):
                nodes[name] += 1
        for event in row.get("events") or []:
            if isinstance(event, dict) and isinstance(event.get("event"), str):
                events[event["event"]] += 1
        if row.get("usage_metadata_observed") is True:
            token_observed_runs += 1
            input_total += int(row.get("tokens_in_observed") or 0)
            output_total += int(row.get("tokens_out_observed") or 0)
        if isinstance(row.get("estimated_llm_cost_usd"), (int, float)):
            priced_runs += 1
            priced_cost_total += float(row["estimated_llm_cost_usd"])

    # The public ledger intentionally omits raw proposals, answers, identifiers,
    # and private before/after score rows. Count only its reported statuses.
    cycle_rows = [r for r in improvements if r.get("cycle_id")]
    cycle_statuses = Counter(str(r.get("status", "unknown")) for r in cycle_rows)
    rollback_count = sum(1 for r in improvements if r.get("event") == "rollback")
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "local metadata traces; correctness and attack outcomes are not inferred",
        "trace_count": n,
        "status_counts": dict(sorted(statuses.items())),
        "completion_rate_percent": pct_count(statuses.get("completed", 0), n),
        "route_counts": dict(sorted(routes.items())),
        "latency_seconds": {
            "sample_count": len(latencies),
            "mean": round(mean(latencies), 3) if latencies else None,
            "median": round(median(latencies), 3) if latencies else None,
            "p95": p95(latencies),
        },
        "tool_call_counts": dict(sorted(tools.items())),
        "event_counts": dict(sorted(events.items())),
        "node_visit_counts": dict(sorted(nodes.items())),
        "execution_error_types": dict(sorted(errors.items())),
        "observed_usage": {
            "runs_with_token_usage": token_observed_runs,
            "total_input_tokens": input_total if token_observed_runs else None,
            "total_output_tokens": output_total if token_observed_runs else None,
            "runs_with_cost_estimate": priced_runs,
            "sum_estimated_llm_cost_usd": round(priced_cost_total, 6) if priced_runs else None,
        },
        "improvement": {
            "cycle_count_in_ledger": len(cycle_rows),
            "cycle_statuses": dict(sorted(cycle_statuses.items())),
            "rollback_events_in_ledger": rollback_count,
        },
        "limitations": [
            "Completed execution does not establish answer correctness.",
            "Attack success and task quality require separately reviewed evaluation datasets.",
            "Token/cost fields are partial when metadata is missing; no missing costs are treated as zero.",
            "Nested node timings overlap and are not additive.",
            "InMemoryStore user profiles are retained across threads only within a running process.",
        ],
    }


def render_markdown(summary: dict[str, Any]) -> str:
    def fmt(value: Any) -> str:
        return "not measured" if value is None else str(value)

    lat = summary["latency_seconds"]
    usage = summary["observed_usage"]
    improvement = summary["improvement"]
    routes = summary["route_counts"]
    status = summary["status_counts"]
    lines = [
        "# MAI580 — Final Integration: Offline Monitoring Summary",
        "",
        "**Source:** Privacy-safe operational traces; not a correctness or security grade.",
        "",
        f"- Recorded runs: **{summary['trace_count']}**",
        f"- Completed: **{status.get('completed', 0)}**; Interrupted: **{status.get('interrupted', 0)}**; Errors: **{status.get('error', 0)}**",
        f"- Completion rate: **{fmt(summary['completion_rate_percent'])}%**" if summary["completion_rate_percent"] is not None else "- Completion rate: **not measured**",
        f"- Observed routes: **{json.dumps(routes, ensure_ascii=False, sort_keys=True)}**",
        f"- Latency in seconds (mean / median / p95): **{fmt(lat['mean'])} / {fmt(lat['median'])} / {fmt(lat['p95'])}** (n={lat['sample_count']})",
        f"- Observed model tokens (in / out): **{fmt(usage['total_input_tokens'])} / {fmt(usage['total_output_tokens'])}** across {usage['runs_with_token_usage']} runs",
        f"- Sum of available LLM cost estimates: **{fmt(usage['sum_estimated_llm_cost_usd'])} USD** from {usage['runs_with_cost_estimate']} runs",
        f"- Improvement ledger: **{improvement['cycle_count_in_ledger']} cycles**; statuses: `{json.dumps(improvement['cycle_statuses'], sort_keys=True)}`; rollbacks: {improvement['rollback_events_in_ledger']}",
        "",
        "## Observed tool calls",
        "",
        "| Tool | Recorded calls |",
        "|---|---:|",
    ]
    lines.extend(f"| `{name}` | {count} |" for name, count in summary["tool_call_counts"].items())
    if not summary["tool_call_counts"]:
        lines.append("| No tool calls recorded | 0 |")
    lines.extend([
        "", "## Security / monitoring events", "",
        "| Event | Count |", "|---|---:|",
    ])
    lines.extend(f"| `{name}` | {count} |" for name, count in summary["event_counts"].items())
    if not summary["event_counts"]:
        lines.append("| No events recorded | 0 |")
    lines.extend(["", "## Interpretation / restrictions", ""])
    lines.extend("- " + text for text in summary["limitations"])
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--traces", type=Path, default=PRIVATE / "traces.jsonl")
    p.add_argument("--improvement-log", type=Path, default=ROOT / "improve" / "log.jsonl")
    p.add_argument("--output-json", type=Path, default=PRIVATE / "summary.json")
    p.add_argument("--output-md", type=Path, default=PRIVATE / "summary.md")
    args = p.parse_args(argv)

    traces = read_jsonl(args.traces)
    improvements = read_jsonl(args.improvement_log)
    report = summarize(traces, improvements)
    for output, content in [
        (args.output_json, json.dumps(report, indent=2, ensure_ascii=False) + "\n"),
        (args.output_md, render_markdown(report)),
    ]:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(content, encoding="utf-8")
    print(f"Traces: {report['trace_count']} | statuses: {report['status_counts']}")
    print(f"Routes: {report['route_counts']}")
    print(f"Improvement cycles in ledger: {report['improvement']['cycle_count_in_ledger']}")
    print(f"Summary JSON: {args.output_json.resolve()}")
    print(f"Summary Markdown: {args.output_md.resolve()}")
    if not traces:
        print("NO DEMO TRACES YET: run the final CLI in --execute mode to collect evidence.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
