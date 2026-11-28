"""Stage 12: Aggregate privacy-conscious operational LangGraph JSONL traces.

Usage:
    python eval/summary.py eval/stage12_live_smoke.jsonl eval/stage12_routes_smoke.jsonl

This script aggregates recorded runs; it never calls an LLM or a network API.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


def percentile(values: list[float], percent: float) -> float | None:
    """Return the linearly interpolated percentile (inclusive endpoints)."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percent / 100
    lower = math.floor(position)
    upper = math.ceil(position)
    weight = position - lower
    return round(ordered[lower] * (1 - weight) + ordered[upper] * weight, 4)


def valid_number(value: object) -> bool:
    """Exclude missing values, booleans, infinities, and NaNs."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def load_traces(paths: list[Path]) -> list[dict]:
    """Read each JSONL record and reject malformed input explicitly."""
    records = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Trace file not found: {path}")
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON at {path}:{line_number}: {exc.msg}"
                    ) from exc
                if not isinstance(record, dict):
                    raise ValueError(
                        f"Expected a JSON object at {path}:{line_number}"
                    )
                records.append(record)
    if not records:
        raise ValueError("No non-empty trace records found")
    return records


def summarize(records: list[dict]) -> dict:
    """Aggregate only non-sensitive operational metadata."""
    statuses = Counter(str(r.get("status") or "unknown") for r in records)
    routes = Counter(str(r.get("route") or "unknown") for r in records)
    tool_counts: Counter = Counter()
    node_counts: Counter = Counter()
    event_counts: Counter = Counter()
    retrieval_count = 0

    # Stage 12: Aggregate observed node timing spans. Older traces
    # without node_timings remain valid and are excluded from timings.
    node_durations: dict[str, list[float]] = defaultdict(list)
    node_error_spans: Counter = Counter()
    observed_spans: list[dict] = []
    runs_with_node_timings = 0

    for record in records:
        timings = record.get("node_timings")
        valid_spans_in_run = 0
        if isinstance(timings, list):
            for span in timings:
                if not isinstance(span, dict):
                    continue
                name = span.get("node")
                duration = span.get("duration_ms")
                status = span.get("status")
                if (
                    not isinstance(name, str)
                    or not name.strip()
                    or not valid_number(duration)
                    or duration < 0
                    or status not in {"completed", "error"}
                ):
                    continue
                valid_spans_in_run += 1
                value = float(duration)
                observed_spans.append({
                    "run_id": record.get("run_id"),
                    "node": name,
                    "duration_ms": round(value, 2),
                    "status": status,
                })
                if status == "completed":
                    node_durations[name].append(value)
                else:
                    node_error_spans[name] += 1
        if valid_spans_in_run:
            runs_with_node_timings += 1

        for tool in record.get("tool_calls") or []:
            # Older streaming traces can contain empty partial tool names.
            # Keep valid names without rewriting historical trace evidence.
            if isinstance(tool, str) and tool.strip():
                tool_counts[tool.strip()] += 1
        for node in record.get("nodes") or []:
            if isinstance(node, str):
                node_counts[node] += 1
        for event in record.get("events") or []:
            if isinstance(event, dict) and isinstance(event.get("event"), str):
                event_counts[event["event"]] += 1
                if (
                    event["event"] == "retrieval"
                    and valid_number(event.get("n_docs"))
                    and event["n_docs"] >= 0
                ):
                    retrieval_count += int(event["n_docs"])

    completed = [r for r in records if r.get("status") == "completed"]
    completed_latencies = [
        float(r["latency_s"])
        for r in completed
        if valid_number(r.get("latency_s")) and r["latency_s"] >= 0
    ]
    priced = [
        r for r in records
        if valid_number(r.get("estimated_llm_cost_usd"))
        and r["estimated_llm_cost_usd"] >= 0
    ]
    observed_usage = sum(
        r.get("usage_metadata_observed") is True for r in records
    )
    in_tokens = sum(
        r["tokens_in_observed"] for r in records
        if valid_number(r.get("tokens_in_observed"))
    )
    out_tokens = sum(
        r["tokens_out_observed"] for r in records
        if valid_number(r.get("tokens_out_observed"))
    )
    latency_ranked = sorted(
        (r for r in completed if valid_number(r.get("latency_s"))),
        key=lambda r: r["latency_s"],
        reverse=True,
    )[:3]
    cost_ranked = sorted(
        priced, key=lambda r: r["estimated_llm_cost_usd"], reverse=True
    )[:3]

    node_duration_summary = {
        name: {
            "completed_spans": len(values),
            "mean_ms": round(mean(values), 2),
            "p50_ms": percentile(values, 50),
            "p95_ms": percentile(values, 95),
            "max_ms": round(max(values), 2),
            "error_spans": node_error_spans.get(name, 0),
        }
        for name, values in sorted(
            node_durations.items(),
            key=lambda pair: max(pair[1]),
            reverse=True,
        )
    }
    # Error-only node names are retained even without successful spans.
    for name, count in node_error_spans.items():
        if name not in node_duration_summary:
            node_duration_summary[name] = {
                "completed_spans": 0,
                "mean_ms": None,
                "p50_ms": None,
                "p95_ms": None,
                "max_ms": None,
                "error_spans": count,
            }

    return {
        "total_runs": len(records),
        "statuses": dict(sorted(statuses.items())),
        "completed_rate": round(statuses["completed"] / len(records), 4),
        "error_rate": round(statuses["error"] / len(records), 4),
        "interrupted_runs_not_counted_as_errors": statuses["interrupted"],
        "latency_completed_seconds": {
            "sample_size": len(completed_latencies),
            "p50": percentile(completed_latencies, 50),
            "p95": percentile(completed_latencies, 95),
            "mean": round(mean(completed_latencies), 4)
            if completed_latencies else None,
        },
        "estimated_llm_cost_usd": {
            "priced_runs": len(priced),
            "total_observed": round(sum(r["estimated_llm_cost_usd"] for r in priced), 8),
            "mean_among_priced_runs": round(
                mean(r["estimated_llm_cost_usd"] for r in priced), 8
            ) if priced else None,
            "excludes": "embeddings, indexing, infrastructure, and unobserved usage",
        },
        "usage_metadata_observed_runs": observed_usage,
        "input_tokens_observed_total": in_tokens,
        "output_tokens_observed_total": out_tokens,
        "route_distribution": dict(sorted(routes.items())),
        "top_tools_observed": dict(tool_counts.most_common(10)),
        "most_common_nodes": dict(node_counts.most_common(10)),
        "node_timing": {
            "runs_with_timings": runs_with_node_timings,
            "runs_without_timings": len(records) - runs_with_node_timings,
            "total_timed_spans": len(observed_spans),
            "completed_timed_spans": sum(
                span["status"] == "completed" for span in observed_spans
            ),
            "slowest_observed_spans": sorted(
                observed_spans,
                key=lambda span: span["duration_ms"],
                reverse=True,
            )[:5],
            "duration_by_node_ms": node_duration_summary,
        },
        "custom_event_counts": dict(sorted(event_counts.items())),
        "retrieval_documents_observed_total": retrieval_count,
        "slowest_completed_runs": [
            {"run_id": r.get("run_id"), "latency_s": r["latency_s"]}
            for r in latency_ranked
        ],
        "most_expensive_observed_runs": [
            {
                "run_id": r.get("run_id"),
                "estimated_llm_cost_usd": r["estimated_llm_cost_usd"],
            }
            for r in cost_ranked
        ],
        "measurement_notes": [
            "A completed run is not proof that the answer is correct.",
            "p50 and p95 describe completed runs with measured total latency only.",
            "p95 is linearly interpolated and unstable for small samples.",
            "Zero tool calls may be expected for workflow nodes that access data directly.",
            "Node occurrence counts are NOT node execution durations.",
            "Node timings are callback spans, not exclusive CPU time.",
            "Nested parent graph durations include their child nodes; never sum overlapping spans.",
            "Node names may be repeated in different subgraphs and are grouped by name in this report.",
            "Traces created before timing instrumentation may have no node_timings; see timing coverage.",
            "Estimated LLM cost is partial if model usage was not observed.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths", type=Path, nargs="*",
        default=[
            Path("eval/stage12_live_smoke.jsonl"),
            Path("eval/stage12_routes_smoke.jsonl"),
        ],
        help="One or more JSONL trace files",
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path("eval/stage12_monitoring_summary.json"),
    )
    args = parser.parse_args()
    summary = summarize(load_traces(args.paths))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print("=== STAGE 12 MONITORING SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
