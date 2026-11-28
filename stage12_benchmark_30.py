"""Stage 12: Monitor 30 fixed AI research requests with Stage 11 integration.

The trace file contains only operational data. Answer text is stored in a
separate LOCAL-ONLY review file so failures can be audited without reruns.

Examples:
    python stage12_benchmark_30.py --dry-run --ids S01 P03 C02
    python stage12_benchmark_30.py --ids S01 P03 C02
    python stage12_benchmark_30.py --limit 30
"""

import argparse
import json
import uuid
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BENCHMARK = ROOT / "eval" / "stage10_benchmark_30.json"
TRACES = ROOT / "eval" / "traces.jsonl"
MANIFEST = ROOT / "eval" / "stage12_benchmark_manifest.jsonl"
ANSWERS = ROOT / "eval" / "stage12_benchmark_answers_local.jsonl"


def append_jsonl(path: Path, payload: dict) -> None:
    """Append and flush one complete JSONL record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        handle.flush()


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def load_cases() -> list[dict]:
    raw = json.loads(BENCHMARK.read_text(encoding="utf-8"))
    cases = raw["requests"]
    ids = [item["id"] for item in cases]
    if len(cases) != 30 or len(ids) != len(set(ids)):
        raise ValueError("Expected 30 distinct benchmark requests")
    counts = Counter(item["complexity"] for item in cases)
    if counts != {"simple": 10, "predictable": 10, "complex": 10}:
        raise ValueError(f"Unexpected benchmark distribution: {counts}")
    return cases


def select_cases(all_cases: list[dict], args) -> list[dict]:
    if args.ids:
        lookup = {item["id"]: item for item in all_cases}
        missing = [ident for ident in args.ids if ident not in lookup]
        if missing:
            raise ValueError(f"Unknown IDs: {missing}")
        if len(set(args.ids)) != len(args.ids):
            raise ValueError("Duplicate --ids are not supported")
        return [lookup[ident] for ident in args.ids]
    return all_cases[:args.limit]


def latest_trace():
    """Read the last trace for an error that was logged before propagation."""
    records = load_jsonl(TRACES)
    return records[-1] if records else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--ids", nargs="+", metavar="ID")
    parser.add_argument("--retry-errors", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.limit <= 30:
        parser.error("--limit must be between 1 and 30")

    cases = select_cases(load_cases(), args)

    # The existing Stage 11 heuristic must not route research prompts to writes.
    from langchain_core.messages import AIMessage, HumanMessage
    from app.stage11_integrated_graph import route_stage11_request

    for case in cases:
        route = route_stage11_request({
            "messages": [HumanMessage(content=case["question"])]
        })
        if route != "research":
            raise RuntimeError(
                f"Benchmark request {case['id']} would route to {route}"
            )

    existing = {record["id"]: record for record in load_jsonl(MANIFEST)}
    pending = [
        case for case in cases
        if case["id"] not in existing
        or (args.retry_errors and existing[case["id"]]["status"] == "error")
    ]

    print(f"Selected: {len(cases)} | pending: {len(pending)} | saved: {len(cases)-len(pending)}")
    print("Distribution:", dict(Counter(c["complexity"] for c in cases)))
    for case in pending:
        print(f"  {case['id']}: {case['complexity']} -> research")

    if args.dry_run:
        print("DRY RUN: no LLM requests and no new files written.")
        return
    if not pending:
        print("No pending requests. Nothing executed.")
        return

    # Import at execution time so dry-run never constructs the graph.
    from app.monitor import run_traced
    from app.stage11_integrated_graph import build_stage11_integrated_graph
    from app.state import Context

    graph = build_stage11_integrated_graph()
    for case in pending:
        ident = case["id"]
        config = {
            "configurable": {"thread_id": f"stage12-{ident}-{uuid.uuid4().hex}"},
            "recursion_limit": 40,
        }
        context = Context(user_id=f"stage12-eval-{ident}-{uuid.uuid4().hex[:8]}")
        print(f"\nRUN {ident} ({case['complexity']})", flush=True)
        trace = None
        error_type = None
        before = TRACES.stat().st_size if TRACES.exists() else 0
        try:
            trace = run_traced(
                graph=graph,
                inputs={"messages": [HumanMessage(content=case["question"])]},
                config=config,
                context=context,
                log=TRACES,
            )
        except Exception as exc:
            # run_traced writes an error trace before re-raising.
            error_type = type(exc).__name__
            if TRACES.exists() and TRACES.stat().st_size > before:
                trace = latest_trace()
        if trace is None:
            trace = {"status": "error", "run_id": None,
                     "error_type": error_type, "route": None}

        status = trace.get("status", "error")
        final_answer = None
        if status == "completed":
            snapshot = graph.get_state(config)
            for msg in reversed(snapshot.values.get("messages", [])):
                if isinstance(msg, AIMessage) and msg.content and not msg.tool_calls:
                    final_answer = str(msg.content)
                    break
        if final_answer is not None:
            # The answer review file is separate from operational traces.
            append_jsonl(ANSWERS, {
                "id": ident,
                "trace_run_id": trace.get("run_id"),
                "success_criteria": case.get("success_criteria", []),
                "answer": final_answer,
                "task_success": None,
            })

        append_jsonl(MANIFEST, {
            "id": ident,
            "expected_complexity": case["complexity"],
            "trace_run_id": trace.get("run_id"),
            "status": status,
            "route": trace.get("route"),
            "latency_s": trace.get("latency_s"),
            "estimated_llm_cost_usd": trace.get("estimated_llm_cost_usd"),
            "error_type": trace.get("error_type") or error_type,
        })
        print(
            f"  status={status} route={trace.get('route')} "
            f"latency={trace.get('latency_s')}s "
            f"cost=${trace.get('estimated_llm_cost_usd')}"
        )
        if status == "interrupted":
            print("  WARNING: Unexpected human-approval interruption.")

    records = load_jsonl(MANIFEST)
    print("\n=== CURRENT STAGE 12 BENCHMARK STATUS ===")
    print("Recorded IDs:", len({r["id"] for r in records}))
    print("Statuses:", dict(Counter(r["status"] for r in records)))
    print("Traces:", TRACES)
    print("Manifest:", MANIFEST)
    print("Local answer review (not a trace):", ANSWERS)


if __name__ == "__main__":
    main()
