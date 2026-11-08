"""MAI580 Stage 10: benchmark four AI Research Assistant architectures.

Run:
    python stage10_experiment_models.py --dry-run
    python stage10_experiment_models.py --limit 1
    python stage10_experiment_models.py --limit 30
    python stage10_experiment_models.py --ids P01 C01

A run is marked FINISHED only if execution returned normally. Task success is
left unscored for human assessment of every success criterion.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
BENCHMARK_FILE = ROOT / "eval" / "stage10_benchmark_30.json"
RESULT_FILE = ROOT / "eval" / "stage10_model_comparison.json"
REVIEW_FILE = ROOT / "eval" / "stage10_manual_review.csv"
MODES = ("direct_llm", "workflow_only", "agent_only", "hybrid")

# Verified OpenAI standard text pricing per million tokens. Rates are
# recorded here for reproducibility, not intended as a billing receipt.
# https://developers.openai.com/api/docs/models/gpt-4.1-mini
MODEL_PRICES_USD_PER_M = {
    "gpt-4.1-mini": {
        "input": 0.40,
        "cached_input": 0.10,
        "output": 1.60,
    }
}

DIRECT_PROMPT = (
    "You are an AI research assistant. Respond to the user's request. "
    "Do not claim to have searched a local catalogue or policy corpus when "
    "you have not accessed it. Do not invent institutional policies, exact "
    "bibliographic records, or citations. If information is unavailable, "
    "say so clearly."
)


def load_benchmark() -> dict[str, Any]:
    data = json.loads(BENCHMARK_FILE.read_text(encoding="utf-8"))
    items = data.get("requests", [])
    if len(items) != 30:
        raise ValueError(f"Expected 30 benchmark requests, found {len(items)}")
    if len({item["id"] for item in items}) != 30:
        raise ValueError("Benchmark request IDs must be unique")
    if tuple(data["architectures"]) != MODES:
        raise ValueError("Benchmark architecture labels do not match the script")
    return data


def load_or_create_results() -> dict[str, Any]:
    if RESULT_FILE.exists():
        data = json.loads(RESULT_FILE.read_text(encoding="utf-8"))
        if data.get("benchmark_version") != "1.0":
            raise ValueError("Existing output version differs; archive it first")
        return data
    return {
        "experiment": "MAI580 Stage 10: four-architecture comparison",
        "benchmark_version": "1.0",
        "model_cost_basis": "Estimated USD using standard GPT-4.1 mini rates; not a bill",
        "model_prices_usd_per_1m": MODEL_PRICES_USD_PER_M,
        "cost_exclusions": (
            "Embedding calls, vector-store indexing, infrastructure and "
            "possible discounts are not included in USD costs."
        ),
        "run_conditions": (
            "Same prompts and fixed model family. Hybrid uses a unique thread "
            "and user ID for each case; one vector index is warmed before timing."
        ),
        "completion_scoring": "PENDING MANUAL REVIEW; FINISHED is not task success",
        "records": [],
    }


def write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    temporary.replace(path)


def write_review_csv(records: list[dict[str, Any]]) -> None:
    REVIEW_FILE.parent.mkdir(parents=True, exist_ok=True)
    with REVIEW_FILE.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "id", "complexity", "category", "mode", "run_status",
                "question", "answer", "success_criteria", "task_success_0_or_1",
                "review_notes", "total_llm_tokens", "latency_seconds",
                "estimated_llm_cost_usd", "selected_route", "error",
            ),
        )
        writer.writeheader()
        for record in records:
            writer.writerow({
                "id": record["id"],
                "complexity": record["complexity"],
                "category": record["category"],
                "mode": record["mode"],
                "run_status": record["run_status"],
                "question": record["question"],
                "answer": record["answer"],
                "success_criteria": json.dumps(record["success_criteria"], ensure_ascii=False),
                "task_success_0_or_1": "",
                "review_notes": "",
                "total_llm_tokens": record["total_llm_tokens"],
                "latency_seconds": record["latency_seconds"],
                "estimated_llm_cost_usd": record["estimated_llm_cost_usd"],
                "selected_route": record["selected_route"],
                "error": record["error"],
            })


def compute_usage(usage_metadata: dict) -> dict[str, Any]:
    input_tokens = 0
    output_tokens = 0
    cached_input_tokens = 0
    estimated_cost = 0.0
    unpriced_models = []
    for model_name, item in usage_metadata.items():
        inp = int(item.get("input_tokens", 0))
        out = int(item.get("output_tokens", 0))
        details = item.get("input_token_details") or {}
        cached = int(details.get("cache_read") or 0)
        cached = min(max(cached, 0), inp)
        input_tokens += inp
        output_tokens += out
        cached_input_tokens += cached
        prices = next(
            (price for name, price in MODEL_PRICES_USD_PER_M.items()
             if name in model_name.lower()), None
        )
        if prices is None:
            unpriced_models.append(model_name)
        else:
            estimated_cost += (
                (inp - cached) * prices["input"]
                + cached * prices["cached_input"]
                + out * prices["output"]
            ) / 1_000_000
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cached_input_tokens": cached_input_tokens,
        "total_llm_tokens": input_tokens + output_tokens,
        "estimated_llm_cost_usd": (
            None if unpriced_models else round(estimated_cost, 8)
        ),
        "unpriced_models": unpriced_models,
        "model_usage": usage_metadata,
    }


def build_graphs() -> dict[str, Any]:
    # Lazy imports mean --dry-run works without loading application modules.
    from app.llm import model
    from app.graph import (
        build_stage5_graph,
        build_stage10_workflow_graph,
        build_stage10_graph,
    )
    return {
        "direct_llm": model,
        "workflow_only": build_stage10_workflow_graph(),
        "agent_only": build_stage5_graph(),
        "hybrid": build_stage10_graph(),
    }


def catalogue_ids(question: str) -> list[str]:
    from app.catalogue_workflow import ARXIV_ID_PATTERN
    return list(dict.fromkeys(re.findall(ARXIV_ID_PATTERN, question)))


def evaluate(graphs: dict, task: dict, mode: str) -> dict[str, Any]:
    from langchain_core.callbacks import get_usage_metadata_callback
    from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
    from app.state import Context
    from app.graph import route_predictable_workflow

    q = task["question"]
    answer = ""
    selected_route = ""
    tool_names: list[str] = []
    error = None
    result = None
    started = time.perf_counter()

    with get_usage_metadata_callback() as callback:
        try:
            if mode == "direct_llm":
                result = graphs[mode].invoke([
                    SystemMessage(content=DIRECT_PROMPT),
                    HumanMessage(content=q),
                ])
                answer = str(result.content)
                selected_route = "direct"

            elif mode == "workflow_only":
                selected_route = route_predictable_workflow({
                    "messages": [HumanMessage(content=q)]
                })
                result = graphs[mode].invoke({
                    "messages": [HumanMessage(content=q)]
                })
                answer = str(result["messages"][-1].content)
                if selected_route == "catalogue":
                    tool_names = ["get_paper"] * len(catalogue_ids(q))
                elif selected_route == "policy_rag":
                    tool_names = ["semantic_retrieval"]

            elif mode == "agent_only":
                selected_route = "react"
                result = graphs[mode].invoke(
                    {"messages": [HumanMessage(content=q)]},
                    config={"recursion_limit": 12},
                )
                answer = str(result["messages"][-1].content)
                tool_names = [
                    m.name or "unknown_tool"
                    for m in result["messages"] if isinstance(m, ToolMessage)
                ]

            elif mode == "hybrid":
                result = graphs[mode].invoke(
                    {
                        "messages": [HumanMessage(content=q)],
                        "plan": [], "past_steps": [], "executed_tools": [],
                    },
                    config={
                        "configurable": {"thread_id": str(uuid.uuid4())},
                        "recursion_limit": 40,
                    },
                    context=Context(
                        user_id=f"stage10-eval-{task['id']}-{uuid.uuid4().hex}"
                    ),
                )
                answer = str(result["messages"][-1].content)
                level = result.get("complexity", "unknown")
                if level == "predictable":
                    subroute = route_predictable_workflow({
                        "messages": [HumanMessage(content=q)]
                    })
                    selected_route = f"predictable/{subroute}"
                    if subroute == "catalogue":
                        tool_names = ["get_paper"] * len(catalogue_ids(q))
                    elif subroute == "policy_rag":
                        tool_names = ["semantic_retrieval"]
                elif level == "complex":
                    selected_route = "complex/planning"
                    tool_names = list(result.get("executed_tools", []))
                else:
                    selected_route = f"{level}/direct"
            else:
                raise ValueError(f"Unsupported mode: {mode}")
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

    elapsed = time.perf_counter() - started
    usage = compute_usage(callback.usage_metadata or {})
    return {
        "id": task["id"],
        "complexity": task["complexity"],
        "category": task["category"],
        "mode": mode,
        "question": q,
        "success_criteria": task["success_criteria"],
        "reference_answer": task.get("reference_answer"),
        "correct_source": task.get("correct_source"),
        "run_status": "FINISHED" if error is None else "ERROR",
        "error": error,
        "answer": answer,
        "selected_route": selected_route,
        "tool_names": tool_names,
        "tool_operations": len(tool_names),
        "latency_seconds": round(elapsed, 3),
        "task_success": None,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        **usage,
    }


def print_summary(records: list[dict[str, Any]]) -> None:
    print("\n=== CURRENT COMPARISON SUMMARY ===")
    for mode in MODES:
        rows = [r for r in records if r["mode"] == mode]
        if not rows:
            print(f"{mode}: 0 evaluations")
            continue
        tokens = sum(r["total_llm_tokens"] for r in rows)
        latency = sum(r["latency_seconds"] for r in rows)
        costs = [r["estimated_llm_cost_usd"] for r in rows]
        cost = None if any(v is None for v in costs) else sum(costs)
        errors = sum(r["run_status"] == "ERROR" for r in rows)
        cost_label = "unpriced" if cost is None else f"${cost:.6f}"
        print(
            f"{mode}: {len(rows)} answers | errors={errors} | "
            f"LLM tokens={tokens} | total latency={latency:.2f}s | "
            f"estimated LLM cost={cost_label}"
        )
    print("Task success: PENDING MANUAL REVIEW (not inferred from FINISHED).")
    print("USD figures exclude embeddings and index-building; not an API bill.")
    print("Results:", RESULT_FILE)
    print("Manual review:", REVIEW_FILE)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit", type=int, default=30,
        help="Run the first N of 30 benchmark requests; default 30",
    )
    parser.add_argument(
        "--ids", nargs="+", metavar="ID",
        help="Run selected benchmark IDs, e.g. --ids P01 C01",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Show planned evaluations without making any API calls",
    )
    parser.add_argument(
        "--retry-errors", action="store_true",
        help="Retry saved ERROR cases, preserving completed cases",
    )
    parser.add_argument(
        "--no-index-warmup", action="store_true",
        help="Skip initial vector-index warm-up outside timed evaluations",
    )
    args = parser.parse_args()
    benchmark = load_benchmark()
    if args.ids:
        requested = set(args.ids)
        valid_ids = {task["id"] for task in benchmark["requests"]}
        invalid = requested - valid_ids
        if invalid:
            parser.error("Unknown benchmark IDs: " + ", ".join(sorted(invalid)))
        tasks = [
            task for task in benchmark["requests"]
            if task["id"] in requested
        ]
    else:
        if not 1 <= args.limit <= 30:
            parser.error("--limit must be between 1 and 30")
        tasks = benchmark["requests"][:args.limit]
    print(
        f"Stage 10 benchmark: {len(tasks)} prompts x 4 architectures "
        f"= {len(tasks) * len(MODES)} evaluations"
    )
    print("Complexity distribution:", dict(Counter(x["complexity"] for x in tasks)))
    if args.dry_run:
        for task in tasks:
            print(f"{task['id']} ({task['complexity']}): {task['question']}")
        print("DRY RUN ONLY: no API calls or results written.")
        return

    data = load_or_create_results()
    records = data["records"]
    keys = {(r["id"], r["mode"]): r for r in records}
    graphs = build_graphs()

    if not args.no_index_warmup:
        print("\nWarming vector index outside measured request latency...")
        print("NOTE: Warm-up embedding API usage is not included in USD cost estimates.")
        from app.rag import build_vector_store
        build_vector_store(size=800, overlap=150)

    for task in tasks:
        for mode in MODES:
            key = (task["id"], mode)
            saved = keys.get(key)
            if saved is not None:
                if saved["run_status"] == "FINISHED" or not args.retry_errors:
                    print(f"SKIP {task['id']} {mode} (already saved)")
                    continue
                records.remove(saved)
            print(f"\nRUN {task['id']} {mode}", flush=True)
            record = evaluate(graphs, task, mode)
            records.append(record)
            keys[key] = record
            write_json_atomic(RESULT_FILE, data)
            write_review_csv(records)
            print(
                f"  status={record['run_status']} "
                f"route={record['selected_route']} "
                f"tokens={record['total_llm_tokens']} "
                f"latency={record['latency_seconds']:.2f}s "
                f"LLM cost=${(record['estimated_llm_cost_usd'] or 0):.6f}"
            )
            if record["error"]:
                print("  ERROR:", record["error"])
    print_summary(records)


if __name__ == "__main__":
    main()
