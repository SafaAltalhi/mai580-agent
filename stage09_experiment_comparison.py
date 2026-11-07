
"""Stage 9: Compare Stage 5 ReAct with Plan-Execute-Replan."""

import argparse
import json
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.graph import build_stage5_graph, build_stage9_graph


OUTPUT_FILE = Path("eval/stage09_comparison_results.json")

REQUESTS = [
    {
        "id": "L01",
        "question": (
            "Using the local catalogue, find ReAct (2210.03629) "
            "and Chain-of-Thought Prompting (2201.11903). "
            "Report the exact title, first author, and year "
            "of each. Calculate the year difference and state "
            "whether they were published in the same year."
        ),
    },
    {
        "id": "L02",
        "question": (
            "Retrieve BERT (1810.04805), ResNet (1512.03385), "
            "and DPO (2305.18290) from the local catalogue. "
            "Report each paper's title, first author, and year. "
            "Identify the earliest and latest papers and "
            "calculate the publication-year difference."
        ),
    },
    {
        "id": "L03",
        "question": (
            "Find ReAct (2210.03629), Chain-of-Thought "
            "Prompting (2201.11903), and Self-Consistency "
            "(2203.11171). Report the first author and year "
            "of each. Identify which share the same publication "
            "year and count how many papers were published "
            "in that year."
        ),
    },
    {
        "id": "L04",
        "question": (
            "Retrieve BERT (1810.04805), ReAct (2210.03629), "
            "and Chain-of-Thought Prompting (2201.11903). "
            "Report the titles, first authors, and years. "
            "Arrange them chronologically and calculate "
            "the gap between the earliest and latest year."
        ),
    },
    {
        "id": "L05",
        "question": (
            "Find DPO (2305.18290) and ReAct (2210.03629). "
            "Report each paper's exact title, first author, "
            "year, and available catalogue keywords. "
            "Compare their research topics using ONLY the "
            "catalogue keywords, and identify the newer paper."
        ),
    },
    {
        "id": "L06",
        "question": (
            "Retrieve ResNet (1512.03385) and BERT "
            "(1810.04805). Report each paper's first author, "
            "publication year, and catalogue keywords. "
            "Identify which paper is older, calculate "
            "the year difference, and compare their "
            "research areas using the available keywords."
        ),
    },
    {
        "id": "L07",
        "question": (
            "Find DPO (2305.18290), BERT (1810.04805), "
            "and Chain-of-Thought Prompting (2201.11903). "
            "For each, report the title, first author, and "
            "publication year. Sort them from oldest "
            "to newest and calculate the difference "
            "between DPO and BERT's publication years."
        ),
    },
    {
        "id": "L08",
        "question": (
            "List the papers published in 2022 in the "
            "local research catalogue. Then identify "
            "ReAct (2210.03629), Chain-of-Thought Prompting "
            "(2201.11903), and Self-Consistency (2203.11171). "
            "Report the first author and year of each "
            "and state whether all three appear in the "
            "2022 catalogue results."
        ),
    },
]


def load_results():
    """Load previously completed evaluations."""

    if OUTPUT_FILE.exists():
        return json.loads(
            OUTPUT_FILE.read_text(encoding="utf-8")
        )

    return {
        "experiment": "Stage 9: ReAct vs Planning",
        "completion_scoring": "Pending manual review",
        "records": [],
    }


def save_results(data):
    """Save results after every evaluation."""

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    OUTPUT_FILE.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def evaluate(graph, task, mode):
    """Run one request and capture usage and execution metrics."""

    start_time = time.perf_counter()

    result = None
    error = None

    inputs = {
        "messages": [
            HumanMessage(content=task["question"])
        ]
    }

    if mode == "planning":
        inputs.update({
            "plan": [],
            "past_steps": [],
            "executed_tools": [],
        })

    recursion_limit = 40 if mode == "planning" else 12

    with get_usage_metadata_callback() as callback:
        try:
            result = graph.invoke(
                inputs,
                config={"recursion_limit": recursion_limit},
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

    elapsed = time.perf_counter() - start_time

    usage = callback.usage_metadata or {}

    input_tokens = sum(
        value.get("input_tokens", 0)
        for value in usage.values()
    )

    output_tokens = sum(
        value.get("output_tokens", 0)
        for value in usage.values()
    )

    answer = ""
    tools = []
    completed_steps = []
    remaining_plan = []

    if result is not None:
        messages = result.get("messages", [])

        final_messages = [
            message
            for message in messages
            if isinstance(message, AIMessage)
            and message.content
        ]

        if final_messages:
            answer = str(final_messages[-1].content)

        if mode == "react":
            tools = [
                message.name or "unknown_tool"
                for message in messages
                if isinstance(message, ToolMessage)
            ]
        else:
            tools = result.get("executed_tools", [])
            completed_steps = result.get("past_steps", [])
            remaining_plan = result.get("plan", [])

    return {
        "id": task["id"],
        "mode": mode,
        "question": task["question"],
        "status": "ERROR" if error else "FINISHED",
        "error": error,
        "answer": answer,
        "tool_calls": tools,
        "tool_call_count": len(tools),
        "executed_steps": completed_steps,
        "executed_step_count": len(completed_steps),
        "remaining_plan": remaining_plan,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_llm_tokens": input_tokens + output_tokens,
        "latency_seconds": round(elapsed, 2),
        "all_parts_answered": None,
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=8,
        help="Number of requests to evaluate, from 1 to 8.",
    )

    args = parser.parse_args()

    if not 1 <= args.limit <= len(REQUESTS):
        parser.error("--limit must be between 1 and 8.")

    graphs = {
        "react": build_stage5_graph(),
        "planning": build_stage9_graph(),
    }

    data = load_results()

    existing = {
        (record["id"], record["mode"])
        for record in data["records"]
    }

    for task in REQUESTS[:args.limit]:
        for mode, graph in graphs.items():
            key = (task["id"], mode)

            if key in existing:
                print(f"SKIP {task['id']} {mode} (already saved)")
                continue

            print(f"\nRUN {task['id']} {mode}", flush=True)

            record = evaluate(graph, task, mode)

            data["records"].append(record)
            existing.add(key)

            save_results(data)

            print("Status:", record["status"])
            print("Tools:", record["tool_call_count"])
            print("LLM tokens:", record["total_llm_tokens"])
            print("Latency:", record["latency_seconds"], "seconds")

            if record["error"]:
                print("Error:", record["error"])

    print("\n=== CURRENT COMPARISON SUMMARY ===")

    for mode in ("react", "planning"):
        records = [
            record
            for record in data["records"]
            if record["mode"] == mode
        ]

        total_tokens = sum(
            record["total_llm_tokens"]
            for record in records
        )

        total_tools = sum(
            record["tool_call_count"]
            for record in records
        )

        total_latency = sum(
            record["latency_seconds"]
            for record in records
        )

        failures = sum(
            record["status"] == "ERROR"
            for record in records
        )

        print(
            f"{mode}: {len(records)} requests | "
            f"tools={total_tools} | "
            f"tokens={total_tokens} | "
            f"latency={total_latency:.2f}s | "
            f"errors={failures}"
        )

    print("\nResults saved to:", OUTPUT_FILE)
    print("Plan completion requires manual answer review.")


if __name__ == "__main__":
    main()
