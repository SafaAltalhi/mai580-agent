
import json
import sys
import time
from pathlib import Path

from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError

from app.graph import build_stage4_graph, build_stage5_graph


DATA_DIR = Path("eval")
REQUESTS_FILE = DATA_DIR / "stage05_requests.json"
RESULTS_FILE = DATA_DIR / "stage05_comparison_results.json"

RECURSION_LIMIT = 12

requests = json.loads(
    REQUESTS_FILE.read_text(encoding="utf-8")
)

assert len(requests) == 10, "Expected 10 requests."

architectures = {
    "Stage 4 - Single Tool Round": build_stage4_graph(),
    "Stage 5 - ReAct Loop": build_stage5_graph(),
}

# Expected tool sequence for each task
REQUIRED_TOOLS = {
    "R01": ["search_papers", "get_paper"],
    "R02": ["search_papers", "get_paper"],
    "R03": ["search_papers", "get_paper"],
    "R04": ["search_papers", "get_paper"],
    "R05": ["search_papers", "get_paper"],
    "R06": ["list_papers_by_year", "get_paper"],
    "R07": ["list_papers_by_year", "get_paper"],
    "R08": ["catalogue_statistics", "list_papers_by_year"],
    "R09": ["search_papers", "get_paper"],
    "R10": ["search_papers", "search_papers", "calculate_year_gap"],
}

results = (
    json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
    if RESULTS_FILE.exists()
    else []
)


def save_results():
    RESULTS_FILE.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def check_tool_sequence(request_id, rounds):
    """Check whether required calls occurred in dependent rounds."""

    required = REQUIRED_TOOLS[request_id]

    # R10 permits two searches in the same tool round,
    # but the year-gap calculation must occur afterward.
    if request_id == "R10":
        for index, names in enumerate(rounds):
            if "calculate_year_gap" in names:
                previous = [
                    name
                    for prior_round in rounds[:index]
                    for name in prior_round
                ]
                return previous.count("search_papers") >= 2
        return False

    first, second = required

    return any(
        first in rounds[i] and second in rounds[j]
        for i in range(len(rounds))
        for j in range(i + 1, len(rounds))
    )


limit = int(sys.argv[1]) if len(sys.argv) > 1 else len(requests)

for item in requests[:limit]:

    for name, graph in architectures.items():

        if any(
            r["request_id"] == item["id"]
            and r["architecture"] == name
            for r in results
        ):
            continue

        print(f"\nRunning {item['id']} — {name}")

        state = None
        error_type = None
        start = time.perf_counter()

        with get_usage_metadata_callback() as callback:
            try:
                state = graph.invoke(
                    {
                        "messages": [
                            HumanMessage(content=item["question"])
                        ]
                    },
                    config={"recursion_limit": RECURSION_LIMIT},
                )

            except GraphRecursionError:
                error_type = "GraphRecursionError"

            except Exception as exc:
                error_type = type(exc).__name__

        latency = time.perf_counter() - start

        usage = callback.usage_metadata
        total_tokens = (
            sum(
                metadata.get("total_tokens", 0)
                for metadata in usage.values()
            )
            if usage
            else None
        )

        messages = state["messages"] if state else []

        tool_rounds = [
            [
                {
                    "name": call["name"],
                    "args": call["args"],
                }
                for call in message.tool_calls
            ]
            for message in messages
            if getattr(message, "tool_calls", None)
        ]

        round_names = [
            [call["name"] for call in round_calls]
            for round_calls in tool_rounds
        ]

        tool_count = sum(len(r) for r in round_names)

        executed_tools = [
            m for m in messages
            if isinstance(m, ToolMessage)
        ]

        sequence_met = (
            check_tool_sequence(item["id"], round_names)
            if state
            else False
        )

        record = {
            "request_id": item["id"],
            "question": item["question"],
            "architecture": name,
            "status": "error" if error_type else "completed",
            "error_type": error_type,
            "latency_seconds": round(latency, 2),
            "total_tokens": total_tokens,
            "tool_call_count": tool_count,
            "tool_result_count": len(executed_tools),
            "tool_rounds": tool_rounds,
            "required_sequence_observed": sequence_met,
            "final_answer": (
                messages[-1].content if messages else None
            ),
            "task_success_manual_review": None,
            "unnecessary_tools_manual_review": None,
        }

        results.append(record)
        save_results()

        print("Status:", record["status"])
        print("Latency:", record["latency_seconds"], "seconds")
        print("Tokens:", total_tokens)
        print("Tool rounds:", round_names)
        print("Required sequence observed:", sequence_met)

        if error_type:
            print("Error:", error_type)


print("\nExperiment progress")
print("Recorded responses:", len(results))
print("Expected total:", len(requests) * len(architectures))
print("Results saved to:", RESULTS_FILE)
