
import json
import time
from pathlib import Path

from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages import HumanMessage

from app.graph import build_stage1_graph, build_stage2_graph


# Load the questions we prepared
questions = json.loads(
    Path("eval/stage02_questions.json").read_text(encoding="utf-8")
)

# Start with Question 1 only
question = questions[0]["question"]


def evaluate_graph(name, graph):
    with get_usage_metadata_callback() as callback:
        start = time.perf_counter()

        result = graph.invoke({
            "messages": [HumanMessage(content=question)]
        })

        latency = time.perf_counter() - start

    usage = callback.usage_metadata

    total_tokens = (
        sum(m.get("total_tokens", 0) for m in usage.values())
        if usage else None
    )

    answer = result["messages"][-1].content

    print(f"\n=== {name} ===")
    print(f"Latency: {latency:.2f} seconds")
    print(
        f"Total tokens: "
        f"{total_tokens if total_tokens is not None else 'Unavailable'}"
    )
    print(f"\nAnswer:\n{answer}")

    return {
        "architecture": name,
        "question": question,
        "latency_seconds": round(latency, 2),
        "total_tokens": total_tokens,
        "answer": answer,
    }


print(f"Research question: {question}")

# Stage 1: Single LLM baseline
baseline = evaluate_graph(
    "Stage 1 - Single LLM",
    build_stage1_graph()
)

# Stage 2: Sequential workflow
workflow = evaluate_graph(
    "Stage 2 - Sequential Workflow",
    build_stage2_graph()
)

# Save comparison results
Path("eval/stage02_probe.json").write_text(
    json.dumps(
        [baseline, workflow],
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print("\nResults saved to eval/stage02_probe.json")
