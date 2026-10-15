
import json
import time
from pathlib import Path

from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages import HumanMessage

from app.graph import build_stage1_graph, build_stage2_graph


DATA_DIR = Path("eval")

# Load the 10 research questions
questions = json.loads(
    (DATA_DIR / "stage02_questions.json").read_text(
        encoding="utf-8"
    )
)

# Load the original comparison for Question 1
probe = json.loads(
    (DATA_DIR / "stage02_probe.json").read_text(
        encoding="utf-8"
    )
)

output_file = DATA_DIR / "stage02_results.json"

# Preserve previous experiment results
if output_file.exists():
    results = json.loads(
        output_file.read_text(encoding="utf-8")
    )
else:
    results = [
        {"question_id": "Q01", **record}
        for record in probe
    ]


# Use the correct architectures for Stage 2 comparison
architectures = {
    "Stage 1 - Single LLM": build_stage1_graph(),
    "Stage 2 - Sequential Workflow": build_stage2_graph(),
}


def save_results():
    """Save experiment results to JSON."""

    output_file.write_text(
        json.dumps(
            results,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8",
    )


# Evaluate the remaining research questions
for item in questions[1:]:

    question_id = item["id"]
    question = item["question"]

    print(f"\nQuestion: {question_id}")
    print(question)

    for name, graph in architectures.items():

        # Skip previously completed evaluations
        if any(
            r["question_id"] == question_id
            and r["architecture"] == name
            for r in results
        ):
            continue

        print(f"Running {name}...")

        with get_usage_metadata_callback() as callback:

            start = time.perf_counter()

            result = graph.invoke({
                "messages": [
                    HumanMessage(content=question)
                ]
            })

            latency = time.perf_counter() - start

        # Collect token usage from all model calls
        usage = callback.usage_metadata

        total_tokens = (
            sum(
                m.get("total_tokens", 0)
                for m in usage.values()
            )
            if usage
            else None
        )

        # Save the measured result
        results.append({
            "question_id": question_id,
            "question": question,
            "architecture": name,
            "latency_seconds": round(latency, 2),
            "total_tokens": total_tokens,
            "answer": result["messages"][-1].content,
        })

        save_results()

        print(f"Latency: {latency:.2f}s")
        print(f"Tokens: {total_tokens}")


print("\nExperiment finished!")
print(f"Total recorded responses: {len(results)}")
print(f"Results saved to: {output_file}")
