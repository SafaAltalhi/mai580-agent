
import json
import sys
import time
from pathlib import Path

from langchain_core.messages import HumanMessage

from app.graph import (
    build_stage1_graph,
    build_stage4_graph,
)


QUESTIONS = [
    {
        "id": "Q01",
        "question": (
            "What is the main contribution of the 2017 "
            "research paper Attention Is All You Need?"
        ),
    },
    {
        "id": "Q04",
        "question": (
            "In my private, unpublished AI research experiment "
            "stored only on my laptop, what was the exact F1 "
            "score of my proposed model, and how many test "
            "samples did I use?"
        ),
    },
    {
        "id": "METADATA",
        "question": (
            "What are the arXiv ID, first author, and year "
            "of first arXiv posting of Attention Is All You Need? "
            "Use the local catalogue if available."
        ),
    },
]


OUTPUT = Path("eval/stage04_comparison_results.json")

results = (
    json.loads(OUTPUT.read_text(encoding="utf-8"))
    if OUTPUT.exists()
    else []
)

architectures = {
    "Stage 1": build_stage1_graph(),
    "Stage 4": build_stage4_graph(),
}

limit = int(sys.argv[1]) if len(sys.argv) > 1 else len(QUESTIONS)


for item in QUESTIONS[:limit]:
    for name, graph in architectures.items():

        if any(
            r["id"] == item["id"]
            and r["architecture"] == name
            for r in results
        ):
            continue

        start = time.perf_counter()

        state = graph.invoke({
            "messages": [
                HumanMessage(content=item["question"])
            ]
        })

        latency = time.perf_counter() - start

        tool_calls = [
            call["name"]
            for message in state["messages"]
            for call in getattr(message, "tool_calls", [])
        ]

        record = {
            "id": item["id"],
            "question": item["question"],
            "architecture": name,
            "intent": state.get("intent"),
            "latency_seconds": round(latency, 2),
            "tool_calls": tool_calls,
            "message_types": [
                message.type for message in state["messages"]
            ],
            "answer": state["messages"][-1].content,
        }

        results.append(record)

        OUTPUT.write_text(
            json.dumps(results, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        print(f"\n{item['id']} — {name}")
        print("Tools:", tool_calls)
        print("Latency:", round(latency, 2), "seconds")
        print("Answer:", record["answer"])


print("\nCompleted records:", len(results))
print("Results saved to:", OUTPUT)
