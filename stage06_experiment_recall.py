
import json
import uuid
from pathlib import Path

from langchain_core.messages import HumanMessage

from app.graph import (
    build_stage5_graph,
    build_stage6_graph,
)


QUESTIONS = [
    (
        "My research project is called Cedar Nimbus, "
        "and my dataset code word is Blue Lantern. "
        "Please acknowledge briefly."
    ),
    (
        "I am using LangGraph for my research project. "
        "Please acknowledge briefly."
    ),
    (
        "What is the name of my research project? "
        "If it was not provided in this conversation, "
        "answer UNKNOWN. Do not guess."
    ),
    (
        "What is my dataset code word? "
        "If it was not provided in this conversation, "
        "answer UNKNOWN. Do not guess."
    ),
]


def run_experiment(mode):
    """Run the same four-turn conversation under one memory condition."""

    if mode == "no_checkpointer":
        graph = build_stage5_graph()
    else:
        graph = build_stage6_graph()

    shared_thread_id = f"stage06-shared-{uuid.uuid4()}"

    responses = []

    print(f"\n{'=' * 60}")
    print(f"EXPERIMENT: {mode}")
    print(f"{'=' * 60}")

    for turn_number, question in enumerate(QUESTIONS, start=1):

        if mode == "no_checkpointer":
            config = {"recursion_limit": 12}

        elif mode == "same_thread":
            config = {
                "configurable": {
                    "thread_id": shared_thread_id
                },
                "recursion_limit": 12,
            }

        elif mode == "new_thread_per_turn":
            config = {
                "configurable": {
                    "thread_id": str(uuid.uuid4())
                },
                "recursion_limit": 12,
            }

        else:
            raise ValueError(f"Unknown mode: {mode}")

        result = graph.invoke(
            {
                "messages": [
                    HumanMessage(content=question)
                ]
            },
            config=config,
        )

        answer = str(result["messages"][-1].content)

        print(f"\nTurn {turn_number}")
        print("User:", question)
        print("Agent:", answer)

        responses.append({
            "turn": turn_number,
            "question": question,
            "answer": answer,
        })

    project_recalled = (
        "cedar nimbus" in responses[2]["answer"].lower()
    )

    codeword_recalled = (
        "blue lantern" in responses[3]["answer"].lower()
    )

    print("\n--- RECALL RESULTS ---")
    print("Project name recalled:", project_recalled)
    print("Dataset code word recalled:", codeword_recalled)

    return {
        "condition": mode,
        "project_name_recalled": project_recalled,
        "dataset_codeword_recalled": codeword_recalled,
        "recall_score": (
            int(project_recalled) + int(codeword_recalled)
        ),
        "responses": responses,
    }


def main():
    modes = [
        "no_checkpointer",
        "same_thread",
        "new_thread_per_turn",
    ]

    results = []

    for mode in modes:
        results.append(run_experiment(mode))

    print("\n" + "=" * 60)
    print("FINAL COMPARISON")
    print("=" * 60)

    for result in results:
        print(
            f"{result['condition']}: "
            f"{result['recall_score']}/2 facts recalled"
        )

    output = Path("eval/stage06_four_turn_results.json")
    output.parent.mkdir(parents=True, exist_ok=True)

    output.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"\nResults saved to: {output}")


if __name__ == "__main__":
    main()
