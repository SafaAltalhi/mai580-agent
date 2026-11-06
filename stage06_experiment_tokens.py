
import json
import uuid
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage

from app.graph import build_stage6_graph


# Use the same 15 prompts for both experimental conditions.
PROMPTS = [
    (
        f"For a controlled memory experiment, remember that "
        f"research record {number} has the synthetic label "
        f"MARK-{number:02d}. Reply only 'Recorded'."
    )
    for number in range(1, 16)
]


def run_condition(name, trim_enabled):
    """Measure actual model input tokens over 15 conversation turns."""

    graph = build_stage6_graph(trim_enabled=trim_enabled)

    config = {
        "configurable": {
            "thread_id": f"stage06-{name}-{uuid.uuid4()}"
        },
        "recursion_limit": 12,
    }

    previous_message_ids = set()
    measurements = []

    print(f"\n=== {name.upper()} ===")

    for turn, prompt in enumerate(PROMPTS, start=1):
        result = graph.invoke(
            {"messages": [HumanMessage(content=prompt)]},
            config=config,
        )

        # Checkpointed results include previous messages.
        # Count only newly generated model responses.
        new_ai_messages = [
            message
            for message in result["messages"]
            if isinstance(message, AIMessage)
            and message.id not in previous_message_ids
        ]

        if not new_ai_messages:
            raise RuntimeError(
                f"No new AI messages detected at turn {turn}."
            )

        # Read real input-token usage from model metadata.
        input_tokens = 0

        for message in new_ai_messages:
            usage = message.usage_metadata or {}

            if "input_tokens" not in usage:
                raise RuntimeError(
                    f"Missing input-token usage at turn {turn}."
                )

            input_tokens += usage["input_tokens"]

        previous_message_ids = {
            message.id
            for message in result["messages"]
            if message.id is not None
        }

        measurements.append({
            "turn": turn,
            "input_tokens": input_tokens,
            "model_calls": len(new_ai_messages),
        })

        print(
            f"Turn {turn:02d}: "
            f"{input_tokens} input tokens "
            f"({len(new_ai_messages)} model call(s))"
        )

    return measurements


def main():
    without_trimming = run_condition(
        name="without_trimming",
        trim_enabled=False,
    )

    with_trimming = run_condition(
        name="with_trimming",
        trim_enabled=True,
    )

    print("\n=== INPUT TOKENS PER TURN ===")
    print(f"{'Turn':<8}{'Without trimming':>19}{'With trimming':>17}")
    print("-" * 44)

    for index in range(15):
        turn = index + 1

        baseline = without_trimming[index]["input_tokens"]
        trimmed = with_trimming[index]["input_tokens"]

        print(f"{turn:<8}{baseline:>19}{trimmed:>17}")

    baseline_total = sum(
        row["input_tokens"]
        for row in without_trimming
    )

    trimmed_total = sum(
        row["input_tokens"]
        for row in with_trimming
    )

    reduction_pct = (
        (baseline_total - trimmed_total) / baseline_total * 100
        if baseline_total
        else 0
    )

    print("\n=== FINAL SUMMARY ===")
    print("Without trimming:", baseline_total, "input tokens")
    print("With trimming:", trimmed_total, "input tokens")
    print(f"Measured token reduction: {reduction_pct:.2f}%")

    output = Path("eval/stage06_token_results.json")
    output.parent.mkdir(parents=True, exist_ok=True)

    output.write_text(
        json.dumps(
            {
                "experiment": "Stage 6 - 15-turn input token comparison",
                "turns": 15,
                "trimming_limit": "20 messages",
                "without_trimming": without_trimming,
                "with_trimming": with_trimming,
                "total_without_trimming": baseline_total,
                "total_with_trimming": trimmed_total,
                "reduction_percent": round(reduction_pct, 2),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nResults saved to:", output)


if __name__ == "__main__":
    main()
