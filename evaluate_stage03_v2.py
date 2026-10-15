
# Stage 3: Revised classifier evaluation
# Compare against the original baseline on the same 20 questions.

import csv
import json
import sys
from pathlib import Path

from langchain_core.messages import HumanMessage
from app.nodes import classify_v2


DATA_DIR = Path("eval")
DATASET = DATA_DIR / "routing.jsonl"

# Separate output files to preserve baseline results
RESULTS = DATA_DIR / "stage03_v2_results.json"
CONFUSION = DATA_DIR / "stage03_v2_confusion.csv"

LABELS = [
    "paper_info",
    "paper_comparison",
    "ai_concept",
    "research_methods",
    "other",
]


# Load the same 20 manually labeled research questions
questions = [
    json.loads(line)
    for line in DATASET.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

assert len(questions) == 20, "Expected exactly 20 questions."
assert all(q["intent"] in LABELS for q in questions)


# Resume without repeating completed API calls
results = (
    json.loads(RESULTS.read_text(encoding="utf-8"))
    if RESULTS.exists()
    else []
)

completed = {r["id"] for r in results}


# Optional number of questions to test
limit = int(sys.argv[1]) if len(sys.argv) > 1 else len(questions)


# Evaluate the revised classifier
for item in questions[:limit]:

    if item["id"] in completed:
        continue

    predicted = classify_v2({
        "messages": [
            HumanMessage(content=item["text"])
        ]
    })["intent"]

    correct = predicted == item["intent"]

    results.append({
        "id": item["id"],
        "question": item["text"],
        "expected": item["intent"],
        "predicted": predicted,
        "correct": correct,
    })

    # Save after each classification
    RESULTS.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(
        f"{item['id']}: expected={item['intent']}, "
        f"predicted={predicted}, correct={correct}"
    )


# Calculate accuracy on completed predictions
correct_count = sum(r["correct"] for r in results)

accuracy = (
    100 * correct_count / len(results)
    if results
    else 0.0
)

print(f"\nCompleted: {len(results)}/{len(questions)}")
print(f"Routing accuracy so far: {accuracy:.1f}%")


# Generate confusion matrix after all questions are completed
if len(results) == len(questions):

    matrix = {
        expected: {
            predicted: sum(
                r["expected"] == expected
                and r["predicted"] == predicted
                for r in results
            )
            for predicted in LABELS
        }
        for expected in LABELS
    }

    with CONFUSION.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow(
            ["Expected / Predicted"] + LABELS
        )

        for expected in LABELS:
            writer.writerow(
                [expected] +
                [
                    matrix[expected][predicted]
                    for predicted in LABELS
                ]
            )

    print(f"Confusion matrix saved to {CONFUSION}")

    print("\nMisclassified questions:")

    for result in results:
        if not result["correct"]:
            print(
                result["id"],
                result["expected"],
                "->",
                result["predicted"],
            )


print(f"\nResults saved to {RESULTS}")
