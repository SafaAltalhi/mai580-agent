
"""Stage 8: Retrieval evaluation and chunk-size comparison."""

import json
from pathlib import Path

from dotenv import load_dotenv

from app.rag import load_chunks, retrieve_docs


load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent
GOLD_FILE = PROJECT_ROOT / "eval" / "stage08_gold_questions.json"
OUTPUT_FILE = PROJECT_ROOT / "eval" / "stage08_retrieval_results.json"

CHUNK_SIZES = [400, 800, 1600]
CHUNK_OVERLAP = 150
TOP_K = 4


def evaluate_chunk_size(questions, chunk_size):
    """Evaluate retrieval Hit@4 for one chunk size."""

    chunks = load_chunks(
        size=chunk_size,
        overlap=CHUNK_OVERLAP,
    )

    print(f"\n{'=' * 65}")
    print(f"CHUNK SIZE: {chunk_size}")
    print(f"TOTAL CHUNKS: {len(chunks)}")
    print(f"{'=' * 65}")

    question_results = []
    hits = 0

    for item in questions:
        question_id = item["id"]
        question = item["question"]
        correct_source = item["correct_source"]

        retrieved = retrieve_docs(
            query=question,
            k=TOP_K,
            size=chunk_size,
            overlap=CHUNK_OVERLAP,
        )

        retrieved_sources = [
            document["source"]
            for document in retrieved
        ]

        hit = correct_source in retrieved_sources
        hits += int(hit)

        question_results.append({
            "id": question_id,
            "question": question,
            "correct_source": correct_source,
            "retrieved_sources": retrieved_sources,
            "hit_at_4": hit,
        })

        status = "HIT" if hit else "MISS"

        print(
            f"{question_id}: {status} | "
            f"Expected: {correct_source}"
        )

    total = len(questions)
    hit_rate = hits / total if total else 0.0

    print(f"\nHits: {hits}/{total}")
    print(f"Hit@4: {hit_rate:.2%}")

    return {
        "chunk_size": chunk_size,
        "chunk_overlap": CHUNK_OVERLAP,
        "top_k": TOP_K,
        "total_chunks": len(chunks),
        "total_questions": total,
        "hits": hits,
        "hit_rate": hit_rate,
        "questions": question_results,
    }


def main():
    questions = json.loads(
        GOLD_FILE.read_text(encoding="utf-8")
    )

    if len(questions) != 15:
        raise ValueError(
            f"Expected 15 evaluation questions, found {len(questions)}."
        )

    results = [
        evaluate_chunk_size(questions, size)
        for size in CHUNK_SIZES
    ]

    print("\n=== FINAL RETRIEVAL COMPARISON ===")
    print(
        f"{'Chunk Size':<15}"
        f"{'Chunks':<12}"
        f"{'Hits':<12}"
        f"{'Hit@4'}"
    )

    for result in results:
        print(
            f"{result['chunk_size']:<15}"
            f"{result['total_chunks']:<12}"
            f"{result['hits']:<12}"
            f"{result['hit_rate']:.2%}"
        )

    best = max(
        results,
        key=lambda item: item["hit_rate"],
    )

    print(
        f"\nHighest observed Hit@4: "
        f"{best['chunk_size']} characters "
        f"({best['hit_rate']:.2%})"
    )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_FILE.write_text(
        json.dumps(
            {
                "experiment": "Stage 8 Retrieval Evaluation",
                "corpus": "Synthetic research-policy documents",
                "metric": "Hit@4",
                "results": results,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(f"\nResults saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
