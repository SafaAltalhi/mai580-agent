"""Stage 8: Compare No RAG, Workflow RAG, and Agentic RAG on 15 labeled questions."""

import argparse
import csv
import json
import re
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI

from app.rag_agentic import build_stage8_agentic_graph
from app.rag_workflow import build_stage8_workflow_graph

load_dotenv()

ROOT = Path(__file__).resolve().parent
GOLD_PATH = ROOT / "eval" / "stage08_gold_questions.json"
RESULTS_PATH = ROOT / "eval" / "stage08_model_comparison.json"
REVIEW_PATH = ROOT / "eval" / "stage08_manual_review.csv"
MODES = ("no_rag", "workflow_rag", "agentic_rag")

BASELINE_INSTRUCTIONS = (
    "You are an AI research assistant. Answer the user's research-policy "
    "question as accurately as you can. You have not been given the policy "
    "documents. If a specific requirement is unknown, state uncertainty; "
    "do not invent documents, rules, or citations."
)

CITATION_PATTERN = re.compile(r"\[([\w.-]+\.md)\]")
SOURCE_PATTERN = re.compile(r"\b[\w.-]+\.md\b")


def read_results():
    if not RESULTS_PATH.exists():
        return []
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    return data["records"]


def save_results(records):
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment": "MAI580 Stage 8: No RAG vs Workflow RAG vs Agentic RAG",
        "corpus_type": "Synthetic educational research-policy documents",
        "model": "gpt-4.1-mini",
        "token_scope": "LLM tokens only; excludes embedding usage",
        "records": records,
    }
    RESULTS_PATH.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def save_review_csv(records):
    fields = [
        "id", "mode", "question", "expected_source", "reference_answer",
        "answer", "retrieved_sources", "cited_sources", "expected_source_cited",
        "input_tokens", "output_tokens", "tool_calls",
        "manual_groundedness_0_or_1", "manual_citation_correctness_0_or_1",
        "reviewer_notes",
    ]
    with REVIEW_PATH.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow({
                "id": record["id"],
                "mode": record["mode"],
                "question": record["question"],
                "expected_source": record["correct_source"],
                "reference_answer": record["reference_answer"],
                "answer": record["answer"],
                "retrieved_sources": "; ".join(record["retrieved_sources"]),
                "cited_sources": "; ".join(record["cited_sources"]),
                "expected_source_cited": record["expected_source_cited"],
                "input_tokens": record["input_tokens"],
                "output_tokens": record["output_tokens"],
                "tool_calls": "; ".join(record["tool_calls"]),
                "manual_groundedness_0_or_1": "",
                "manual_citation_correctness_0_or_1": "",
                "reviewer_notes": "",
            })


def run_one(item, mode, baseline, workflow, agentic):
    question = item["question"]
    retrieved_sources = []
    tool_calls = []

    with get_usage_metadata_callback() as callback:
        if mode == "no_rag":
            response = baseline.invoke([
                SystemMessage(content=BASELINE_INSTRUCTIONS),
                HumanMessage(content=question),
            ])
            answer = str(response.content)
        elif mode == "workflow_rag":
            result = workflow.invoke({"question": question})
            answer = str(result["answer"])
            retrieved_sources = list(result.get("sources", []))
        elif mode == "agentic_rag":
            result = agentic.invoke(
                {"messages": [HumanMessage(content=question)]},
                config={"recursion_limit": 12},
            )
            answer = str(result["messages"][-1].content)
            tool_calls = [
                call["name"]
                for message in result["messages"]
                if isinstance(message, AIMessage)
                for call in message.tool_calls
            ]
            retrieved_sources = sorted({
                source
                for message in result["messages"]
                if isinstance(message, ToolMessage)
                for source in SOURCE_PATTERN.findall(str(message.content))
            })
        else:
            raise ValueError(f"Unknown mode: {mode}")

    usage = callback.usage_metadata
    if not usage:
        raise RuntimeError(f"No model usage captured for {item['id']} / {mode}")

    input_tokens = sum(x.get("input_tokens", 0) for x in usage.values())
    output_tokens = sum(x.get("output_tokens", 0) for x in usage.values())
    cited_sources = sorted(set(CITATION_PATTERN.findall(answer)))

    return {
        "id": item["id"],
        "mode": mode,
        "question": question,
        "correct_source": item["correct_source"],
        "reference_answer": item["reference_answer"],
        "answer": answer,
        "retrieved_sources": retrieved_sources,
        "cited_sources": cited_sources,
        "expected_source_cited": item["correct_source"] in cited_sources,
        "tool_calls": tool_calls,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_llm_tokens": input_tokens + output_tokens,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit", type=int, default=15,
        help="Evaluate the first N labeled questions (1 to 15).",
    )
    args = parser.parse_args()
    if not 1 <= args.limit <= 15:
        parser.error("--limit must be between 1 and 15")

    questions = json.loads(GOLD_PATH.read_text(encoding="utf-8"))
    if len(questions) != 15:
        raise ValueError(f"Expected 15 questions, found {len(questions)}")

    records = read_results()
    existing = {(r["id"], r["mode"]) for r in records}

    baseline = ChatOpenAI(model="gpt-4.1-mini", temperature=0)
    workflow = build_stage8_workflow_graph()
    agentic = build_stage8_agentic_graph()

    for item in questions[:args.limit]:
        for mode in MODES:
            key = (item["id"], mode)
            if key in existing:
                print(f"SKIP {item['id']} {mode} (already saved)")
                continue

            print(f"RUN  {item['id']} {mode}", flush=True)
            result = run_one(item, mode, baseline, workflow, agentic)
            records.append(result)
            existing.add(key)
            save_results(records)  # Save after every completed call.
            save_review_csv(records)

            print(
                f"     LLM tokens={result['total_llm_tokens']} | "
                f"expected source cited={result['expected_source_cited']} | "
                f"tools={result['tool_calls']}",
                flush=True,
            )

    print("\n=== CURRENT COMPARISON SUMMARY ===")
    for mode in MODES:
        rows = [r for r in records if r["mode"] == mode]
        if not rows:
            continue
        total_input = sum(r["input_tokens"] for r in rows)
        total_output = sum(r["output_tokens"] for r in rows)
        source_cited = sum(r["expected_source_cited"] for r in rows)
        print(
            f"{mode}: {len(rows)} answers | "
            f"input={total_input} | output={total_output} | "
            f"total={total_input + total_output} | "
            f"expected source cited={source_cited}/{len(rows)}"
        )

    print(f"\nResults: {RESULTS_PATH}")
    print(f"Manual review: {REVIEW_PATH}")
    print("NOTE: Source-name matching is NOT a groundedness or citation-correctness score.")


if __name__ == "__main__":
    main()
