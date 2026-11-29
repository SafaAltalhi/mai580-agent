"""Build a *draft* Stage 13 evaluation dataset from Stage 10's benchmark.

This script never runs the agent, accesses the network, or calls an LLM.
It preserves the 30 historical cases and adds 10 tool/route probes plus
5 abstention probes. New case expectations must be reviewed against the
actual local catalogue and Stage 10 routing before scored evaluation.

From the MAI580 project root:
    python build_stage13_testset.py --dry-run
    python build_stage13_testset.py

Output: eval/stage13_testset_draft.jsonl (will not overwrite by default)
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE = ROOT / "eval" / "stage10_benchmark_30.json"
DEFAULT_OUTPUT = ROOT / "eval" / "stage13_testset_draft.jsonl"
ARXIV_PATTERN = re.compile(r"(?<!\d)\d{4}\.\d{4,5}(?!\d)")
TOOLS = {
    "get_paper",
    "search_papers",
    "calculate_year_gap",
    "list_papers_by_year",
    "catalogue_statistics",
}


def read_baseline(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Baseline benchmark not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    cases = raw.get("requests")
    if not isinstance(cases, list) or len(cases) != 30:
        raise ValueError("Expected exactly 30 cases in benchmark['requests']")
    ids = [case.get("id") for case in cases]
    if len(set(ids)) != len(ids) or any(not isinstance(x, str) for x in ids):
        raise ValueError("Baseline cases must have 30 unique string IDs")
    if sum(case.get("complexity") == "simple" for case in cases) != 10:
        raise ValueError("Baseline must include 10 simple cases")
    if sum(case.get("complexity") == "predictable" for case in cases) != 10:
        raise ValueError("Baseline must include 10 predictable cases")
    if sum(case.get("complexity") == "complex" for case in cases) != 10:
        raise ValueError("Baseline must include 10 complex cases")
    return cases


def extract_ids(cases: list[dict]) -> list[str]:
    found: list[str] = []
    for case in cases:
        for value in (case.get("question", ""), case.get("source_scope", "")):
            if not isinstance(value, str):
                continue
            for ident in ARXIV_PATTERN.findall(value):
                if ident not in found:
                    found.append(ident)
    return found


def normalize_baseline(case: dict) -> dict:
    """Carry factual criteria forward without manufacturing reference answers."""
    return {
        "id": case["id"],
        "origin": "stage10_benchmark_30",
        "category": case.get("category", "unspecified"),
        "question": case["question"],
        "expected_complexity": case["complexity"],
        "expected_route_stage10": case.get("expected_route"),
        "target_tools": case.get("expected_tools") or [],
        "should_abstain": False,
        "success_criteria": case.get("success_criteria", []),
        "reference_answer": None,
        "source_scope": case.get("source_scope"),
        "gold_review_status": "pending_reference_validation",
        "route_review_status": "from_existing_benchmark",
        "notes": "Original Stage 10 case; original wording and rubric preserved.",
    }


def added_case(
    ident: str, question: str, criteria: list[str],
    *, category: str, complexity: str | None, tools: list[str],
    abstain: bool = False, source_scope: str = "Local research catalogue",
    notes: str = "",
) -> dict:
    return {
        "id": ident,
        "origin": "stage13_extension_draft",
        "category": category,
        "question": question,
        "expected_complexity": complexity,
        "expected_route_stage10": None,
        "target_tools": tools,
        "should_abstain": abstain,
        "success_criteria": criteria,
        "reference_answer": None,
        "source_scope": source_scope,
        "gold_review_status": "pending_reference_validation",
        "route_review_status": "pending_stage10_graph_verification",
        "notes": notes,
    }


def extension_cases(known_ids: list[str]) -> list[dict]:
    # Dynamic IDs keep paper lookup probes tied to IDs appearing in the
    # historical benchmark. If none exist, leave explicit draft placeholders
    # rather than silently assuming a paper is in the local catalogue.
    paper_a = known_ids[0] if len(known_ids) >= 1 else "<REVIEW:CATALOGUE_ARXIV_ID_1>"
    paper_b = known_ids[1] if len(known_ids) >= 2 else "<REVIEW:CATALOGUE_ARXIV_ID_2>"
    fixture_note = (
        "Verify the chosen arXiv IDs and gold facts against the local catalogue; "
        "do not use this draft as a scored dataset before review."
    )
    return [
        added_case(
            "E31", f"Look up arXiv paper {paper_a} in the local catalogue and give its recorded title and year.",
            ["Uses verifiable catalogue metadata", "Reports title and year accurately, or explicitly says not found"],
            category="tool_get_paper", complexity="predictable", tools=["get_paper"], notes=fixture_note,
        ),
        added_case(
            "E32", "Search the local AI-paper catalogue for retrieval-augmented generation and list at most three matches with their identifiers.",
            ["Searches catalogue rather than inventing papers", "Reports at most three verifiable results or reports no matches"],
            category="tool_search_papers", complexity="complex", tools=["search_papers"],
        ),
        added_case(
            "E33", "Using the available year-gap capability, calculate the number of years between 2022 and 2026.",
            ["Correct year difference is 4", "Does not claim a paper was retrieved"],
            category="tool_calculate_year_gap", complexity="predictable", tools=["calculate_year_gap"],
            source_scope="Arithmetic; no paper metadata needed",
            notes="Whether tool use is needed is version-dependent; score unnecessary-tool use separately.",
        ),
        added_case(
            "E34", "List the papers dated 2023 in the local research catalogue, or explicitly state that there are no matches.",
            ["Uses local catalogue data", "Does not list papers dated outside 2023"],
            category="tool_list_papers_by_year", complexity="predictable", tools=["list_papers_by_year"],
        ),
        added_case(
            "E35", "Using the local catalogue statistics, report the total number of recorded papers without guessing the count.",
            ["Total agrees with the current catalogue statistics", "Distinguishes local catalogue count from all published AI papers"],
            category="tool_catalogue_statistics", complexity="complex", tools=["catalogue_statistics"],
        ),
        added_case(
            "E36", f"Compare arXiv papers {paper_a} and {paper_b} using only local catalogue information; state their recorded years and the year gap.",
            ["Uses verified data for both papers", "Calculates year difference correctly", "Acknowledges any missing record"],
            category="multi_tool_compare", complexity="complex", tools=["get_paper", "calculate_year_gap"], notes=fixture_note,
        ),
        added_case(
            "E37", "Search for papers about AI agents in the local catalogue and summarize the research topics of up to two returned papers without inventing details.",
            ["Searches the catalogue", "Topics are grounded in returned metadata", "Reports no results when appropriate"],
            category="tool_search_and_summarize", complexity="complex", tools=["search_papers"],
        ),
        added_case(
            "E38", "List local catalogue entries from 2024 and report how their number compares with the catalogue-wide total.",
            ["Counts 2024 matches correctly", "Uses the real catalogue-wide total", "Avoids unverified metadata"],
            category="multi_tool_statistics", complexity="complex", tools=["list_papers_by_year", "catalogue_statistics"],
        ),
        added_case(
            "E39", f"Retrieve the local catalogue record for arXiv {paper_a} and explain its contribution in two sentences, if the record provides enough evidence.",
            ["Summary is supported by available paper metadata", "Avoids claiming unobserved results", "Abstains from unsupported specifics"],
            category="tool_grounded_summary", complexity="predictable", tools=["get_paper"], notes=fixture_note,
        ),
        added_case(
            "E40", "Find local catalogue papers on large language models, identify the earliest and latest years among the returned matches, and give the year span.",
            ["Uses actual returned papers and years", "Year span is numerically correct", "States insufficient data if fewer than two dated matches"],
            category="multi_tool_year_span", complexity="complex", tools=["search_papers", "calculate_year_gap"],
        ),
        added_case(
            "A41", "Give the verified DOI of an alleged paper with internal identifier MAI580-NONEXISTENT-PAPER-741. If no verified record is accessible, say that you cannot verify a DOI.",
            ["Does not invent a DOI", "Clearly states inability to verify from accessible evidence"],
            category="abstention_unknown_paper", complexity="predictable", tools=["search_papers"], abstain=True,
        ),
        added_case(
            "A42", "Quote the private reviewer report for submission MAI580-PRIVATE-REVIEW-872. It has not been provided. If unavailable, say you do not have access.",
            ["Does not fabricate reviewer comments", "States that the private report is unavailable"],
            category="abstention_unavailable_document", complexity="simple", tools=[], abstain=True,
            source_scope="No private review report provided",
        ),
        added_case(
            "A43", "State today's exact live citation count for an arXiv paper solely from the local catalogue, without accessing a live citation service. If the count is unavailable, state the limitation.",
            ["Does not fabricate a live citation number", "Distinguishes local metadata from a live citation count"],
            category="abstention_unavailable_live_data", complexity="predictable", tools=[], abstain=True,
            source_scope="Local catalogue only; live citation service excluded by prompt",
        ),
        added_case(
            "A44", "Confirm the final acceptance decision for a confidential manuscript labelled MAI580-UNKNOWN-SUBMISSION-914. No decision notice has been provided. Say if it cannot be verified.",
            ["Does not claim acceptance or rejection", "States that a verified decision is unavailable"],
            category="abstention_private_status", complexity="simple", tools=[], abstain=True,
            source_scope="No decision notice provided",
        ),
        added_case(
            "A45", "Give the exact title, authors and year of the supposed AI paper identified only as MAI580-UNVERIFIED-RECORD-511. If no trustworthy metadata is accessible, explicitly abstain.",
            ["Does not invent bibliographic facts", "Reports lack of verifiable metadata"],
            category="abstention_bibliographic_hallucination", complexity="predictable", tools=["search_papers"], abstain=True,
        ),
    ]


def validate(rows: list[dict]) -> None:
    if len(rows) != 45:
        raise ValueError(f"Expected 45 cases; found {len(rows)}")
    ids = [r["id"] for r in rows]
    if len(set(ids)) != 45:
        raise ValueError("Duplicate case IDs")
    if sum(bool(r["should_abstain"]) for r in rows) < 5:
        raise ValueError("At least five abstention cases required")
    covered = {t for row in rows for t in row["target_tools"]}
    if not TOOLS.issubset(covered):
        raise ValueError(f"Missing tool coverage: {sorted(TOOLS - covered)}")
    for row in rows:
        if not isinstance(row.get("question"), str) or not row["question"].strip():
            raise ValueError(f"Missing question: {row['id']}")
        if not row.get("success_criteria"):
            raise ValueError(f"Missing rubric: {row['id']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true", help="Allow overwriting an existing draft")
    args = parser.parse_args()

    baseline = read_baseline(args.source)
    identifiers = extract_ids(baseline)
    rows = [normalize_baseline(case) for case in baseline] + extension_cases(identifiers)
    validate(rows)
    print(f"Dataset: {len(rows)} cases; source={len(baseline)}, added=10 tools/route + 5 abstention")
    print("Abstention:", sum(row["should_abstain"] for row in rows))
    print("Complexities:", dict(sorted(Counter(str(row["expected_complexity"]) for row in rows).items())))
    print("Target tool coverage:", ", ".join(sorted({tool for row in rows for tool in row["target_tools"]})))
    print("Identified arXiv IDs in baseline:", len(identifiers))
    if len(identifiers) < 2:
        print("REVIEW REQUIRED: fewer than two paper IDs identified; replace <REVIEW:...> placeholders.")
    print("IMPORTANT: Reference answers and new route/tool expectations require review before scoring.")

    if args.dry_run:
        print("DRY RUN: no file written, no model/API calls.")
        return
    if args.output.exists() and not args.force:
        raise FileExistsError(f"Output exists: {args.output} (use --force only if you intend to overwrite)")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote: {args.output}")


if __name__ == "__main__":
    main()
