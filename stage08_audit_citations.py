"""Offline audit of MAI580 Stage 8 citation extraction; no OpenAI API calls.

Usage inside mai580-agent:
    python stage08_audit_citations.py

Reads eval/stage08_model_comparison.json and writes an independent audit file;
never overwrites the original experiment or its raw measurements.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "eval" / "stage08_model_comparison.json"
DEST = ROOT / "eval" / "stage08_citation_audit.json"

BRACKET_RE = re.compile(r"\[([^\[\]]+)\]")
FILENAME_RE = re.compile(r"(?<![A-Za-z0-9_.-])([A-Za-z0-9_-]+\.md)(?![A-Za-z0-9_.-])")


def extract_citations(answer: str) -> list[str]:
    """Recognize one or more .md citations per bracket, with optional positions."""
    names = []
    for group in BRACKET_RE.findall(answer):
        names.extend(FILENAME_RE.findall(group))
    return sorted(set(names))


def main() -> None:
    experiment = json.loads(SOURCE.read_text(encoding="utf-8"))
    records = experiment["records"]
    audited = []
    for record in records:
        parsed = extract_citations(record["answer"])
        correct = record["correct_source"] in parsed
        not_retrieved = sorted(set(parsed) - set(record["retrieved_sources"]))
        audited.append({
            "id": record["id"],
            "mode": record["mode"],
            "correct_source": record["correct_source"],
            "original_cited_sources": record["cited_sources"],
            "audited_cited_sources": parsed,
            "original_expected_source_cited": record["expected_source_cited"],
            "audited_expected_source_cited": correct,
            "all_citations_in_retrieved_source_names": not bool(not_retrieved),
            "cited_sources_not_in_retrieval_list": not_retrieved,
        })

    totals = {}
    for mode in ("no_rag", "workflow_rag", "agentic_rag"):
        rows = [x for x in audited if x["mode"] == mode]
        totals[mode] = {
            "count": len(rows),
            "original_expected_source_cited": sum(x["original_expected_source_cited"] for x in rows),
            "audited_expected_source_cited": sum(x["audited_expected_source_cited"] for x in rows),
            "records_changed_by_citation_parser": [x["id"] for x in rows if x["original_expected_source_cited"] != x["audited_expected_source_cited"]],
            "cited_files_outside_retrieved_set": [x["id"] for x in rows if x["cited_sources_not_in_retrieval_list"]],
        }

    DEST.parent.mkdir(parents=True, exist_ok=True)
    DEST.write_text(json.dumps({
        "method": "Offline extraction of .md filenames inside citation brackets. This is NOT a groundedness assessment.",
        "source_file": SOURCE.name,
        "summary": totals,
        "records": audited,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Citation audit saved:", DEST)
    for mode, x in totals.items():
        print(f"{mode}: {x['audited_expected_source_cited']}/{x['count']} cited expected source; corrected questions={x['records_changed_by_citation_parser']}")


if __name__ == "__main__":
    main()
