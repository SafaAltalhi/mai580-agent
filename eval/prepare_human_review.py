"""Stage 13: Prepare 20 fixed cases × 3 historical versions for human grading.

Manual grading uses ONE frozen repeat (repeat=1) per architecture per case.
Answers/reference text are PRIVATE and this CSV must remain outside Git.
No LLM/API calls. Use --available-only for current pilot answers.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRIVATE_DIR = ROOT.parent / "mai580-stage13-evaluation-local"
SELECTED_CASES = (
    "S01", "S02", "S05", "S10",
    "P01", "P03", "P05", "P06", "P09",
    "C01", "C03", "C08", "C10",
    "E32", "E33", "E35", "E38",
    "A41", "A43", "A45",
)
VERSIONS = ("stage-03", "stage-05", "stage-10")
FIELDS = (
    "case_id", "version", "repeat", "run_status", "case_category",
    "should_abstain", "gold_review_status", "question", "reference_answer",
    "success_criteria", "agent_answer", "observed_nodes", "observed_tools",
    "human_outcome_correct", "human_reference_consistent",
    "human_abstention_correct", "human_comments",
)


def build_rows(cases: dict[str,dict], runs: list[dict], case_ids=SELECTED_CASES, versions=VERSIONS,
               repeat=1, available_only=False) -> list[dict]:
    lookup = {}
    for x in runs:
        key = (x.get("case_id"), x.get("version"), x.get("repeat"))
        if key in lookup:
            raise ValueError(f"Duplicate run {key}")
        lookup[key] = x
    rows = []
    for case_id in case_ids:
        case = cases[case_id]
        for version in versions:
            run = lookup.get((case_id, version, repeat))
            if available_only and not run:
                continue
            record = {field: "" for field in FIELDS}
            record.update({
                "case_id": case_id,
                "version": version,
                "repeat": repeat,
                "run_status": run.get("status", "not_run") if run else "not_run",
                "case_category": case.get("category", ""),
                "should_abstain": str(bool(case.get("should_abstain"))).lower(),
                "gold_review_status": case.get("gold_review_status", ""),
                "question": case["question"],
                "reference_answer": case["reference_answer"],
                "success_criteria": " | ".join(case.get("success_criteria") or []),
                "agent_answer": (run.get("answer", "") if run else ""),
                "observed_nodes": " -> ".join(run.get("nodes", []) if run else []),
                "observed_tools": ", ".join(
                    c.get("name", "") for c in (run.get("executed_tools") or []) if isinstance(c, dict)
                ) if run else "",
            })
            rows.append(record)
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=ROOT / "eval" / "testset.jsonl")
    p.add_argument("--runs", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--available-only", action="store_true")
    args = p.parse_args()
    digest = hashlib.sha256(args.dataset.read_bytes()).hexdigest()
    cases = {x["id"]: x for x in map(json.loads, args.dataset.read_text(encoding="utf-8").splitlines()) if x}
    if len(SELECTED_CASES) != 20 or len(set(SELECTED_CASES)) != 20:
        raise RuntimeError("Manual review requires 20 fixed distinct cases")
    missing = set(SELECTED_CASES) - set(cases)
    if missing:
        p.error(f"Dataset missing review cases {sorted(missing)}")
    path = args.runs or PRIVATE_DIR / f"stage13_runs_{digest[:12]}.jsonl"
    runs = [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]
    for run in runs:
        if run.get("dataset_sha256") != digest:
            p.error("Run dataset hash mismatch")
    output = (args.output or PRIVATE_DIR / f"stage13_human_review_20cases_{digest[:12]}.csv").resolve()
    if output == ROOT.resolve() or ROOT.resolve() in output.parents:
        p.error("Private answer review must be outside the Git repository")
    rows = build_rows(cases, runs, available_only=args.available_only)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} review rows for up to 20 distinct cases: {output}")
    print("Fill only human_* columns with 0/1 (or leave blank if ungraded). Do NOT commit the CSV.")

if __name__ == "__main__":
    main()
