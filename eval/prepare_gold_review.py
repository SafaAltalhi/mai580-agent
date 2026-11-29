"""Stage 13: create a separate frozen-gold sign-off sheet without changing testset hash.

A human reviewer must verify every reference against the supplied corpus (or
accepted conceptual source), then enter 'approved' and their reviewer ID.
This CSV is private and is NEVER automatically approved by this tool.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRIVATE_DIR = ROOT.parent / "mai580-stage13-evaluation-local"
FIELDS = ("dataset_sha256", "case_id", "source_scope", "question", "reference_answer",
          "success_criteria", "gold_source_refs", "initial_status", "decision", "reviewer", "review_notes")


def prepare(rows: list[dict], digest: str) -> list[dict]:
    return [{
        "dataset_sha256": digest,
        "case_id": case["id"],
        "source_scope": case.get("source_scope", ""),
        "question": case["question"],
        "reference_answer": case["reference_answer"],
        "success_criteria": " | ".join(case.get("success_criteria") or []),
        "gold_source_refs": json.dumps(case.get("gold_source_refs") or [], ensure_ascii=False),
        "initial_status": case.get("gold_review_status", ""),
        "decision": "", "reviewer": "", "review_notes": "",
    } for case in rows]


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=ROOT/"eval"/"testset.jsonl")
    p.add_argument("--output", type=Path)
    args=p.parse_args()
    digest=hashlib.sha256(args.dataset.read_bytes()).hexdigest()
    rows=[json.loads(s) for s in args.dataset.read_text(encoding="utf-8").splitlines() if s.strip()]
    out=(args.output or PRIVATE_DIR/f"stage13_gold_signoff_{digest[:12]}.csv").resolve()
    if out==ROOT.resolve() or ROOT.resolve() in out.parents:
        p.error("Sign-off sheet must be outside Git working tree")
    if out.exists():
        p.error(f"File already exists; refusing to overwrite reviewer edits: {out}")
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(prepare(rows,digest))
    print(f"Created {len(rows)} unapproved gold references: {out}")
    print("Human must verify each reference and enter decision=approved and reviewer=<identifier> when warranted.")

if __name__=="__main__":
    main()
