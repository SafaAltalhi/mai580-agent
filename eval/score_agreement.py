"""Stage 13: agreement between independently scored human and LLM judges.

Inputs: private human CSV and private judge JSONL, keyed by (case_id, version, repeat).
Only pairs with valid binary labels are included; this avoids falsely treating
missing scores as zero. Requires >=20 distinct human-scored cases for a final report.
"""
from __future__ import annotations
import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def binary(value):
    if value in (0, 1, "0", "1") and type(value) is not bool:
        return int(value)
    return None


def cohen_kappa(pairs: list[tuple[int,int]]) -> float | None:
    if not pairs:
        return None
    observed = sum(a == b for a, b in pairs) / len(pairs)
    p_h1 = sum(a == 1 for a,b in pairs) / len(pairs)
    p_j1 = sum(b == 1 for a,b in pairs) / len(pairs)
    expected = p_h1*p_j1 + (1-p_h1)*(1-p_j1)
    if expected == 1:
        return None  # Undefined when both raters always assign same category.
    return round((observed-expected)/(1-expected), 4)


def pair_scores(humans: list[dict], judges: list[dict]) -> dict:
    human_index = {}
    judge_index = {}
    for h in humans:
        key = (h.get("case_id"), h.get("version"), str(h.get("repeat")))
        if key in human_index:
            raise ValueError(f"Duplicate human score {key}")
        human_index[key] = h
    for j in judges:
        key = (j.get("case_id"), j.get("version"), str(j.get("repeat")))
        if key in judge_index:
            raise ValueError(f"Duplicate judge result {key}")
        judge_index[key] = j
    pairs = []
    case_ids = set()
    disagreements = []
    for key, h in human_index.items():
        if h.get("run_status") != "completed":
            continue
        j = judge_index.get(key)
        if not j or j.get("judge_status") != "scored":
            continue
        hs, js = binary(h.get("human_outcome_correct")), binary(j.get("outcome_correct"))
        if hs is None or js is None:
            continue
        case_ids.add(key[0])
        pairs.append((hs,js))
        if hs != js:
            disagreements.append({"case_id":key[0], "version":key[1], "repeat":key[2],
                                  "human":hs, "judge":js})
    return {
        "paired_scores":len(pairs),
        "distinct_cases_scored":len(case_ids),
        "meets_20_case_requirement":len(case_ids)>=20,
        "percent_agreement": round(100*sum(a==b for a,b in pairs)/len(pairs), 2) if pairs else None,
        "cohen_kappa":cohen_kappa(pairs),
        "kappa_note":"null means undefined due to zero variance or no paired scores",
        "disagreements":disagreements,
        "warning":"This is provisional until reference answers receive human approval and 20 unique cases are graded" if len(case_ids)<20 else "Reference-answer sign-off still must be checked separately",
    }


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--human",type=Path,required=True)
    p.add_argument("--judge",type=Path,required=True)
    args=p.parse_args()
    with args.human.open(encoding="utf-8-sig",newline="") as f:
        humans=list(csv.DictReader(f))
    judges=[json.loads(s) for s in args.judge.read_text(encoding="utf-8").splitlines() if s.strip()]
    print(json.dumps(pair_scores(humans, judges), indent=2, ensure_ascii=False))

if __name__=="__main__":
    main()
