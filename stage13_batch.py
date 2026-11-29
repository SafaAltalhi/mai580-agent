"""Stage 13 batched orchestration (offline status; gated paid execution).

This script does not certify gold references, does not fabricate human scores,
and does not change the frozen evaluation dataset or historical worktrees.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
IDS = ("stage-03", "stage-05", "stage-10")
HUMAN_COLUMNS = (
    "human_outcome_correct", "human_reference_consistent",
    "human_abstention_correct", "human_comments",
)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def selected_signoff(private_dir: Path, digest: str) -> Path:
    preferred = private_dir / f"stage13_gold_signoff_{digest[:12]}_reviewed.csv"
    existing = private_dir / f"stage13_gold_signoff_{digest[:12]}.csv"
    return preferred if preferred.is_file() else existing


def status(dataset: Path, private_dir: Path) -> tuple[dict, list[dict]]:
    digest = fingerprint(dataset)
    cases = read_jsonl(dataset)
    by_id = {c["id"]: c for c in cases}
    if len(cases) != 45 or len(by_id) != 45:
        raise ValueError("Expected exactly 45 unique frozen cases; do not alter dataset")
    signoff = selected_signoff(private_dir, digest)
    gold = read_csv(signoff)
    approved = set()
    if gold:
        if len(gold) != 45 or {r.get("case_id") for r in gold} != set(by_id):
            raise ValueError("Signoff CSV does not contain exactly the 45 case IDs")
        for row in gold:
            if row.get("dataset_sha256") != digest:
                raise ValueError("Signoff CSV hash does not match frozen testset")
            if row.get("decision", "").strip().lower() == "approved" and row.get("reviewer", "").strip():
                approved.add(row["case_id"])
    runs_path = private_dir / f"stage13_runs_{digest[:12]}.jsonl"
    judge_path = private_dir / f"stage13_judge_final_{digest[:12]}.jsonl"
    runs = read_jsonl(runs_path)
    judges = read_jsonl(judge_path)
    run_keys = {(r.get("version"), str(r.get("repeat")), r.get("case_id")) for r in runs}
    scored = [r for r in judges if r.get("judge_status") == "scored"]
    scored_keys = {(r.get("version"), str(r.get("repeat")), r.get("case_id")) for r in scored}
    review_path = private_dir / f"stage13_human_review_20cases_EXPANDED.csv"
    baseline_path = private_dir / f"stage13_human_review_20cases_{digest[:12]}_normalized.csv"
    humans = read_csv(review_path if review_path.exists() else baseline_path)
    binary = lambda x: str(x).strip() in ("0", "1")
    graded = [h for h in humans if binary(h.get("human_outcome_correct", ""))]
    info = dict(digest=digest, dataset=dataset, private_dir=private_dir,
                approved=len(approved), pending_ids=sorted(set(by_id)-approved),
                signoff=signoff, runs_path=runs_path, judge_path=judge_path,
                runs=len(run_keys), judges=len(scored_keys),
                human_rows=len(graded), human_cases=len({h.get('case_id') for h in graded}))
    return info, cases


def ensure_gold(info: dict) -> None:
    if info["pending_ids"]:
        raise SystemExit(f"STOP: {len(info['pending_ids'])} gold references are not human-approved. Review them before paid evaluation. First pending: {', '.join(info['pending_ids'][:12])}")


def run_process(args: list[str], root: Path) -> None:
    print("Executing:", " ".join(args), flush=True)
    subprocess.run(args, cwd=root, check=True)


def human_sheet(info: dict, cases: list[dict], output: Path | None) -> None:
    sys.path.insert(0, str(ROOT / "eval"))
    from prepare_human_review import SELECTED_CASES, VERSIONS, FIELDS, build_rows
    by_id = {r["id"]: r for r in cases}
    runs = read_jsonl(info["runs_path"])
    for r in runs:
        if r.get("dataset_sha256") != info["digest"]:
            raise ValueError("Run hash mismatch; cannot generate human sheet")
    rows = build_rows(by_id, runs, case_ids=SELECTED_CASES, versions=VERSIONS)
    if len(rows) != 60:
        raise ValueError("Expected 20 fixed cases × 3 historical versions")
    target = output or info["private_dir"] / "stage13_human_review_20cases_EXPANDED.csv"
    if ROOT.resolve() in target.resolve().parents:
        raise ValueError("Human review file must stay outside the Git project")
    existing = read_csv(target)
    if not existing:
        existing = read_csv(info["private_dir"] / f"stage13_human_review_20cases_{info['digest'][:12]}_normalized.csv")
    index = {(x.get("case_id"), x.get("version"), str(x.get("repeat"))): x for x in existing}
    for row in rows:
        saved = index.get((row["case_id"], row["version"], str(row["repeat"])))
        if saved:
            for key in HUMAN_COLUMNS:
                row[key] = saved.get(key) or ""
    target.parent.mkdir(parents=True, exist_ok=True)
    # Atomic write prevents corrupting prior grades if a generation fails.
    tmp = target.with_name(target.name + ".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=FIELDS)
        writer.writeheader(); writer.writerows(rows)
    tmp.replace(target)
    available = sum(x["run_status"] == "completed" for x in rows)
    scored = sum(x["human_outcome_correct"].strip() in ("0","1") for x in rows)
    print(f"Review sheet: {target}\n60 rows / 20 distinct cases, available agent answers: {available}, preserved human grades: {scored}")
    print("Review answers independently; enter human_* scores. Never commit this private file.")


def aggregate(info: dict) -> None:
    rows = read_jsonl(info["runs_path"])
    scored = read_jsonl(info["judge_path"])
    # Only the latest scored result per key; judge retries should replace failed records.
    by_score = {(r.get("case_id"),r.get("version"),r.get("repeat")): r for r in scored if r.get("judge_status")=="scored"}
    report = {"dataset_sha256": info["digest"], "versions": {}, "total_runs": len(rows),
              "total_judge_scores": len(by_score), "final_full_comparison": False}
    for version in IDS:
        vrows = [r for r in rows if r.get("version") == version]
        vjudges = [r for r in by_score.values() if r.get("version") == version]
        lat = [float(x["latency_s"]) for x in vrows if x.get("status")=="completed" and isinstance(x.get("latency_s"), (float,int))]
        per_rep = {}
        for rep in (1,2,3):
            subset = [j for j in vjudges if j.get("repeat") == rep and j.get("outcome_correct") in (0,1)]
            per_rep[str(rep)] = round(statistics.mean(j["outcome_correct"] for j in subset),4) if subset else None
        rep_values = [x for x in per_rep.values() if x is not None]
        failures = Counter(j.get("failure_category","unknown") for j in vjudges if j.get("outcome_correct")==0)
        obs = {
            "runs": len(vrows), "completed": sum(r.get('status')=='completed' for r in vrows),
            "scored": len(vjudges), "mean_latency_s": round(statistics.mean(lat),3) if lat else None,
            "latency_std_s": round(statistics.stdev(lat),3) if len(lat)>1 else None,
            "accuracy_per_repeat": per_rep,
            "accuracy_mean_over_repeats": round(statistics.mean(rep_values),4) if rep_values else None,
            "accuracy_repeat_std": round(statistics.stdev(rep_values),4) if len(rep_values)>1 else None,
            "failure_categories": dict(failures),
        }
        report["versions"][version]=obs
    report["final_full_comparison"] = all(v["runs"] == 135 and v["scored"] == 135 for v in report["versions"].values())
    output = info["private_dir"] / "stage13_batch_metrics.json"
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("Saved local metrics:",output)
    if not report['final_full_comparison']:
        print("PRELIMINARY: incomplete case/repeat coverage; not a final 45×3×3 comparison.")
    print("The metrics do not validate source grounding or tool selection; human trajectory audit remains necessary.")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("status", "run", "judge", "human-sheet", "summary"))
    p.add_argument("--execute-paid", action="store_true", help="Required for paid agent/judge calls")
    p.add_argument("--dataset", type=Path, default=ROOT/"eval"/"testset.jsonl")
    p.add_argument("--private-dir", type=Path, default=ROOT.parent/"mai580-stage13-evaluation-local")
    p.add_argument("--human-output", type=Path, default=None)
    args=p.parse_args()
    info,cases=status(args.dataset.resolve(), args.private_dir.resolve())
    print(f"Dataset: {info['digest'][:12]} | gold approved: {info['approved']}/45 | agent runs: {info['runs']}/405 | judge scores: {info['judges']}/405 | human cases graded: {info['human_cases']}/20")
    print("Gold signoff:", info["signoff"])
    if args.mode == "status":
        if info['pending_ids']:
            print("Pending reference IDs:", ', '.join(info['pending_ids']))
        return 0
    if args.mode in ("run", "judge"):
        ensure_gold(info)
        if not args.execute_paid:
            raise SystemExit("No paid calls executed. Add --execute-paid only after you have reviewed all gold references and accepted API costs.")
        if args.mode == "run":
            run_process([sys.executable, str(ROOT/"eval"/"run_eval.py"), "--execute", "--all", "--repeats", "3", "--confirm-full"], ROOT)
        else:
            if info["runs"] != 405:
                raise SystemExit(f"STOP: only {info['runs']}/405 agent records present; complete the full run before judging all")
            run_process([sys.executable, str(ROOT/"eval"/"judge_eval.py"), "--execute", "--limit", "500", "--confirm-many", "--gold-signoff", str(info["signoff"])], ROOT)
    elif args.mode == "human-sheet":
        human_sheet(info, cases, args.human_output.resolve() if args.human_output else None)
    elif args.mode == "summary":
        aggregate(info)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
