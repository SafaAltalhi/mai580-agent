"""Compare archived stage-10 Judge scores with isolated stage-10-fix retest.

Usage (from repository root):
    python eval/compare_stage13_fix.py --ids E39 C09 E33
No API calls. No private answers are printed.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parent
PREFIX = 'ee30a78069ab'


def load(path):
    rows = [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ids', nargs='+', default=['E39','C09','E33'])
    p.add_argument('--base', type=Path, default=ROOT/'mai580-stage13-evaluation-local'/f'stage13_judge_final_{PREFIX}.jsonl')
    p.add_argument('--fixed', type=Path, default=ROOT/'mai580-stage13-fix-local'/f'stage13_judge_fix_{PREFIX}.jsonl')
    args = p.parse_args()
    counts = defaultdict(list)
    for row in load(args.base):
        if row.get('version') == 'stage-10' and row.get('case_id') in args.ids and row.get('judge_status') == 'scored':
            counts[(row['case_id'], 'baseline')].append(row['outcome_correct'])
    for row in load(args.fixed):
        if row.get('version') == 'stage-10-fix' and row.get('case_id') in args.ids and row.get('judge_status') == 'scored':
            counts[(row['case_id'], 'fixed')].append(row['outcome_correct'])
    print('Stage-10 baseline vs isolated Stage-10-fix (Judge outcome correctness)')
    print('Case  Baseline          Fixed')
    for ident in args.ids:
        def show(key):
            scores = counts.get((ident, key), [])
            return f'{sum(scores)}/{len(scores)}' if scores else 'NOT SCORED'
        print(f'{ident:<5} {show("baseline"):<17} {show("fixed")}')
    base_scores = sum(sum(counts.get((i, 'baseline'), [])) for i in args.ids)
    fixed_scores = sum(sum(counts.get((i, 'fixed'), [])) for i in args.ids)
    nbase = sum(len(counts.get((i, 'baseline'), [])) for i in args.ids)
    nfixed = sum(len(counts.get((i, 'fixed'), [])) for i in args.ids)
    print(f'Total correct: baseline {base_scores}/{nbase}, fixed {fixed_scores}/{nfixed}')
    if nfixed < len(args.ids)*3: print('WARNING: fixed evaluation incomplete; do not claim improvement yet')
    print('Results are on selected failures, not an unbiased measure of generalization.')


if __name__ == '__main__':
    main()
