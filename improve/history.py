"""Extract a privacy-light failure summary from previous evaluated runs.

No content/answer text is written. Uses records and judge outcomes from Stage 15.
"""
from __future__ import annotations
import argparse
import json
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
PREVIOUS=ROOT.parent/'mai580-stage15-evaluation-local'
PRIVATE=ROOT.parent/'mai580-stage16-evaluation-local'


def load_jsonl(p:Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding='utf-8-sig').splitlines() if x.strip()]


def extract(runs:list[dict],judgements:list[dict]) -> dict:
    scored={(j.get('case_id'),j.get('version')):j for j in judgements
            if j.get('judge_status')=='scored'}
    failed=[]
    groups=Counter()
    for row in runs:
        ident=row['case_id']
        status=row.get('status','unknown')
        if status!='completed':
            category='execution_error'
        else:
            judge=scored.get((ident,row.get('version')))
            if not judge:
                category='not_judged'
            elif judge.get('outcome_correct')==0:
                category=str(judge.get('failure_category') or 'incorrect_answer')
            else:
                continue
        failed.append({'case_id':ident,'reason':category})
        groups[category]+=1
    return {'source':'Stage15 evaluated history', 'failed_case_count':len(failed),
            'failure_categories':dict(groups), 'failed_case_ids':failed}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--runs',type=Path,default=PREVIOUS/'stage15_on_runs.jsonl')
    p.add_argument('--judges',type=Path,default=PREVIOUS/'stage15_on_judge.jsonl')
    p.add_argument('--output',type=Path,default=PRIVATE/'history_summary.json')
    args=p.parse_args()
    out=args.output.resolve()
    if out==ROOT.resolve() or ROOT.resolve() in out.parents:
        raise ValueError('History summaries must remain outside the Git repository')
    results=extract(load_jsonl(args.runs),load_jsonl(args.judges))
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(results,indent=2)+'\n',encoding='utf8')
    print('Failed evaluated cases:',results['failed_case_count'])
    print('Failure categories:',results['failure_categories'])
    print('Private summary:',out)

if __name__=='__main__':main()
