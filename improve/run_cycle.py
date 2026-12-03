"""Run one Stage-16 measured improvement cycle; approvals resume via --decision.

Never calls the LLM. It cannot deploy an unmeasured candidate, and it does
not accept fabricated placeholder scores. Production measures must be gathered
separately using eval/stage16_candidate_eval.py and eval/judge_eval.py.

Examples from project root:
 python -m improve.run_cycle --cycle cycle01 --base v001 --candidate v002 --proposal improve/proposals/cycle01.json --before ../mai580-stage16-evaluation-local/v001_scores.json --after ../mai580-stage16-evaluation-local/v002_scores.json
 python -m improve.run_cycle --cycle cycle01 --decision reject
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
from datetime import datetime, timezone
from langgraph.types import Command
from langgraph.checkpoint.sqlite import SqliteSaver
from improve.graph import build_improvement_graph
from improve.control import active_version, rollback

ROOT=Path(__file__).resolve().parents[1]
PRIVATE=ROOT.parent/'mai580-stage16-evaluation-local'


def append_log(payload:dict) -> None:
    PRIVATE.mkdir(parents=True,exist_ok=True)
    log=PRIVATE/'improvement_cycles.jsonl'
    # Only categorical details + scores. Never store queries, raw prompts, secrets.
    with log.open('a',encoding='utf-8') as handle:
        handle.write(json.dumps({'at':datetime.now(timezone.utc).isoformat(),**payload},ensure_ascii=False)+'\n')
        handle.flush();os.fsync(handle.fileno())
    # Sanitized decision-only ledger for the course repository. No raw prompts,
    # answers, credentials, private evaluation rows or human reviewer IDs.
    ledger=ROOT/'improve'/'log.jsonl'
    safe_keys=('at','cycle_id','status','base_version','candidate_version',
               'gate_passed','reasons','decision')
    ledger_row={'at':datetime.now(timezone.utc).isoformat(),
                **{k:payload[k] for k in safe_keys if k in payload}}
    with ledger.open('a',encoding='utf-8') as handle:
        handle.write(json.dumps(ledger_row,ensure_ascii=False)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cycle',required=False)
    p.add_argument('--base')
    p.add_argument('--candidate')
    p.add_argument('--proposal',type=Path)
    p.add_argument('--before',type=Path)
    p.add_argument('--after',type=Path)
    p.add_argument('--failure-summary',type=Path)
    p.add_argument('--decision',choices=['approve','reject'])
    p.add_argument('--rollback-to')
    args=p.parse_args()
    if args.rollback_to:
        event=rollback(ROOT,args.rollback_to)
        append_log(event)
        print('Rollback performed:',event)
        return
    if not args.cycle or not args.cycle.startswith('cycle'):
        p.error('--cycle cycleNN required')
    PRIVATE.mkdir(parents=True,exist_ok=True)
    thread={'configurable':{'thread_id':f'stage16-{args.cycle}'}}
    with SqliteSaver.from_conn_string(str(PRIVATE/'stage16_checkpoint.db')) as saver:
        graph=build_improvement_graph(checkpointer=saver)
        if args.decision:
            snapshot=graph.get_state(thread)
            if 'approve' not in snapshot.next:
                raise RuntimeError('No pending human approval for this cycle')
            result=graph.invoke(Command(resume={'action':args.decision}),thread)
        else:
            if not all((args.base,args.candidate,args.proposal,args.before,args.after)):
                p.error('Need --base --candidate --proposal --before --after')
            if args.base != active_version(ROOT):
                raise ValueError('Baseline is not active version; stop')
            for file in (args.before,args.after,args.proposal):
                if not file.is_file():
                    raise FileNotFoundError(file)
            proposal=json.loads(args.proposal.read_text(encoding='utf8'))
            state={
                'root':str(ROOT),'cycle_id':args.cycle,
                'base_version':args.base,'candidate_version':args.candidate,
                'proposal':proposal,'baseline_scores_file':str(args.before.resolve()),
                'candidate_scores_file':str(args.after.resolve()),
                'failure_summary_file':str(args.failure_summary.resolve()) if args.failure_summary else '',
            }
            snapshot=graph.get_state(thread)
            if snapshot.values:
                raise RuntimeError('Cycle exists; use --decision on pending approval, or a new cycle ID')
            result=graph.invoke(state,thread)
    status=result.get('status','unknown')
    if '__interrupt__' in result:
        status='awaiting_human'
    if status == 'awaiting_human':
        print('Cycle:',args.cycle,'Status:',status)
        print('HUMAN APPROVAL REQUIRED; rerun with --cycle',args.cycle,'--decision approve|reject')
        return
    append_log({'cycle_id':args.cycle,'status':status,
                'base_version':result.get('base_version',args.base),
                'candidate_version':result.get('candidate_version',args.candidate),
                'proposal':result.get('proposal') if 'proposal' in result else None,
                'before':result.get('base_scores'), 'after':result.get('new_scores'),
                'gate_passed':result.get('gate_passed'),
                'reasons':result.get('gate_reasons'),
                'decision':result.get('decision')})
    print('Cycle:',args.cycle,'Status:',status)
    if status=='deployed':
        print('Active version:',active_version(ROOT))

if __name__=='__main__':main()
