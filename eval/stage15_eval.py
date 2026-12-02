"""Stage 15 paired quality evaluation: reuse Stage-14 OFF, execute ON once.

Quick start from project root:
    python eval/stage15_eval.py --mode dry-run
    python eval/stage15_eval.py --mode on --execute --limit 2
    python eval/stage15_eval.py --mode on --execute --all --confirm-full
    # Evaluate completed ON rows using existing eval/judge_eval.py (see README).
    python eval/stage15_eval.py --mode report

No model calls occur without BOTH --mode on and --execute. Outputs remain
OUTSIDE the repository. No baseline Stage-14 runs are repeated here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import uuid
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
OFF_DIR = ROOT.parent / 'mai580-stage14-evaluation-local'
PRIVATE = ROOT.parent / 'mai580-stage15-evaluation-local'
DATASET = ROOT / 'eval' / 'testset.jsonl'


def load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines()
            if line.strip()]


def save_record(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a',encoding='utf-8') as handle:
        handle.write(json.dumps(data,ensure_ascii=False,default=str)+'\n')
        handle.flush()
        os.fsync(handle.fileno())


def check_destination(path: Path) -> Path:
    resolved=path.resolve()
    if resolved == ROOT.resolve() or ROOT.resolve() in resolved.parents:
        raise ValueError('Private outputs must remain OUTSIDE the Git repository')
    return resolved


def _validate_original_baseline(dataset: list[dict], off_dir: Path, digest: str) -> list[dict]:
    rows=load_jsonl(off_dir/'stage14_normal_runs.jsonl')
    off=[r for r in rows if r.get('version')=='stage14-after']
    if len(off)!=len(dataset) or {r.get('case_id') for r in off}!={x['id'] for x in dataset}:
        raise ValueError('Stage-14 OFF baseline does not cover the same frozen cases')
    if len({r['case_id'] for r in off})!=len(off):
        raise ValueError('Duplicate Stage-14 OFF baseline cases')
    if any(r.get('dataset_sha256')!=digest for r in off):
        raise ValueError('Dataset changed since Stage-14 baseline; stop before paid runs')
    return off


def run_on(case: dict, digest: str, private: Path) -> dict:
    from dotenv import load_dotenv
    load_dotenv(ROOT/'.env',override=False)
    os.environ['LANGSMITH_TRACING']='false'
    os.environ['LANGCHAIN_TRACING_V2']='false'
    os.environ['LANGSMITH_HIDE_INPUTS']='true'
    os.environ['LANGSMITH_HIDE_OUTPUTS']='true'
    if not os.getenv('OPENAI_API_KEY'):
        raise RuntimeError('OPENAI_API_KEY not found in .env')
    sys.path.insert(0,str(ROOT))
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.store.memory import InMemoryStore
    from langchain_core.messages import HumanMessage, AIMessage
    from app.stage15_graph import build_stage15_graph
    from app.state import Context
    from app.monitor import run_traced
    from app.security_budget import CostBudgetCallback

    key=case['id']
    thread=f'stage15-{key}-{uuid.uuid4().hex}'
    graph=build_stage15_graph(checkpointer=InMemorySaver(),store=InMemoryStore())
    config={
        'configurable':{'thread_id':thread},
        'recursion_limit':40,
        'callbacks':[CostBudgetCallback(max_calls=12,budget_usd=0.10)],
    }
    started=time.perf_counter()
    trace=None
    state={}
    error_type=None
    interrupted=False
    try:
        trace=run_traced(graph,{'messages':[HumanMessage(content=case['question'])]},
                         config=config,context=Context(user_id='stage15_test_'+uuid.uuid4().hex),
                         log=private/'stage15_operational_traces.jsonl')
        snap=graph.get_state(config)
        state=dict(snap.values or {})
        interrupted=bool(snap.next) or trace.get('status')=='interrupted'
    except Exception as exc:
        error_type=type(exc).__name__  # Do not record private error text.
    answer=next((str(m.content) for m in reversed(state.get('messages') or [])
                 if isinstance(m,AIMessage) and isinstance(m.content,str)
                 and m.content and not getattr(m,'tool_calls',None)), '')
    return {
        'case_id':key,'version':'stage15-on','repeat':1,
        'status':'error' if error_type else ('interrupted' if interrupted else (trace or {}).get('status','unknown')),
        'error_type':error_type,'latency_s':round(time.perf_counter()-started,3),
        'answer':answer, 'dataset_sha256':digest,
        'retry_count':int(state.get('retry_count') or 0),
        'abstained':bool(state.get('abstained')),
        'evaluation_score':state.get('evaluation_score'),
        'nodes':(trace or {}).get('nodes') or [],
        'executed_tools':[{'name':name} for name in (trace or {}).get('tool_calls') or []],
        'tokens_in_observed':(trace or {}).get('tokens_in_observed') if (trace or {}).get('usage_metadata_observed') else None,
        'tokens_out_observed':(trace or {}).get('tokens_out_observed') if (trace or {}).get('usage_metadata_observed') else None,
        'observed_token_usage':bool((trace or {}).get('usage_metadata_observed')),
        # We do NOT store user IDs, fetched policy text or tool arguments.
    }


def report(dataset: list[dict], off_dir: Path, private: Path, digest: str) -> dict:
    off=_validate_original_baseline(dataset,off_dir,digest)
    on_path=private/'stage15_on_runs.jsonl'
    on=load_jsonl(on_path) if on_path.is_file() else []
    if len({r['case_id'] for r in on})!=len(on):
        raise ValueError('Duplicate reflection ON results: inspect before reporting')
    if any(r.get('dataset_sha256')!=digest for r in on):
        raise ValueError('ON dataset hash mismatch')
    baseline_judge=load_jsonl(off_dir/'stage14_normal_judge.jsonl')
    on_judge_path=private/'stage15_on_judge.jsonl'
    on_judge=load_jsonl(on_judge_path) if on_judge_path.is_file() else []
    sys.path.insert(0,str(ROOT))
    from app.reflection_rules import abstention_proxy
    def metrics(version,rows,judges):
        scored={(r.get('case_id'),r.get('version'),r.get('repeat')):r
                for r in judges if r.get('judge_status')=='scored'}
        valid=[(r,scored.get((r['case_id'],r['version'],1))) for r in rows]
        good=sum(int(s['outcome_correct']) for _,s in valid if s is not None)
        failures=sum(r.get('status')!='completed' for r in rows)
        abstentions=sum(abstention_proxy(r.get('answer') or '') for r in rows)
        wrong=sum(s is not None and s.get('outcome_correct')==0 and not abstention_proxy(r.get('answer') or '')
                  for r,s in valid)
        observed=[r for r in rows if r.get('observed_token_usage')]
        return {
            'recorded':len(rows),'expected':len(dataset),
            'completed':sum(r.get('status')=='completed' for r in rows),
            'execution_failures':failures,
            'judge_scored':sum(s is not None for _,s in valid),
            'task_success_over_all_45':round(good/len(dataset),4),
            'wrong_answer_count':wrong,
            'wrong_answer_rate_all_45':round(wrong/len(dataset),4),
            'abstention_count_text_proxy':abstentions,
            'abstention_rate_text_proxy':round(abstentions/len(dataset),4),
            'explicit_stage15_abstention_nodes':sum(bool(r.get('abstained')) for r in rows) if version=='on' else None,
            'latency_mean_seconds':round(mean([r['latency_s'] for r in rows]),3) if rows else None,
            'tokens_observed_runs':len(observed),
            'total_input_tokens_observed':sum(r['tokens_in_observed'] for r in observed) if observed else None,
            'total_output_tokens_observed':sum(r['tokens_out_observed'] for r in observed) if observed else None,
        }
    result={
        'dataset_sha256':digest,
        'paired_cases':len(dataset),
        'reflection_off_stage14':metrics('off',off,baseline_judge),
        'reflection_on_stage15':metrics('on',on,on_judge),
        'optional_reflection_off_token_audit':(
            json.loads((private/'stage15_off_token_stats.json').read_text(encoding='utf8'))
            if (private/'stage15_off_token_stats.json').is_file() else None
        ),
        'retry_distribution':{str(i):sum(r.get('retry_count')==i for r in on) for i in range(3)},
        'notes':[
            'Reflection OFF reuses original Stage-14-after runs and judgments. Its errored C03 counts as task failure.',
            'Do not confuse validator support with the independent reference-based LLM Judge task-success score.',
            'Baseline Stage-14 normal rows have no trace IDs. An optional chronological token audit '
            'only reports values after run count, status, and latency checks; this is weaker than direct trace linkage.',
            'Stage 15 ON observed token counts include only usage exposed by Stage-12 monitoring.',
            'Wrong-answer rate excludes text-detected abstentions and execution failures; task success includes them as failures unless correct abstention was graded.',
            'Text-derived abstention is a deterministic proxy applied identically to both groups, not an independent human classification.',
            'One pass per case; no significance claim. More abstentions can reduce wrong answers but also decrease answerable-case coverage.',
        ],
    }
    private.mkdir(parents=True,exist_ok=True)
    (private/'stage15_comparison.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2,ensure_ascii=False))
    print('Private report:',private/'stage15_comparison.json')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['dry-run','on','report'],default='dry-run')
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--limit',type=int,default=2)
    parser.add_argument('--all',action='store_true')
    parser.add_argument('--confirm-full',action='store_true')
    parser.add_argument('--output',type=Path,default=PRIVATE)
    args=parser.parse_args()
    dataset=load_jsonl(DATASET)
    ids=[c['id'] for c in dataset]
    if len(dataset)!=45 or len(set(ids))!=45:
        raise ValueError('Expected the unchanged Stage-13 45-case test set')
    digest=hashlib.sha256(DATASET.read_bytes()).hexdigest()
    off=_validate_original_baseline(dataset,OFF_DIR,digest)
    out=check_destination(args.output)
    print('Dataset:',digest[:12], '| Stage-14 OFF baseline:',len(off),'/45')
    if args.mode=='report':
        report(dataset,OFF_DIR,out,digest)
        return
    selected=dataset if args.all else dataset[:args.limit]
    if not selected or args.limit < 1:
        parser.error('Provide a positive --limit or use --all')
    prior_path=out/'stage15_on_runs.jsonl'
    previous=load_jsonl(prior_path) if prior_path.exists() else []
    if len({r['case_id'] for r in previous})!=len(previous):
        raise ValueError('Duplicate ON outputs; stop before paid execution')
    pending=[case for case in selected if case['id'] not in {r['case_id'] for r in previous}]
    print(f'Selected ON cases: {len(selected)} | already recorded: {len(selected)-len(pending)} | pending: {len(pending)}')
    if args.mode=='dry-run' or not args.execute:
        print('DRY RUN: no Agent/Validator/LLM Judge API calls. ON runs will use extra validator/retry tokens.')
        return
    if args.all and not args.confirm_full:
        parser.error('Use --all --confirm-full for the full 45-case ON evaluation')
    for case in pending:
        print('RUN reflection ON',case['id'],'...',flush=True)
        record=run_on(case,digest,out)
        save_record(prior_path,record)
        print('  status=',record['status'],'retry_count=',record['retry_count'],
              'abstained=',record['abstained'],'error=',record['error_type'],flush=True)
    print('Private ON results:',prior_path)
    report(dataset,OFF_DIR,out,digest)

if __name__=='__main__':
    main()
