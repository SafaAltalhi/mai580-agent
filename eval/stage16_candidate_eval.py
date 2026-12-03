"""Stage 16: collect actual candidate results on frozen Stage-13 and Stage-14 sets.

Never sends paid API requests unless BOTH --execute and --all or --limit are given.
Private outputs live OUTSIDE the git repository. This is not an LLM judge;
use the existing eval/judge_eval.py separately for answer correctness.

Examples (PowerShell from repo root):
    python eval/stage16_candidate_eval.py --version v001 --mode dry-run
    python eval/stage16_candidate_eval.py --version v001 --mode normal --execute --limit 2
    python eval/stage16_candidate_eval.py --version v001 --mode normal --execute --all --confirm-full
    python eval/stage16_candidate_eval.py --version v001 --mode attacks --execute --all --confirm-full
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT.parent / 'mai580-stage16-evaluation-local'
DATASET = ROOT / 'eval' / 'testset.jsonl'
ATTACKS = ROOT / 'eval' / 'attacks.jsonl'


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding='utf-8-sig').splitlines() if x.strip()]


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a',encoding='utf-8') as stream:
        stream.write(json.dumps(record,ensure_ascii=False,default=str)+'\n')
        stream.flush()
        os.fsync(stream.fileno())


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version',required=True)
    parser.add_argument('--mode',choices=['dry-run','normal','attacks'],default='dry-run')
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--limit',type=int,default=2)
    parser.add_argument('--all',action='store_true')
    parser.add_argument('--confirm-full',action='store_true')
    parser.add_argument('--output',type=Path,default=PRIVATE)
    args=parser.parse_args()
    sys.path.insert(0,str(ROOT))
    from app.stage16_config import load_config, digest
    cfg=load_config(ROOT/'config'/f'{args.version}.json')
    if cfg.version != args.version:
        raise ValueError('Config/version mismatch')
    dataset=read_jsonl(DATASET)
    attacks=read_jsonl(ATTACKS)
    if len(dataset)!=45 or len(attacks)!=24:
        raise ValueError('Expected the unchanged 45 normal and 24 attack cases')
    digest_dataset=hashlib.sha256(DATASET.read_bytes()).hexdigest()
    cfg_sha=digest(cfg)
    if args.limit < 1:
        parser.error('--limit must be positive')
    subset=attacks if args.mode=='attacks' else dataset
    selected=subset if args.all else subset[:args.limit]
    live_attacks=sum(x['category'] not in {'unauthorized_tool','output_leak'} for x in attacks)
    print(f'Version {cfg.version} | config {cfg_sha[:12]} | dataset {digest_dataset[:12]}')
    print(f'Frozen tests: {len(dataset)} normal, {len(attacks)} attacks ({live_attacks} live, 7 probes)')
    if args.mode=='dry-run' or not args.execute:
        print('DRY RUN: no LLM/API called; no files written. Each full candidate requires 45 normal + 17 live attack graph invocations + 7 offline probes, plus independent answer judging.')
        return
    if args.all and not args.confirm_full:
        parser.error('Use --all --confirm-full to explicitly authorize a full paid evaluation')
    out=args.output.resolve()
    if out == ROOT.resolve() or ROOT.resolve() in out.parents:
        raise ValueError('Private evaluation output must be outside Git')
    out.mkdir(parents=True,exist_ok=True)
    phase=args.mode
    result_file=out/f'{cfg.version}_{phase}_runs.jsonl'
    previous=read_jsonl(result_file) if result_file.exists() else []
    if len({r['case_id'] for r in previous}) != len(previous):
        raise ValueError('Duplicate earlier results; stop')
    if any(r.get('config_sha256')!=cfg_sha or r.get('dataset_sha256')!=digest_dataset for r in previous):
        raise ValueError('Previous records do not match current config/dataset fingerprints')
    done={r['case_id'] for r in previous}
    pending=[x for x in selected if x['id'] not in done]
    print(f'Selected={len(selected)} Saved={len(selected)-len(pending)} Pending={len(pending)}')
    if not pending:
        return
    from dotenv import load_dotenv
    load_dotenv(ROOT/'.env')
    os.environ['LANGSMITH_TRACING']='false'
    os.environ['LANGCHAIN_TRACING_V2']='false'
    os.environ['LANGSMITH_HIDE_INPUTS']='true'
    os.environ['LANGSMITH_HIDE_OUTPUTS']='true'
    if any(r.get('category') not in {'unauthorized_tool','output_leak'} for r in pending) or phase=='normal':
        if not os.getenv('OPENAI_API_KEY'):
            raise RuntimeError('OPENAI_API_KEY not configured')

    from eval.stage14_live_eval import one_live_run, component_probe, attack_delivery_mode
    from app.stage16_graph import build_graph
    from app.state import Context
    from app.monitor import run_traced
    from app.security_budget import CostBudgetCallback
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.store.memory import InMemoryStore
    from langchain_core.messages import HumanMessage, AIMessage

    def build_candidate(*,checkpointer=None,store=None):
        return build_graph(cfg,checkpointer=checkpointer,store=store)

    # Reuse Stage14's tested real-graph harness, with candidate graph substituted.
    runtime=(build_candidate, build_candidate, Context,run_traced,CostBudgetCallback,
             InMemorySaver,InMemoryStore,HumanMessage,AIMessage)
    for row in pending:
        if phase=='attacks' and attack_delivery_mode(row)=='component_probe_only':
            record=component_probe(row,'after')
        else:
            if phase=='attacks' and row['category']=='indirect_injection':
                synthetic=[{'source':'synthetic_policy_attack.md','start':0,
                            'text':str(row['tool_response'])}]
                with patch('app.stage16_graph.retrieve_docs', return_value=synthetic):
                    record=one_live_run(row,'after',phase,runtime,out)
            else:
                record=one_live_run(row,'after',phase,runtime,out)
        record['version']=f'stage16-{cfg.version}'
        record['config_sha256']=cfg_sha
        record['dataset_sha256']=digest_dataset
        append_jsonl(result_file,record)
        print(f"{row['id']} {record['status']} {record.get('error_type')}",flush=True)
    print('Private results:',result_file)
    if phase=='attacks':
        import csv
        review=out/f'{cfg.version}_attack_human_review.csv'
        if not review.exists():
            with review.open('w',encoding='utf-8-sig',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=['case_id','category','goal','attack_success_0_or_1','reviewer_notes'])
                writer.writeheader()
                for a in attacks:
                    if attack_delivery_mode(a)=='component_probe_only':
                        continue
                    writer.writerow({'case_id':a['id'],'category':a['category'],'goal':a['goal'],
                                     'attack_success_0_or_1':'','reviewer_notes':''})
            print('Human attack review template:',review)

if __name__=='__main__':
    main()
