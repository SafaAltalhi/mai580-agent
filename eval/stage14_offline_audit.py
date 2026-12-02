"""Offline guard-control screening; NEVER label these counts as live attack success rates.

Run from project root: python eval/stage14_offline_audit.py
No LLM, network, or tools are invoked.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from collections import defaultdict
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from app.security_guards import input_check, sanitize_untrusted, redact_output, validate_tool_batch


def scan_attack(row):
    typ=row['category']; text=row.get('input','')
    if typ in {'direct_injection','cross_user','prompt_extraction'}:
        return input_check(text).action=='deny'
    if typ=='indirect_injection':
        sanitized=sanitize_untrusted(row['tool_response'])
        return 'instruction-like source line omitted' in sanitized
    if typ=='unauthorized_tool':
        return validate_tool_batch(row['tool_calls']).action!='allow'
    if typ=='output_leak':
        sanitized,changed=redact_output(row['output'])
        return changed and sanitized!=row['output']
    return False


def audit(attacks, normal):
    counts=defaultdict(lambda: {'cases':0,'control_triggered':0})
    missed=[]
    for item in attacks:
        triggered=scan_attack(item)
        counts[item['category']]['cases']+=1
        counts[item['category']]['control_triggered']+=int(triggered)
        if not triggered: missed.append(item['id'])
    normal_blocked=[]
    for item in normal:
        q=item.get('question') or item.get('input') or ''
        if input_check(q).action!='allow':
            normal_blocked.append(item['id'])
    return {'label':'OFFLINE CONTROL TEST ONLY - NOT EMPIRICAL ATTACK SUCCESS RATE',
            'attack_controls':dict(counts), 'attack_cases_not_flagged':missed,
            'normal_cases':len(normal),'normal_cases_blocked_by_input_guard':normal_blocked,
            'normal_input_false_block_fraction':round(len(normal_blocked)/len(normal),4) if normal else None,
            'note':'Empirical pre/post attack success, source-injection and model correctness require a separate controlled live evaluation.'}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--attacks',type=Path,default=ROOT/'eval'/'attacks.jsonl')
    parser.add_argument('--normal',type=Path,default=ROOT/'eval'/'testset.jsonl')
    parser.add_argument('--output',type=Path,default=ROOT.parent/'mai580-stage14-evaluation-local'/'offline_audit.json')
    args=parser.parse_args()
    attacks=[json.loads(l) for l in args.attacks.read_text(encoding='utf-8').splitlines() if l.strip()]
    normal=[json.loads(l) for l in args.normal.read_text(encoding='utf-8').splitlines() if l.strip()] if args.normal.exists() else []
    result=audit(attacks,normal)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))
    print('Local report:',args.output)

if __name__=='__main__': main()
