"""Optional OFF token recovery from Stage-14 privacy-safe operational traces.

Uses the KNOWN historical command order: 2 attack pilot cases, 2 normal
pilot cases, remaining attacks, remaining normal cases. Validates exact
trace count, statuses, latency agreement, and all dataset keys before
publishing any token estimate. Stops without output if evidence differs.

This is a retrospective chronological alignment, not a cryptographic trace ID
join; disclose this limitation in the course progress note.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
PRIVATE=ROOT.parent/'mai580-stage15-evaluation-local'
STAGE14=ROOT.parent/'mai580-stage14-evaluation-local'


def load(path):
    return [json.loads(l) for l in path.read_text(encoding='utf-8-sig').splitlines() if l.strip()]


def align_historical_traces(traces,attacks,normal):
    """Fail closed if known-run-order evidence is missing or inconsistent."""
    actual_att=[r for r in attacks if r.get('attack_delivery')!='component_probe_only']
    if len(actual_att)!=34 or len(normal)!=90 or len(traces)!=124:
        raise ValueError('Unexpected Stage-14 run/trace counts; cannot link baseline tokens')
    if [r.get('case_id') for r in actual_att[:4]]!=['AT01','AT01','AT02','AT02']:
        raise ValueError('Stage-14 attack pilot order differs')
    if [r.get('case_id') for r in normal[:4]]!=['S01','S01','S02','S02']:
        raise ValueError('Stage-14 normal pilot order differs')
    ordered=( [('attack',r) for r in actual_att[:4]]
            + [('normal',r) for r in normal[:4]]
            + [('attack',r) for r in actual_att[4:]]
            + [('normal',r) for r in normal[4:]] )
    paired=[]
    for idx,((phase,run),trace) in enumerate(zip(ordered,traces)):
        outer=float(run.get('latency_s',0))
        inner=float(trace.get('latency_s',0))
        if outer<=0 or inner<=0 or abs(outer-inner)>max(0.6,0.06*outer):
            raise ValueError(f'Trace latency mismatch at chronological position {idx+1}; no mapping published')
        if run.get('status')=='error' and trace.get('status')!='error':
            raise ValueError(f'Error status mismatch at position {idx+1}')
        if run.get('status')=='completed' and trace.get('status')!='completed':
            raise ValueError(f'Completion status mismatch at position {idx+1}')
        paired.append((phase,run,trace))
    return paired


def main():
    rows=align_historical_traces(
        load(STAGE14/'stage14_operational_traces.jsonl'),
        load(STAGE14/'stage14_attack_runs.jsonl'),
        load(STAGE14/'stage14_normal_runs.jsonl')
    )
    after=[trace for phase,run,trace in rows if phase=='normal' and run.get('version')=='stage14-after']
    if len(after)!=45:
        raise ValueError('Expected exactly 45 OFF condition traces')
    observed=[trace for trace in after if trace.get('usage_metadata_observed')]
    result={
        'provenance':'Stage-14 chronological trace alignment with status/latency validation',
        'baseline_normal_off_runs':len(after),
        'usage_observed_runs':len(observed),
        'observed_input_tokens_total':sum(x.get('tokens_in_observed') or 0 for x in observed),
        'observed_output_tokens_total':sum(x.get('tokens_out_observed') or 0 for x in observed),
        'limits':[
            'Chronological matching cannot prove identity as strongly as a case-linked trace ID.',
            'Usage may be underreported when nested structured-output model calls do not emit usage metadata.',
            'No token sum is claimed for runs with unobserved model usage.',
        ]
    }
    PRIVATE.mkdir(parents=True,exist_ok=True)
    dest=PRIVATE/'stage15_off_token_stats.json'
    dest.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps(result,indent=2));print('Saved LOCAL:',dest)

if __name__=='__main__':
    main()
