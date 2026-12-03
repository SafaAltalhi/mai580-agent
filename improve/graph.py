"""Offline controlled proposal -> test -> gate -> human approval -> deployment.

Evidence is read from externally generated REAL measurements. The LLM cannot
fabricate measurement data in this graph, and only a human may deploy.
"""
from __future__ import annotations
import json
from pathlib import Path
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt
from langgraph.checkpoint.memory import InMemorySaver

from app.stage16_config import RuntimeConfig, candidate, digest, load_config, save_candidate
from improve.control import Scores, read_scores, gate, set_active, active_version


class ImprovementState(TypedDict, total=False):
    root: str
    cycle_id: str
    base_version: str
    candidate_version: str
    proposal: dict
    baseline_scores_file: str
    candidate_scores_file: str
    base_scores: dict
    new_scores: dict
    gate_reasons: list[str]
    failure_summary_file: str
    failures: list[dict]
    gate_passed: bool
    decision: str
    status: str


def build_improvement_graph(*, checkpointer=None):
    def collect(state: ImprovementState) -> dict:
        root = Path(state['root']).resolve()
        base = load_config(root / 'config' / f"{state['base_version']}.json")
        scores = read_scores(Path(state['baseline_scores_file']), base)
        history=state.get('failure_summary_file')
        failures=[]
        if history:
            summary=json.loads(Path(history).read_text(encoding='utf8'))
            if not isinstance(summary.get('failed_case_ids'),list):
                raise ValueError('Invalid evaluated failure history')
            failures=[{'case_id':row['case_id'], 'reason':row['reason']}
                      for row in summary['failed_case_ids'] if isinstance(row,dict)]
        return {'base_scores': scores.__dict__, 'failures':failures, 'status':'collected'}

    def propose(state: ImprovementState) -> dict:
        root = Path(state['root']).resolve()
        base = load_config(root / 'config' / f"{state['base_version']}.json")
        payload = state['proposal']
        if set(payload) != {'field','new_value','rationale'}:
            raise ValueError('Proposal must provide exactly field/new_value/rationale')
        if not isinstance(payload['rationale'],str) or len(payload['rationale'].strip()) < 15:
            raise ValueError('Proposal requires a reason grounded in failed cases')
        updated = candidate(base,payload['field'],payload['new_value'],state['candidate_version'])
        save_candidate(root/'config'/f"{updated.version}.json", updated)
        return {'status':'proposed'}

    def test(state: ImprovementState) -> dict:
        # Fail closed if actual measured scores are absent: no fabricated '...'.
        root = Path(state['root']).resolve()
        proposed = load_config(root/'config'/f"{state['candidate_version']}.json")
        scored = read_scores(Path(state['candidate_scores_file']), proposed)
        return {'new_scores':scored.__dict__, 'status':'tested'}

    def decide(state: ImprovementState) -> dict:
        base=Scores.parse(state['base_scores'])
        new=Scores.parse(state['new_scores'])
        allowed,reasons=gate(base,new)
        return {'gate_passed':allowed, 'gate_reasons':reasons,
                'status':'awaiting_human' if allowed else 'rejected_by_gate'}

    def route_gate(state: ImprovementState) -> str:
        return 'approve' if state['gate_passed'] else 'rejected'

    def approve(state: ImprovementState) -> dict:
        reply=interrupt({
            'cycle_id':state['cycle_id'],
            'candidate_version':state['candidate_version'],
            'proposal':state['proposal'],
            'before':state['base_scores'],
            'after':state['new_scores'],
            'question':'Do you authorize activation of this specific measured candidate?'
        })
        # No tool or config side effects can happen before interrupt.
        if not isinstance(reply,dict) or reply.get('action') not in {'approve','reject'}:
            raise ValueError('Human must explicitly approve or reject')
        return {'decision':reply['action'], 'status':'human_'+reply['action']}

    def route_human(state: ImprovementState) -> str:
        return 'deploy' if state.get('decision')=='approve' else 'rejected'

    def deploy(state: ImprovementState) -> dict:
        # A separately verified gate and HUMAN approval must both be present.
        if not state.get('gate_passed') or state.get('decision')!='approve':
            raise PermissionError('No deployment without a passed gate AND human approval')
        root=Path(state['root']).resolve()
        if active_version(root) != state['base_version']:
            raise RuntimeError('Baseline changed while waiting for human approval')
        set_active(root,state['candidate_version'])
        return {'status':'deployed'}

    def rejected(state: ImprovementState) -> dict:
        return {'status':state.get('status','rejected')}

    b=StateGraph(ImprovementState)
    for name,fn in {'collect':collect,'propose':propose,'test':test,'gate':decide,
                    'approve':approve,'deploy':deploy,'rejected':rejected}.items():
        b.add_node(name,fn)
    b.add_edge(START,'collect')
    b.add_edge('collect','propose')
    b.add_edge('propose','test')
    b.add_edge('test','gate')
    b.add_conditional_edges('gate',route_gate,{'approve':'approve','rejected':'rejected'})
    b.add_conditional_edges('approve',route_human,{'deploy':'deploy','rejected':'rejected'})
    b.add_edge('deploy',END)
    b.add_edge('rejected',END)
    return b.compile(checkpointer=checkpointer if checkpointer is not None else InMemorySaver())
