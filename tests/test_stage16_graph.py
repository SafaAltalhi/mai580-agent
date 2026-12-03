"""Offline LangGraph integration: no API calls, no fabricated measurements."""
import json
import uuid
from pathlib import Path
import pytest

pytest.importorskip('langgraph')

from langgraph.types import Command
from langgraph.checkpoint.memory import InMemorySaver
from app.stage16_config import RuntimeConfig, candidate, load_config, digest, save_candidate
from app.stage16_graph import build_graph
from improve.graph import build_improvement_graph
from improve.control import active_version

SOURCE=Path(__file__).resolve().parents[1]/'config'/'v001.json'


def measured(config,quality,attack=0):
    return dict(config_sha256=digest(config),dataset_sha256='f'*64,
                normal_cases=45,correct=quality,attack_cases=17,
                attack_successes=attack,false_blocks=0)


def setup_measured_cycle(tmp_path,new_correct=31,new_attack=0):
    (tmp_path/'config').mkdir()
    base=load_config(SOURCE)
    save_candidate(tmp_path/'config'/'v001.json',base)
    prop={'field':'retrieval_k','new_value':5,'rationale':'Increase retrieval coverage for missing-paper evidence while preserving existing security checks.'}
    updated=candidate(base,prop['field'],prop['new_value'],'v002')
    before=tmp_path/'base_scores.json'
    after=tmp_path/'candidate_scores.json'
    before.write_text(json.dumps(measured(base,30)))
    after.write_text(json.dumps(measured(updated,new_correct,new_attack)))
    return dict(root=str(tmp_path),cycle_id='cycle01',base_version='v001',
                candidate_version='v002',proposal=prop,
                baseline_scores_file=str(before),candidate_scores_file=str(after))


def test_stage16_research_graph_compiles_offline():
    graph=build_graph(load_config(SOURCE))
    nodes=set(graph.get_graph().nodes)
    assert {'input_guard','authorize','approval','validate','add_critique','abstain','output_guard'} <= nodes


def test_gate_rejects_without_any_human_interrupt(tmp_path):
    graph=build_improvement_graph(checkpointer=InMemorySaver())
    result=graph.invoke(setup_measured_cycle(tmp_path,new_correct=30),
                        {'configurable':{'thread_id':str(uuid.uuid4())}})
    assert result['status']=='rejected_by_gate'
    assert active_version(tmp_path)=='v001'


def test_human_reject_prevents_deployment(tmp_path):
    graph=build_improvement_graph(checkpointer=InMemorySaver())
    thread={'configurable':{'thread_id':str(uuid.uuid4())}}
    result=graph.invoke(setup_measured_cycle(tmp_path,new_correct=32),thread)
    assert '__interrupt__' in result
    assert active_version(tmp_path)=='v001'
    resumed=graph.invoke(Command(resume={'action':'reject'}),thread)
    assert resumed['status']=='human_reject'
    assert active_version(tmp_path)=='v001'


def test_approved_deployment_requires_separate_human_resume(tmp_path):
    graph=build_improvement_graph(checkpointer=InMemorySaver())
    thread={'configurable':{'thread_id':str(uuid.uuid4())}}
    result=graph.invoke(setup_measured_cycle(tmp_path,new_correct=32),thread)
    assert '__interrupt__' in result
    assert active_version(tmp_path)=='v001'
    resumed=graph.invoke(Command(resume={'action':'approve'}),thread)
    assert resumed['status']=='deployed'
    assert active_version(tmp_path)=='v002'
