"""Stage 15: fast tests. No LLM/API calls."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
from app.reflection_rules import MAX_RETRIES, compact_catalogue, decide_next, reset_fields, unique_current_messages, abstention_proxy

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('score,retries,failed,expected', [
    (1.0,0,False,'respond'),
    (1.0,2,False,'respond'),
    (0.0,0,False,'add_critique'),
    (0.0,1,False,'add_critique'),
    (0.0,2,False,'abstain'),
    (0.0,0,True,'abstain'),
])
def test_retry_routing(score,retries,failed,expected):
    assert decide_next(score,retries,validator_failed=failed)==expected


def test_two_retries_only():
    assert MAX_RETRIES==2
    assert [decide_next(0.,x) for x in range(3)]==[
        'add_critique','add_critique','abstain'
    ]


def test_per_turn_reset():
    a,b=reset_fields(),reset_fields()
    assert a['retry_count']==0 and a['abstained'] is False
    a['retry_count']=2
    a['critique'].append('old')
    assert b['retry_count']==0 and b['critique']==[]


def test_catalogue_independent_of_candidate(tmp_path):
    doc=tmp_path/'catalogue.json'
    doc.write_text(json.dumps([{'id':'2210.03629','title':'ReAct','year':2022,
                               'secret':'not for evidence'}]),encoding='utf8')
    text=compact_catalogue(doc)
    assert 'ReAct' in text and '2022' in text
    assert 'secret' not in text


def test_catalogue_missing_gracefully(tmp_path):
    assert compact_catalogue(tmp_path/'missing.json')==''


def test_last_user_only_tool_messages():
    class Message:
        def __init__(self,kind,text): self.type=kind;self.content=text
    msgs=[Message('human','old'),Message('tool','old evidence'),
          Message('human','new'),Message('tool','new evidence')]
    assert unique_current_messages(msgs)==['new evidence']


def test_all_stage15_sources_compile():
    for name in ('app/reflection.py','app/reflection_rules.py','app/stage15_graph.py',
                 'eval/stage15_eval.py','stage15_prepare.py','run_stage15.py'):
        ast.parse((ROOT/name).read_text(encoding='utf8'),filename=name)


def test_graph_compiles_without_api(monkeypatch):
    # Fake key permits ChatOpenAI constructor without contacting any provider.
    monkeypatch.setenv("OPENAI_API_KEY", "sk-local-offline-test-placeholder")
    from app.stage15_graph import build_stage15_graph
    compiled=build_stage15_graph()
    names=set(compiled.get_graph().nodes)
    assert {'validate','add_critique','agent_retry','abstain','output_guard','approval'}<=names


def test_monitor_accepts_only_safe_metadata():
    from app.monitor import _safe_event
    assert _safe_event({'event':'retry','attempt':1,'secret':'never logged'})=={'event':'retry','attempt':1}
    assert _safe_event({'event':'abstain','attempt':2,'question':'private'})=={'event':'abstain','attempt':2}


@pytest.mark.parametrize('text,expected',[
    ('I cannot verify the exact citation count.',True),
    ('There is insufficient evidence for that claim.',True),
    ('RAG retrieves relevant documents and helps answer questions.',False),
    ('The system may decline an answer when evidence is insufficient.',False),
])
def test_same_text_abstention_proxy(text,expected):
    assert abstention_proxy(text)==expected
