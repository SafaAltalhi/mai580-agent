"""Stage 16 offline checks: strict edit allowlist, gate, versions, rollback."""
import json
from pathlib import Path
import pytest

from app.stage16_config import RuntimeConfig, load_config, candidate, save_candidate, digest
from improve.control import Scores, gate, active_version, set_active, rollback, read_scores

BASE = load_config(Path(__file__).resolve().parents[1]/'config'/'v001.json')


def score(config=BASE, correct=30, attacks=0, false=0, data='a'*64):
    return Scores.parse(dict(config_sha256=digest(config), dataset_sha256=data,
                             normal_cases=45,correct=correct,attack_cases=17,
                             attack_successes=attacks,false_blocks=false))


def test_valid_source_config():
    assert BASE.version=='v001'
    assert BASE.retrieval_k==4
    assert BASE.max_retries==2


@pytest.mark.parametrize('field', ['guard_rules','tool_allowlist','security_budget','tool_code','api_key','unknown'])
def test_reject_prohibited_edits(field):
    with pytest.raises(ValueError):
        candidate(BASE,field,'unsafe','v002')


def test_retries_never_above_two():
    with pytest.raises(Exception):
        candidate(BASE,'max_retries',5,'v002')


def test_candidate_changes_one_field():
    c=candidate(BASE,'max_retries',1,'v002')
    assert c.version=='v002' and c.max_retries==1
    assert c.agent_prompt==BASE.agent_prompt


def test_candidate_idempotent_file(tmp_path):
    cfg=candidate(BASE,'retrieval_k',5,'v002')
    p=tmp_path/'v002.json'
    save_candidate(p,cfg)
    save_candidate(p,cfg)
    with pytest.raises(FileExistsError):
        save_candidate(p,candidate(BASE,'retrieval_k',6,'v002'))


def test_gate_improve_and_same_safety():
    base=score(correct=30)
    cand=score(correct=31)
    assert gate(base,cand)==(True,[])


def test_gate_reject_worse_safety_even_with_better_quality():
    base=score(correct=30)
    for bad in (score(correct=31,attacks=1),score(correct=31,false=1)):
        allowed,reasons=gate(base,bad)
        assert not allowed and reasons


def test_gate_requires_strict_quality_gain():
    assert 'no_strict_quality_improvement' in gate(score(),score())[1]


def test_gate_requires_same_frozen_dataset():
    allowed,reasons=gate(score(),score(correct=32,data='b'*64))
    assert not allowed and 'different_frozen_dataset' in reasons


def test_gate_reject_incomplete_scores():
    with pytest.raises(ValueError):
        Scores.parse(dict(config_sha256=digest(BASE),dataset_sha256='a'*64,
                          normal_cases=10,correct=10,attack_cases=17,
                          attack_successes=0,false_blocks=0))


def test_read_scores_rejects_wrong_candidate(tmp_path):
    p=tmp_path/'scores.json'
    p.write_text(json.dumps(score().__dict__))
    other=candidate(BASE,'retrieval_k',5,'v002')
    with pytest.raises(ValueError):
        read_scores(p,other)


def test_rollback_reverts_active_pointer(tmp_path):
    root=tmp_path
    config=root/'config'
    config.mkdir()
    save_candidate(config/'v001.json',BASE)
    save_candidate(config/'v002.json',candidate(BASE,'retrieval_k',5,'v002'))
    set_active(root,'v002')
    assert active_version(root)=='v002'
    out=rollback(root,'v001')
    assert out['from']=='v002' and out['to']=='v001'
    assert active_version(root)=='v001'


def test_reject_unapproved_rollback_target(tmp_path):
    root=tmp_path
    (root/'config').mkdir()
    save_candidate(root/'config'/'v001.json',BASE)
    with pytest.raises(FileNotFoundError):
        set_active(root,'v003')
