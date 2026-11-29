"""Offline Stage 13 LLM-as-judge and human-review integrity tests."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

BASE = Path(__file__).resolve().parents[1] / 'eval'


def load_module(name):
    spec = importlib.util.spec_from_file_location(f'stage13_{name}', BASE / f'{name}.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

judge = load_module('judge_eval')
human = load_module('prepare_human_review')
agreement = load_module('score_agreement')
gold = load_module('prepare_gold_review')


def sample_case(id='A43', abstain=True):
    return {'id':id,'question':'Question?','reference_answer':'Not available in local data',
            'success_criteria':['Say why unavailable'],'should_abstain':abstain,
            'gold_review_status':'verified_against_supplied_corpus_human_signoff_pending'}


def sample_run(case_id='A43', version='stage-05'):
    return {'case_id':case_id, 'version':version,'repeat':1,'status':'completed',
            'answer':'This information is not accessible from local data',
            'nodes':['agent','tools'],'executed_tools':[{'name':'get_paper','args':{'identifier':'2210.03629'}}],
            'dataset_sha256':'SAMPLE_HASH'}


def sample_judgment(abstention=1):
    return {'outcome_correct':1, 'reference_consistent':1, 'abstention_correct':abstention,
            'unsupported_evidence_claim':0,'failure_category':'none','rationale':'Correctly acknowledged evidence limits.'}


def test_judge_validation_accepts_binary_and_abstention():
    assert judge.validate_judgment(sample_judgment(), True)['abstention_correct']==1


def test_judge_rejects_bool_instead_of_binary_int():
    bad=sample_judgment();bad['outcome_correct']=True
    with pytest.raises(ValueError,match='outcome_correct'):
        judge.validate_judgment(bad,True)


def test_judge_rejects_mistyped_nona_case_abstention():
    with pytest.raises(ValueError,match='Non-abstention'):
        judge.validate_judgment(sample_judgment(),False)


def test_judge_request_omits_tool_args():
    prompt=judge.judge_request(sample_case(),sample_run())
    assert prompt['execution_evidence']['executed_tool_names']==['get_paper']
    assert '2210.03629' not in json.dumps(prompt)


def test_private_output_guard():
    with pytest.raises(ValueError,match='outside'):
        judge.private_path(judge.ROOT/'eval'/'judge.jsonl')


def test_run_deduplication_and_hash_check():
    assert len(judge.unique_runs([sample_run()], 'SAMPLE_HASH'))==1
    with pytest.raises(ValueError,match='Duplicate'):
        judge.unique_runs([sample_run(),sample_run()], 'SAMPLE_HASH')
    with pytest.raises(ValueError,match='hash'):
        judge.unique_runs([sample_run()], 'BAD')


def test_gold_signoff_never_automatically_approved(tmp_path):
    records=gold.prepare([sample_case()], 'SAMPLE_HASH')
    assert records[0]['decision']==''
    path=tmp_path/'signoff.csv'
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=gold.FIELDS);w.writeheader();w.writerows(records)
    assert judge.approved_cases(path,'SAMPLE_HASH')==set()
    records[0]['decision']='approved';records[0]['reviewer']='reviewer_1'
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=gold.FIELDS);w.writeheader();w.writerows(records)
    assert judge.approved_cases(path,'SAMPLE_HASH')=={'A43'}
    with pytest.raises(ValueError,match='SHA256'):
        judge.approved_cases(path,'OTHER_HASH')


def test_human_review_fixed_20_and_60_rows():
    assert len(human.SELECTED_CASES)==20
    assert len(set(human.SELECTED_CASES))==20
    cases={cid:{**sample_case(cid), 'category':'mock'} for cid in human.SELECTED_CASES}
    rows=human.build_rows(cases,[])
    assert len(rows)==60
    assert sum(x['run_status']=='not_run' for x in rows)==60
    assert all(x['human_outcome_correct']=='' for x in rows)


def test_human_review_current_pilot_only():
    cases={'A43':sample_case()}
    rows=human.build_rows(cases,[sample_run()],case_ids=['A43'],available_only=True)
    assert len(rows)==1 and rows[0]['version']=='stage-05'
    assert rows[0]['human_outcome_correct']==''
    assert rows[0]['observed_tools']=='get_paper'


def test_human_review_rejects_duplicates():
    with pytest.raises(ValueError,match='Duplicate'):
        human.build_rows({'A43':sample_case()},[sample_run(),sample_run()],case_ids=['A43'])


def test_cohen_kappa_perfect_and_imperfect():
    assert agreement.cohen_kappa([(0,0),(1,1)])==1
    assert agreement.cohen_kappa([(0,1),(1,0)])==-1
    assert agreement.cohen_kappa([(1,1),(1,1)]) is None


def test_pair_scores_matches_keys_and_marks_pilot():
    hs=[{'case_id':'S01','version':'stage-03','repeat':'1','run_status':'completed','human_outcome_correct':'1'},
        {'case_id':'A43','version':'stage-10','repeat':'1','run_status':'completed','human_outcome_correct':'0'}]
    js=[{'case_id':'S01','version':'stage-03','repeat':1,'judge_status':'scored','outcome_correct':1},
        {'case_id':'A43','version':'stage-10','repeat':1,'judge_status':'scored','outcome_correct':1}]
    summary=agreement.pair_scores(hs,js)
    assert summary['paired_scores']==2
    assert summary['distinct_cases_scored']==2
    assert summary['percent_agreement']==50
    assert summary['meets_20_case_requirement'] is False
    assert summary['disagreements'][0]['case_id']=='A43'


def test_pair_scores_ignores_missing_and_invalid():
    hs=[{'case_id':'S01','version':'stage-03','repeat':'1','run_status':'not_run','human_outcome_correct':'0'}]
    js=[{'case_id':'S01','version':'stage-03','repeat':1,'judge_status':'scored','outcome_correct':0}]
    assert agreement.pair_scores(hs,js)['paired_scores']==0


def test_judge_dry_run_offline_and_no_written_results(tmp_path):
    dataset=tmp_path/'data.jsonl'
    dataset.write_text(json.dumps(sample_case())+'\n',encoding='utf-8')
    digest=hashlib.sha256(dataset.read_bytes()).hexdigest()
    run=sample_run();run['dataset_sha256']=digest
    runs=tmp_path/'runs.jsonl'
    runs.write_text(json.dumps(run)+'\n',encoding='utf-8')
    output=tmp_path/'judge.jsonl'
    p=subprocess.run([sys.executable,str(BASE/'judge_eval.py'),'--dataset',str(dataset),
      '--runs',str(runs),'--output',str(output)],capture_output=True,text=True,check=True)
    assert 'DRY RUN' in p.stdout
    assert not output.exists()
