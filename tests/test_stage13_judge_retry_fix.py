"""Offline checks for Stage 13 structured judge output and safe retry."""
import importlib.util
import json
from pathlib import Path

import pytest

MODULE = Path(__file__).resolve().parents[1] / "eval" / "judge_eval.py"
spec = importlib.util.spec_from_file_location("judge_eval_retry_test", MODULE)
judge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(judge)


def _record(status, case_id="P06", version="stage-03"):
    return {
        "case_id": case_id, "version": version, "repeat": 1,
        "judge_status": status,
        "outcome_correct": None if status == "error" else 0,
        "error_type": "ValueError" if status == "error" else None,
    }


def test_schema_for_nona_case_mandates_null():
    form = judge.judge_response_format(False)
    schema = form["json_schema"]["schema"]
    assert form["type"] == "json_schema"
    assert form["json_schema"]["strict"] is True
    assert schema["properties"]["abstention_correct"] == {"type": "null"}
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(schema["properties"])


def test_abstention_case_requires_binary():
    schema = judge.judge_response_format(True)["json_schema"]["schema"]
    assert schema["properties"]["abstention_correct"] == {
        "type": "integer", "enum": [0, 1]
    }


def test_replacing_failed_record_preserves_other_scored_entries(tmp_path):
    out = tmp_path / "judge.jsonl"
    judge.replace_failed_or_append(out, _record("scored", "P01", "stage-10"))
    judge.replace_failed_or_append(out, _record("error"))
    judge.replace_failed_or_append(out, _record("scored"))
    rows = judge.load_jsonl(out)
    assert len(rows) == 2
    assert len({(x["case_id"], x["version"], x["repeat"]) for x in rows}) == 2
    assert rows[1]["judge_status"] == "scored"
    assert not (tmp_path / "judge.jsonl.tmp").exists()


def test_existing_scored_result_cannot_be_overwritten(tmp_path):
    out = tmp_path / "judge.jsonl"
    judge.replace_failed_or_append(out, _record("scored"))
    with pytest.raises(ValueError, match="Already-scored"):
        judge.replace_failed_or_append(out, _record("error"))


def test_safe_error_detail_never_includes_arbitrary_private_text():
    exc = ValueError("PRIVATE_USER_DATA")
    assert judge.safe_validation_error(exc) == "unexpected_value_error"
    assert judge.safe_validation_error(ValueError("Non-abstention case must have null abstention_correct")) == "Non-abstention case must have null abstention_correct"
