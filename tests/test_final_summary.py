"""Offline tests for the Final Integration summary; no LLM or API calls."""
import json
from pathlib import Path
import pytest
from eval.final_summary import read_jsonl, p95, summarize, render_markdown


def _record(**updates):
    return {
        "status": "completed", "route": "simple", "nodes": ["input_guard", "direct_answer"],
        "tool_calls": [], "events": [], "latency_s": 1.0,
        "usage_metadata_observed": True, "tokens_in_observed": 50,
        "tokens_out_observed": 20, "estimated_llm_cost_usd": 0.0001,
        "error_type": None,
        **updates,
    }


def test_read_jsonl_rejects_invalid_record(tmp_path):
    p = tmp_path / "runs.jsonl"
    p.write_text('{"status":"completed"}\nnot a json record\n', encoding='utf-8')
    with pytest.raises(ValueError, match="line 2"):
        read_jsonl(p)


def test_empty_dataset_is_not_claimed_as_success():
    result = summarize([], [])
    assert result["trace_count"] == 0
    assert result["completion_rate_percent"] is None
    assert result["observed_usage"]["sum_estimated_llm_cost_usd"] is None
    assert "not measured" in render_markdown(result)


def test_summary_aggregates_only_observed_data():
    x = summarize([
        _record(),
        _record(status="interrupted", route="complex", latency_s=3.0,
                tool_calls=["get_paper"], events=[{"event": "approval_requested"}],
                usage_metadata_observed=False, estimated_llm_cost_usd=None),
        _record(status="error", route=None, latency_s=5.0,
                error_type="RuntimeError", tool_calls=["search_papers"],
                estimated_llm_cost_usd=0.0002),
    ], [
        {"cycle_id":"cycle01", "status":"rejected_by_gate"},
        {"cycle_id":"cycle02", "status":"deployed"},
        {"event":"rollback", "from":"v002", "to":"v001"},
    ])
    assert x["status_counts"]["completed"] == 1
    assert x["completion_rate_percent"] == 33.33
    assert x["route_counts"]["unobserved"] == 1
    assert x["latency_seconds"] == {"sample_count":3,"mean":3.0,"median":3.0,"p95":4.8}
    assert x["event_counts"]["approval_requested"] == 1
    assert x["execution_error_types"]["RuntimeError"] == 1
    assert x["observed_usage"]["runs_with_token_usage"] == 2
    assert x["observed_usage"]["sum_estimated_llm_cost_usd"] == 0.0003
    assert x["improvement"]["rollback_events_in_ledger"] == 1


def test_no_raw_answer_or_user_id_in_markdown():
    response = summarize([_record(run_id="private-123", user_id="secret", answer="private answer")], [])
    text = render_markdown(response)
    assert "private-123" not in text
    assert "private answer" not in text
    assert "secret" not in text


def test_p95_uses_interpolation():
    assert p95([1, 2, 3, 4, 5]) == 4.8
    assert p95([]) is None
