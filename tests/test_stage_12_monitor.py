
"""Offline regression tests for Stage 12 operational traces."""

import json
from types import SimpleNamespace

import pytest

from app.monitor import run_traced


class FakeGraph:
    """Supply LangGraph-style events without LLM or network calls."""

    def __init__(self, events, next_nodes=(), error=None):
        self.events = events
        self.next_nodes = next_nodes
        self.error = error

    def stream(
        self,
        inputs,
        config=None,
        context=None,
        stream_mode=None,
        subgraphs=False,
    ):
        assert stream_mode == ["updates", "messages", "custom"]
        assert subgraphs is True

        for event in self.events:
            yield event

        if self.error is not None:
            raise self.error

    def get_state(self, config):
        return SimpleNamespace(next=self.next_nodes)


def read_trace(path):
    """Read and verify one JSONL trace."""
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    return json.loads(lines[0])


def test_completed_trace_records_metrics_without_private_content(tmp_path):
    """Record operational metrics without exposing private content."""
    secret = "PRIVATE_NOTE_CONTENT_DO_NOT_LOG"

    message = SimpleNamespace(
        id="ai-message-1",
        content=secret,
        usage_metadata={
            "input_tokens": 120,
            "output_tokens": 40,
        },
        tool_calls=[
            {
                "id": "tool-call-1",
                "name": "get_paper",
                "args": {"identifier": secret},
            }
        ],
    )

    events = [
        (
            (),
            "updates",
            {
                "classify_complexity": {
                    "complexity": "predictable"
                }
            },
        ),
        (
            ("workflow:task-123",),
            "updates",
            {"retrieve": {"messages": [message]}},
        ),
        (
            ("workflow:task-123",),
            "messages",
            (
                message,
                {"langgraph_node": "retrieve"},
            ),
        ),
        (
            (),
            "custom",
            {
                "event": "retrieval",
                "n_docs": 3,
                "content": secret,
            },
        ),
        (
            (),
            "custom",
            {
                "event": "unknown_event",
                "content": secret,
            },
        ),
    ]

    path = tmp_path / "traces.jsonl"

    trace = run_traced(
        FakeGraph(events),
        inputs={
            "messages": [
                SimpleNamespace(content=secret)
            ]
        },
        config={
            "configurable": {
                "thread_id": "private-user-thread"
            }
        },
        context=None,
        log=path,
    )

    saved = read_trace(path)

    assert saved == trace
    assert saved["status"] == "completed"
    assert saved["route"] == "predictable"

    assert saved["nodes"] == [
        "classify_complexity",
        "workflow/retrieve",
    ]

    assert saved["tool_calls"] == ["get_paper"]
    assert saved["events"] == [
        {"event": "retrieval", "n_docs": 3}
    ]

    assert saved["tokens_in_observed"] == 120
    assert saved["tokens_out_observed"] == 40
    assert saved["usage_metadata_observed"] is True
    assert saved["estimated_llm_cost_usd"] == 0.000112
    assert saved["latency_s"] >= 0

    log_text = path.read_text(encoding="utf-8")

    assert secret not in log_text
    assert "private-user-thread" not in log_text


def test_interruption_is_logged_without_approval_payload(tmp_path):
    """Record a pending approval without exposing tool arguments."""
    secret = "SECRET_APPROVAL_ARGUMENTS"

    graph = FakeGraph(
        [
            (
                (),
                "updates",
                {
                    "__interrupt__": {
                        "args": secret
                    }
                },
            )
        ],
        next_nodes=("approval",),
    )

    path = tmp_path / "interrupted.jsonl"

    trace = run_traced(
        graph,
        {"messages": []},
        {},
        None,
        log=path,
    )

    assert trace["status"] == "interrupted"
    assert {"event": "approval_requested"} in trace["events"]
    assert trace["estimated_llm_cost_usd"] is None

    assert secret not in path.read_text(
        encoding="utf-8"
    )


def test_exception_logs_error_type_without_exception_text(tmp_path):
    """Persist error metadata without logging sensitive details."""
    secret = "SECRET_EXCEPTION_DETAILS"

    graph = FakeGraph(
        [],
        error=RuntimeError(secret),
    )

    path = tmp_path / "errors.jsonl"

    with pytest.raises(RuntimeError, match=secret):
        run_traced(
            graph,
            {"messages": []},
            {},
            None,
            log=path,
        )

    saved = read_trace(path)

    assert saved["status"] == "error"
    assert saved["error_type"] == "RuntimeError"
    assert saved["estimated_llm_cost_usd"] is None

    assert secret not in path.read_text(
        encoding="utf-8"
    )

def test_approval_resumed_event_preserves_privacy(tmp_path):
    """Verify resume monitoring without storing private decisions."""
    from langgraph.types import Command

    secret = "PRIVATE_APPROVAL_REASON_DO_NOT_LOG"
    log_path = tmp_path / "resume_trace.jsonl"

    trace = run_traced(
        FakeGraph(events=[]),
        inputs=Command(
            resume={
                "action": "reject",
                "reason": secret,
            }
        ),
        config={
            "configurable": {
                "thread_id": "private-test-thread"
            }
        },
        context=None,
        log=log_path,
    )

    saved = read_trace(log_path)

    assert trace["status"] == "completed"
    assert trace["events"] == [
        {"event": "approval_resumed"}
    ]
    assert saved["events"] == trace["events"]

    log_text = log_path.read_text(encoding="utf-8")
    assert secret not in log_text
    assert "private-test-thread" not in log_text
    assert "reject" not in log_text
