
"""Stage 12 regression tests for completed tool calls and legacy summaries."""

from types import SimpleNamespace

from app.monitor import run_traced
from eval.summary import summarize


class FakeStreamingGraph:
    """Produce a partial streaming tool call and a completed node update."""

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

        secret = "PRIVATE_TOOL_ARGUMENT_DO_NOT_LOG"

        incomplete_chunk = SimpleNamespace(
            id="chunk-1",
            usage_metadata=None,
            tool_calls=[
                {"id": "call-1", "name": "", "args": {"identifier": secret}},
                {"id": "", "name": "", "args": {}},
            ],
        )

        completed_message = SimpleNamespace(
            id="complete-message-1",
            usage_metadata=None,
            tool_calls=[
                {
                    "id": "call-1",
                    "name": "get_paper",
                    "args": {"identifier": secret},
                },
                {"id": "", "name": "", "args": {}},
            ],
        )

        yield (
            (),
            "messages",
            (incomplete_chunk, {"langgraph_node": "agent"}),
        )

        yield (
            (),
            "updates",
            {"agent": {"messages": [completed_message]}},
        )

        # Repeated updates must not duplicate completed tool calls.
        yield (
            (),
            "updates",
            {"agent": {"messages": [completed_message]}},
        )

    def get_state(self, config):
        return SimpleNamespace(next=())


def test_partial_tool_names_are_excluded_and_completed_calls_are_deduplicated(
    tmp_path,
):
    """Ignore incomplete chunks and count a completed tool only once."""

    path = tmp_path / "traces.jsonl"

    trace = run_traced(
        graph=FakeStreamingGraph(),
        inputs={"messages": []},
        config={
            "configurable": {
                "thread_id": "private-thread-id"
            }
        },
        context=None,
        log=path,
    )

    assert trace["status"] == "completed"
    assert trace["tool_calls"] == ["get_paper"]

    saved = path.read_text(encoding="utf-8")

    assert "PRIVATE_TOOL_ARGUMENT_DO_NOT_LOG" not in saved
    assert "private-thread-id" not in saved


def test_summary_ignores_blank_names_from_historical_traces():
    """Old traces with empty tool names must not skew the summary."""

    summary = summarize([
        {
            "run_id": "old-trace-1",
            "status": "completed",
            "route": "complex",
            "latency_s": 1.5,
            "tool_calls": [
                "",
                "  ",
                "get_paper",
                " get_paper ",
                "list_papers_by_year",
            ],
            "nodes": [],
            "events": [],
            "node_timings": [],
        }
    ])

    assert summary["top_tools_observed"] == {
        "get_paper": 2,
        "list_papers_by_year": 1,
    }

    assert "" not in summary["top_tools_observed"]
