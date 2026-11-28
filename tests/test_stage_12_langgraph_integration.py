"""Stage 12: Exercise monitoring against real LangGraph executions.

Model calls are replaced by deterministic test nodes. No API is used.
"""

import json
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from app.monitor import run_traced
from app.stage11_integrated_graph import build_stage11_integrated_graph
from app.state import Context, State


def test_real_subgraph_stream_records_route_usage_and_retrieval(tmp_path):
    """Capture nested-node events from an actual LangGraph stream."""
    secret = "PRIVATE_RESEARCH_NOTE_DO_NOT_LOG"

    def retrieve(state):
        get_stream_writer()({
            "event": "retrieval",
            "n_docs": 3,
            "content": secret,
        })
        return {
            "messages": [
                AIMessage(
                    id="stage12-usage-test-message",
                    content="Retrieved answer",
                    usage_metadata={
                        "input_tokens": 120,
                        "output_tokens": 40,
                        "total_tokens": 160,
                    },
                )
            ]
        }

    inner = StateGraph(State)
    inner.add_node("retrieve", retrieve)
    inner.add_edge(START, "retrieve")
    inner.add_edge("retrieve", END)

    outer = StateGraph(State)
    outer.add_node(
        "classify_complexity",
        lambda state: {"complexity": "predictable"},
    )
    outer.add_node("workflow", inner.compile())
    outer.add_edge(START, "classify_complexity")
    outer.add_edge("classify_complexity", "workflow")
    outer.add_edge("workflow", END)

    graph = outer.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "stage12-nested-graph"}}
    path = tmp_path / "nested.jsonl"

    trace = run_traced(
        graph,
        {"messages": [HumanMessage(content=secret)]},
        config,
        None,
        log=path,
    )

    assert trace["status"] == "completed"
    assert trace["route"] == "predictable"
    assert "classify_complexity" in trace["nodes"]
    assert "workflow/retrieve" in trace["nodes"]
    assert {"event": "retrieval", "n_docs": 3} in trace["events"]
    assert trace["usage_metadata_observed"] is True
    assert trace["tokens_in_observed"] == 120
    assert trace["tokens_out_observed"] == 40
    assert trace["estimated_llm_cost_usd"] == 0.000112
    assert secret not in path.read_text(encoding="utf-8")


def test_integrated_human_approval_is_traced_across_resume(tmp_path):
    """Trace pause and resume on the real Stage 11 integrated graph."""
    secret = "PRIVATE_APPROVAL_CONTENT_DO_NOT_LOG"

    def fake_agent(state):
        if isinstance(state["messages"][-1], ToolMessage):
            return {"messages": [AIMessage(content="Mock action completed.")]}
        return {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "save_research_note",
                            "args": {"title": "Confidential Note", "content": secret},
                            "id": "stage12-write-request",
                            "type": "tool_call",
                        }
                    ],
                )
            ]
        }

    with (
        patch("app.stage11_integrated_graph.stage11_agent", new=fake_agent),
        patch(
            "app.stage11_integrated_graph.load_profile",
            new=lambda state: {"profile": {}},
        ),
        patch(
            "app.stage11_integrated_graph.remember",
            new=lambda state: {},
        ),
    ):
        graph = build_stage11_integrated_graph()

    config = {
        "configurable": {"thread_id": "stage12-integration-approval"},
        "recursion_limit": 40,
    }
    context = Context(user_id="stage12-test-user")
    path = tmp_path / "approval.jsonl"

    paused = run_traced(
        graph,
        {"messages": [HumanMessage(content="Save a research note.")]},
        config,
        context,
        log=path,
    )

    assert paused["status"] == "interrupted"
    assert {"event": "approval_requested"} in paused["events"]
    assert not any(
        isinstance(message, ToolMessage)
        for message in graph.get_state(config).values["messages"]
    )

    resumed = run_traced(
        graph,
        Command(resume={"action": "approve"}),
        config,
        context,
        log=path,
    )

    assert resumed["status"] == "completed"
    assert not graph.get_state(config).next

    tool_results = [
        message
        for message in graph.get_state(config).values["messages"]
        if isinstance(message, ToolMessage)
        and message.name == "save_research_note"
        and "mock_saved" in message.content
    ]
    assert len(tool_results) == 1

    text = path.read_text(encoding="utf-8")
    saved = [json.loads(line) for line in text.splitlines()]
    assert len(saved) == 2
    assert [record["status"] for record in saved] == [
        "interrupted", "completed"
    ]
    assert secret not in text
    assert "stage12-test-user" not in text
