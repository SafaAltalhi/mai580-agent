
"""Stage 11: Human approval regression test."""

from unittest.mock import patch

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
)
from langgraph.types import Command

from app.stage11_graph import build_stage11_graph
from app.state import Context


def test_write_tool_requires_approval():
    """A write action must pause before execution."""

    def fake_agent(state):
        # Finish after receiving the approved tool result.
        if isinstance(state["messages"][-1], ToolMessage):
            return {
                "messages": [
                    AIMessage(content="Research note saved.")
                ]
            }

        # Simulate the agent requesting a write action.
        return {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "save_research_note",
                            "args": {
                                "title": "RAG Summary",
                                "content": "Notes about RAG.",
                            },
                            "id": "write-call-1",
                            "type": "tool_call",
                        }
                    ],
                )
            ]
        }

    def fake_load_profile(state):
        return {"profile": {}}

    def fake_remember(state):
        return {}

    with (
        patch(
            "app.stage11_graph.stage11_agent",
            new=fake_agent,
        ),
        patch(
            "app.stage11_graph.load_profile",
            new=fake_load_profile,
        ),
        patch(
            "app.stage11_graph.remember",
            new=fake_remember,
        ),
    ):
        graph = build_stage11_graph()

    config = {
        "configurable": {
            "thread_id": "stage11-approval-test"
        },
        "recursion_limit": 40,
    }

    context = Context(user_id="stage11-test-user")

    # Step 1: Request a write operation.
    paused = graph.invoke(
        {
            "messages": [
                HumanMessage(
                    content="Save my research note."
                )
            ]
        },
        config=config,
        context=context,
    )

    # The graph must pause for approval.
    assert "__interrupt__" in paused

    request = paused["__interrupt__"][0].value

    assert request["tool_calls"][0]["name"] == (
        "save_research_note"
    )

    # No write tool may run before approval.
    pending_messages = graph.get_state(config).values["messages"]

    assert not any(
        isinstance(message, ToolMessage)
        for message in pending_messages
    )

    # Step 2: Human approves the action.
    resumed = graph.invoke(
        Command(resume={"action": "approve"}),
        config=config,
        context=context,
    )

    # The approved tool must now execute.
    tool_results = [
        message
        for message in resumed["messages"]
        if isinstance(message, ToolMessage)
    ]

    assert len(tool_results) == 1
    assert tool_results[0].name == "save_research_note"
    assert "mock_saved" in tool_results[0].content

    # The graph must complete without another interruption.
    assert "__interrupt__" not in resumed
    assert resumed["messages"][-1].content == (
        "Research note saved."
    )
