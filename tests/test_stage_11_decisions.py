
"""Stage 11: Human oversight rejection and editing tests."""

from unittest.mock import patch

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
)
from langgraph.types import Command

from app.stage11_graph import build_stage11_graph
from app.state import Context


def build_test_graph():
    """Build a Stage 11 graph without calling an external LLM."""

    def fake_agent(state):
        last_message = state["messages"][-1]

        if isinstance(last_message, ToolMessage):
            return {
                "messages": [
                    AIMessage(content="Review completed.")
                ]
            }

        return {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "save_research_note",
                            "args": {
                                "title": "Original Title",
                                "content": "Original Content",
                            },
                            "id": "write-call-1",
                            "type": "tool_call",
                        }
                    ],
                )
            ]
        }

    with (
        patch(
            "app.stage11_graph.stage11_agent",
            new=fake_agent,
        ),
        patch(
            "app.stage11_graph.load_profile",
            new=lambda state: {"profile": {}},
        ),
        patch(
            "app.stage11_graph.remember",
            new=lambda state: {},
        ),
    ):
        return build_stage11_graph()


def start_approval(graph, thread_id):
    """Start a write request and verify that execution pauses."""
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": 40,
    }

    context = Context(user_id="stage11-test-user")

    paused = graph.invoke(
        {
            "messages": [
                HumanMessage(content="Save a research note.")
            ]
        },
        config=config,
        context=context,
    )

    assert "__interrupt__" in paused

    # The write tool has not executed.
    assert not any(
        isinstance(message, ToolMessage)
        for message in graph.get_state(config).values["messages"]
    )

    return config, context


def test_reject_prevents_write_execution():
    """Rejecting a write must not execute the tool."""

    graph = build_test_graph()
    config, context = start_approval(
        graph,
        "stage11-reject-test",
    )

    result = graph.invoke(
        Command(
            resume={
                "action": "reject",
                "reason": "The note needs further review.",
            }
        ),
        config=config,
        context=context,
    )

    tool_messages = [
        message
        for message in result["messages"]
        if isinstance(message, ToolMessage)
    ]

    assert len(tool_messages) == 1

    # This is a rejection notice, not a successful write.
    assert "Rejected by human reviewer" in (
        tool_messages[0].content
    )
    assert "mock_saved" not in tool_messages[0].content
    assert "The note needs further review" in (
        tool_messages[0].content
    )

    assert "__interrupt__" not in result
    assert result["messages"][-1].content == (
        "Review completed."
    )


def test_edit_changes_arguments_before_write():
    """The approved edit must replace the original tool arguments."""

    graph = build_test_graph()
    config, context = start_approval(
        graph,
        "stage11-edit-test",
    )

    result = graph.invoke(
        Command(
            resume={
                "action": "edit",
                "edits": {
                    "write-call-1": {
                        "title": "Reviewed Title",
                        "content": "Reviewed Content",
                    }
                },
            }
        ),
        config=config,
        context=context,
    )

    tool_messages = [
        message
        for message in result["messages"]
        if isinstance(message, ToolMessage)
    ]

    assert len(tool_messages) == 1
    assert tool_messages[0].name == "save_research_note"

    # The mock write must use the edited values.
    tool_result = tool_messages[0].content

    assert "mock_saved" in tool_result
    assert "Reviewed Title" in tool_result
    assert "Reviewed Content" in tool_result

    # Original values must not be written.
    assert "Original Title" not in tool_result
    assert "Original Content" not in tool_result

    assert "__interrupt__" not in result
    assert result["messages"][-1].content == (
        "Review completed."
    )
