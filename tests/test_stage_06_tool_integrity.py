
from unittest.mock import patch

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    ToolMessage,
)

from app.nodes import agent_stage6


def test_trimming_preserves_tool_call_pairs():
    """Verify that trimming preserves tool calls and their results."""

    messages = []

    # Simulate a long conversation.
    for i in range(14):
        messages.append(
            HumanMessage(content=f"Previous question {i}")
        )
        messages.append(
            AIMessage(content=f"Previous answer {i}")
        )

    # Add a recent tool interaction.
    messages.extend([
        HumanMessage(content="Find papers about ReAct."),
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "search_papers",
                    "args": {"query": "ReAct"},
                    "id": "call_stage06_1",
                }
            ],
        ),
        ToolMessage(
            content="Found the ReAct paper.",
            tool_call_id="call_stage06_1",
        ),
    ])

    state = {"messages": messages}

    # Mock the agent to avoid API calls.
    with patch("app.nodes.agent") as mock_agent:
        mock_agent.return_value = {
            "messages": [AIMessage(content="Completed")]
        }

        agent_stage6(state)

        trimmed = mock_agent.call_args.args[0]["messages"]

    # Verify that trimming reduces the context.
    assert len(trimmed) <= 20
    assert len(trimmed) < len(messages)

    # Collect retained tool-call and tool-result IDs.
    tool_call_ids = {
        call["id"]
        for message in trimmed
        if isinstance(message, AIMessage)
        for call in message.tool_calls
    }

    tool_result_ids = {
        message.tool_call_id
        for message in trimmed
        if isinstance(message, ToolMessage)
    }

    # Verify that the recent tool interaction stays intact.
    assert tool_call_ids == {"call_stage06_1"}
    assert tool_result_ids == {"call_stage06_1"}

    # Verify that the latest user request is preserved.
    assert any(
        isinstance(message, HumanMessage)
        and message.content == "Find papers about ReAct."
        for message in trimmed
    )

    # Verify that the original history remains unchanged.
    assert len(state["messages"]) == 31
