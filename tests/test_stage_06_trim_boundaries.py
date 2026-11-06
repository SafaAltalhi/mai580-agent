
import pytest
from unittest.mock import patch

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    ToolMessage,
)

from app.nodes import agent_stage6


@pytest.mark.parametrize("prefix_turns", range(11))
def test_tool_pairs_across_trimming_boundaries(prefix_turns):
    """Ensure trimming never leaves unmatched tool calls or results."""

    messages = []

    # Add older conversation turns before the tool interaction.
    for i in range(prefix_turns):
        messages.extend([
            HumanMessage(content=f"Old question {i}"),
            AIMessage(content=f"Old answer {i}"),
        ])

    # Add a complete research-tool interaction.
    messages.extend([
        HumanMessage(content="Find the ReAct paper."),
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "search_papers",
                    "args": {"query": "ReAct"},
                    "id": "call_stage06_boundary",
                }
            ],
        ),
        ToolMessage(
            content="Found the ReAct paper.",
            tool_call_id="call_stage06_boundary",
        ),
        AIMessage(content="I found the ReAct paper."),
    ])

    # Add later conversation turns.
    for i in range(10 - prefix_turns):
        messages.extend([
            HumanMessage(content=f"Later question {i}"),
            AIMessage(content=f"Later answer {i}"),
        ])

    messages.append(
        HumanMessage(content="Summarize what you found.")
    )

    assert len(messages) == 25

    state = {"messages": messages}

    # Capture the trimmed context without calling the API.
    with patch("app.nodes.agent") as mock_agent:
        mock_agent.return_value = {
            "messages": [AIMessage(content="Done")]
        }

        agent_stage6(state)
        trimmed = mock_agent.call_args.args[0]["messages"]

    retained_calls = {
        call["id"]
        for message in trimmed
        if isinstance(message, AIMessage)
        for call in message.tool_calls
    }

    retained_results = {
        message.tool_call_id
        for message in trimmed
        if isinstance(message, ToolMessage)
    }

    # No tool call or result may be left unmatched.
    assert retained_calls == retained_results

    # Verify that trimming keeps the context within the limit.
    assert len(trimmed) <= 20

    # The latest user question must remain available.
    assert trimmed[-1].content == "Summarize what you found."

    # The full checkpoint history must remain unchanged.
    assert len(state["messages"]) == 25
