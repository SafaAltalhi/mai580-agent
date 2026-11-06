
from unittest.mock import patch

from langchain_core.messages import HumanMessage, AIMessage
from app.nodes import agent_stage6


def test_message_trimming():
    """Verify that message trimming preserves recent context."""

    # Create a simulated conversation with 31 messages.
    messages = []

    for i in range(15):
        messages.append(HumanMessage(content=f"Question {i}"))
        messages.append(AIMessage(content=f"Answer {i}"))

    messages.append(HumanMessage(content="Latest question"))

    state = {"messages": messages}

    # Mock the agent to avoid making OpenAI API calls.
    with patch("app.nodes.agent") as mock_agent:
        mock_agent.return_value = {
            "messages": [AIMessage(content="OK")]
        }

        agent_stage6(state)

        # Retrieve the trimmed messages passed to the agent.
        trimmed = mock_agent.call_args.args[0]["messages"]

    # Verify that the context was reduced.
    assert len(trimmed) <= 20
    assert len(trimmed) < len(messages)

    # Verify that the most recent question was preserved.
    assert trimmed[-1].content == "Latest question"

    # Verify that the original conversation remains unchanged.
    assert len(state["messages"]) == 31
