
from unittest.mock import patch

from langchain_core.messages import HumanMessage, AIMessage

from app.graph import build_stage6_graph


def fake_agent(state):
    """Return a mock response without calling the OpenAI API."""
    return {
        "messages": [AIMessage(content="Mock response")]
    }


def test_same_thread_retains_conversation():
    """Verify that messages persist within the same thread."""

    graph = build_stage6_graph()

    config = {
        "configurable": {"thread_id": "stage06-same-thread"}
    }

    with patch("app.nodes.agent", side_effect=fake_agent):
        graph.invoke(
            {"messages": [HumanMessage(content="My name is Safa.")]},
            config=config,
        )

        graph.invoke(
            {"messages": [HumanMessage(content="What is my name?")]},
            config=config,
        )

    saved_state = graph.get_state(config).values

    user_messages = [
        message.content
        for message in saved_state["messages"]
        if isinstance(message, HumanMessage)
    ]

    assert user_messages == [
        "My name is Safa.",
        "What is my name?",
    ]

    assert len(saved_state["messages"]) == 4


def test_different_threads_are_isolated():
    """Verify that separate threads do not share conversation state."""

    graph = build_stage6_graph()

    config_a = {
        "configurable": {"thread_id": "stage06-thread-A"}
    }

    config_b = {
        "configurable": {"thread_id": "stage06-thread-B"}
    }

    with patch("app.nodes.agent", side_effect=fake_agent):
        graph.invoke(
            {"messages": [HumanMessage(content="My secret word is Alpha.")]},
            config=config_a,
        )

        graph.invoke(
            {"messages": [HumanMessage(content="What is my secret word?")]},
            config=config_b,
        )

    state_a = graph.get_state(config_a).values
    state_b = graph.get_state(config_b).values

    user_messages_a = [
        message.content
        for message in state_a["messages"]
        if isinstance(message, HumanMessage)
    ]

    user_messages_b = [
        message.content
        for message in state_b["messages"]
        if isinstance(message, HumanMessage)
    ]

    assert user_messages_a == ["My secret word is Alpha."]
    assert user_messages_b == ["What is my secret word?"]

    assert len(state_a["messages"]) == 2
    assert len(state_b["messages"]) == 2
