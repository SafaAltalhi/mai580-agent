
from unittest.mock import patch

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
)

from app.graph import build_stage7_graph
from app.nodes import Profile
from app.state import Context


def invoke_turn(graph, user_id, thread_id, question):
    """Invoke the graph for a specific user and conversation."""

    return graph.invoke(
        {"messages": [HumanMessage(content=question)]},
        config={
            "configurable": {"thread_id": thread_id},
            "recursion_limit": 12,
        },
        context=Context(user_id=user_id),
    )


def fake_agent(state):
    """Return a deterministic response without an API call."""

    return {"messages": [AIMessage(content="Mock response")]}


def configure_extractor(mock_chat, profiles):
    """Provide deterministic profile extraction results."""

    extractor = (
        mock_chat.return_value
        .with_structured_output.return_value
    )

    extractor.invoke.side_effect = profiles


def test_profile_accessible_across_threads():
    """The same user can access a profile in a new thread."""

    graph = build_stage7_graph()
    captured_inputs = []

    def capture_agent(state):
        captured_inputs.append(state["messages"])
        return fake_agent(state)

    profile = Profile(
        programme="Artificial Intelligence",
        completed=["SE 301"],
    )

    with (
        patch("app.nodes.agent", side_effect=capture_agent),
        patch("app.nodes.ChatOpenAI") as mock_chat,
    ):
        configure_extractor(mock_chat, [profile, profile])

        invoke_turn(
            graph,
            "user-A",
            "thread-A1",
            "I completed SE 301.",
        )

        invoke_turn(
            graph,
            "user-A",
            "thread-A2",
            "Which course have I completed?",
        )

    # The second thread received the stored profile.
    second_turn_messages = captured_inputs[-1]

    profile_context = " ".join(
        message.content
        for message in second_turn_messages
        if isinstance(message, SystemMessage)
    )

    assert "SE 301" in profile_context


def test_user_profiles_are_isolated():
    """Different users must have separate stored profiles."""

    graph = build_stage7_graph()

    profile_a = Profile(
        programme="Artificial Intelligence",
        completed=["SE 301"],
    )

    profile_b = Profile(
        programme="Cybersecurity",
        completed=["CY 410"],
    )

    with (
        patch("app.nodes.agent", side_effect=fake_agent),
        patch("app.nodes.ChatOpenAI") as mock_chat,
    ):
        configure_extractor(
            mock_chat,
            [profile_a, profile_b],
        )

        invoke_turn(
            graph,
            "user-A",
            "thread-A1",
            "I completed SE 301.",
        )

        invoke_turn(
            graph,
            "user-B",
            "thread-B1",
            "I completed CY 410.",
        )

    stored_a = graph.store.get(
        ("students", "user-A"),
        "profile",
    ).value

    stored_b = graph.store.get(
        ("students", "user-B"),
        "profile",
    ).value

    assert stored_a["completed"] == ["SE 301"]
    assert stored_b["completed"] == ["CY 410"]
    assert stored_a != stored_b


def test_correction_and_profile_deletion():
    """Corrections replace outdated facts, and profiles can be deleted."""

    graph = build_stage7_graph()

    original = Profile(
        programme="Artificial Intelligence",
        completed=["SE 301"],
    )

    corrected = Profile(
        programme="Artificial Intelligence",
        completed=["SE 302"],
    )

    with (
        patch("app.nodes.agent", side_effect=fake_agent),
        patch("app.nodes.ChatOpenAI") as mock_chat,
    ):
        configure_extractor(
            mock_chat,
            [original, corrected],
        )

        invoke_turn(
            graph,
            "user-A",
            "thread-A1",
            "I completed SE 301.",
        )

        invoke_turn(
            graph,
            "user-A",
            "thread-A1",
            "Correction: I completed SE 302 instead.",
        )

    namespace = ("students", "user-A")

    stored = graph.store.get(namespace, "profile").value

    assert stored["completed"] == ["SE 302"]
    assert "SE 301" not in stored["completed"]

    # Delete the long-term profile.
    graph.store.delete(namespace, "profile")

    assert graph.store.get(namespace, "profile") is None
