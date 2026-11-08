
"""Stage 10: Hybrid architecture tests without API calls."""

from unittest.mock import patch

import pytest

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import StateGraph, START, END

from app.graph import build_stage10_graph
from app.hybrid import Complexity, classify_complexity
from app.state import Context, State


def fake_direct(state):
    """Return a deterministic direct answer."""
    return {
        "messages": [AIMessage(content="DIRECT_ANSWER")]
    }


def fake_policy_rag(state):
    """Return a deterministic grounded answer."""
    return {
        "messages": [AIMessage(content="WORKFLOW_ANSWER")]
    }


def fake_remember(state, runtime):
    """Avoid external profile extraction during tests."""
    return {}


def build_fake_planner():
    """Create a compiled planning subgraph without API calls."""

    builder = StateGraph(State)

    def planning_step(state):
        return {
            "messages": [AIMessage(content="PLANNER_ANSWER")]
        }

    builder.add_node("planning_step", planning_step)
    builder.add_edge(START, "planning_step")
    builder.add_edge("planning_step", END)

    return builder.compile()


@pytest.mark.parametrize(
    "level",
    ["simple", "predictable", "complex"],
)
def test_structured_classifier(level):
    """Verify the classifier returns the expected structured level."""

    with patch("app.hybrid.classifier_llm") as mock_classifier:
        mock_classifier.invoke.return_value = Complexity(
            level=level
        )

        result = classify_complexity({
            "messages": [
                HumanMessage(content="Test research request.")
            ]
        })

    assert result["complexity"] == level


@pytest.mark.parametrize(
    "level, expected_node, expected_answer",
    [
        ("simple", "direct_answer", "DIRECT_ANSWER"),
        ("predictable", "workflow", "WORKFLOW_ANSWER"),
        ("complex", "planner", "PLANNER_ANSWER"),
    ],
)
def test_hybrid_routes_to_correct_architecture(
    level,
    expected_node,
    expected_answer,
):
    """Verify routing and execution of the selected architecture."""

    def fake_classifier(state):
        return {"complexity": level}

    fake_planner = build_fake_planner()

    # Replace API-dependent nodes before graph compilation.
    with (
        patch(
            "app.graph.classify_complexity",
            new=fake_classifier,
        ),
        patch(
            "app.graph.direct_answer",
            new=fake_direct,
        ),
        patch(
            "app.graph.stage8_policy_rag",
            new=fake_policy_rag,
        ),
        patch(
            "app.graph.build_stage9_graph",
            return_value=fake_planner,
        ),
        patch(
            "app.graph.remember",
            new=fake_remember,
        ),
    ):
        graph = build_stage10_graph()

    config = {
        "configurable": {
            "thread_id": f"stage10-test-{level}"
        },
        "recursion_limit": 15,
    }

    events = list(
        graph.stream(
            {
                "messages": [
HumanMessage(
    content=(
        "According to our research policy, "
        "when must AI use be disclosed?"
        if level == "predictable"
        else "Test research request."
    )
)

                ]
            },
            config=config,
            context=Context(user_id=f"stage10-user-{level}"),
            stream_mode="updates",
        )
    )

    visited_nodes = [
        node_name
        for event in events
        for node_name in event
    ]

    # Verify that the shared memory nodes execute.
    assert "load_profile" in visited_nodes
    assert "classify_complexity" in visited_nodes
    assert "remember" in visited_nodes

    # Verify that only the selected architecture executes.
    assert expected_node in visited_nodes

    other_architectures = {
        "direct_answer",
        "workflow",
        "planner",
    } - {expected_node}

    assert not other_architectures.intersection(visited_nodes)

    # Verify that the selected branch produces its answer.
    saved_state = graph.get_state(config).values

    assert saved_state["complexity"] == level
    assert saved_state["messages"][-1].content == expected_answer
