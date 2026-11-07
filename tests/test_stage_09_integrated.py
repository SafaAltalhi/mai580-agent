
"""Stage 9: Integrated routing tests without API calls."""

from unittest.mock import Mock, patch

import pytest

from langchain_core.messages import AIMessage, HumanMessage

from app.graph import build_stage9_integrated_graph
from app.state import Context


def fake_agent(state):
    """Return a mock research-agent response."""
    return {
        "messages": [AIMessage(content="Research agent answer.")]
    }


def fake_policy_rag(state):
    """Return a mock policy-RAG response."""
    return {
        "messages": [
            AIMessage(content="Policy answer [ai_tools_policy.md].")
        ]
    }


def fake_remember(state, runtime):
    """Skip long-term memory extraction during routing tests."""
    return {}


@pytest.mark.parametrize(
    "question, expected_route",
    [
        (
            "When must generative AI use be disclosed?",
            "policy_rag",
        ),
        (
            "Compare ReAct and ReWOO papers.",
            "agent",
        ),
        (
            "Find two papers, report their publication years, "
            "and calculate the year difference.",
            "planning",
        ),
    ],
)
def test_stage9_integrated_routing(question, expected_route):
    """Verify that each request follows the correct graph path."""

    # Mock the complete planning subgraph.
    planning_graph = Mock()

    planning_graph.invoke.return_value = {
        "messages": [
            AIMessage(content="Completed planned research answer.")
        ],
        "past_steps": [
            ("Find papers", "Papers found.")
        ],
        "executed_tools": ["get_paper"],
    }

    # Replace external API-dependent nodes before compilation.
    with (
        patch(
            "app.graph.build_stage9_graph",
            return_value=planning_graph,
        ),
        patch("app.graph.agent_stage7", new=fake_agent),
        patch("app.graph.stage8_policy_rag", new=fake_policy_rag),
        patch("app.graph.remember", new=fake_remember),
    ):
        graph = build_stage9_integrated_graph()

    events = list(
        graph.stream(
            {
                "messages": [
                    HumanMessage(content=question)
                ]
            },
            config={
                "configurable": {
                    "thread_id": f"stage09-{expected_route}"
                },
                "recursion_limit": 12,
            },
            context=Context(user_id="stage09-test-user"),
            stream_mode="updates",
        )
    )

    visited_nodes = [
        node_name
        for event in events
        for node_name in event
    ]

    # Shared memory nodes must be visited.
    assert visited_nodes[0] == "load_profile"
    assert visited_nodes[-1] == "remember"

    # Only the intended execution branch should run.
    assert expected_route in visited_nodes

    other_routes = {
        "agent",
        "policy_rag",
        "planning",
    } - {expected_route}

    assert not other_routes.intersection(visited_nodes)

    # Planning should execute only for planning requests.
    if expected_route == "planning":
        planning_graph.invoke.assert_called_once()
    else:
        planning_graph.invoke.assert_not_called()
