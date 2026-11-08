
"""Stage 10: Predictable workflow routing tests without API calls."""

from unittest.mock import patch

import pytest

from langchain_core.messages import AIMessage, HumanMessage

from app.graph import build_stage10_workflow_graph


def fake_policy_rag(state):
    """Return a deterministic policy answer."""
    return {
        "messages": [
            AIMessage(
                content=(
                    "Material AI use must be disclosed "
                    "[ai_tools_policy.md]."
                )
            )
        ]
    }


@pytest.mark.parametrize(
    "question, expected_node, expected_text",
    [
        (
            "According to our research policy, "
            "when must AI use be disclosed?",
            "policy_rag",
            "ai_tools_policy.md",
        ),
        (
            "Find ReAct (2210.03629).",
            "catalogue",
            "Shunyu Yao",
        ),
        (
            "Tell me about an unspecified document.",
            "unsupported",
            "cannot reliably answer",
        ),
    ],
)
def test_predictable_workflow_routing(
    question,
    expected_node,
    expected_text,
):
    """Verify correct workflow selection and response."""

    # Replace the API-dependent policy node before compilation.
    with patch(
        "app.graph.stage8_policy_rag",
        new=fake_policy_rag,
    ):
        graph = build_stage10_workflow_graph()

    visited = []

    for event in graph.stream(
        {"messages": [HumanMessage(content=question)]},
        stream_mode="updates",
    ):
        visited.extend(event.keys())

    assert expected_node in visited

    other_nodes = {
        "policy_rag",
        "catalogue",
        "unsupported",
    } - {expected_node}

    assert not other_nodes.intersection(visited)

    # Verify the selected workflow returns the expected information.
    result = graph.invoke(
        {"messages": [HumanMessage(content=question)]}
    )

    answer = str(result["messages"][-1].content)

    assert expected_text.lower() in answer.lower()
