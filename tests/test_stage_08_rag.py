
"""Stage 8: Automated RAG tests without external API calls."""

import pytest
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage

from app.graph import build_stage8_graph
from app.rag_workflow import build_stage8_workflow_graph
from app.rag_agentic import build_stage8_agentic_graph, RAG_TOOLS
from app.state import Context


def fake_policy_rag(state):
    """Return a deterministic grounded policy answer."""
    return {
        "messages": [
            AIMessage(
                content="AI use must be disclosed [ai_tools_policy.md]."
            )
        ]
    }


def fake_research_agent(state):
    """Return a deterministic research answer."""
    return {
        "messages": [
            AIMessage(content="ReAct is a research agent framework.")
        ]
    }


def fake_remember(state, runtime):
    """Skip profile extraction during routing tests."""
    return {}


@pytest.mark.parametrize(
    "question, expected_node, excluded_node",
    [
        (
            "When must generative AI use be disclosed?",
            "policy_rag",
            "agent",
        ),
        (
            "Compare ReAct and ReWOO papers.",
            "agent",
            "policy_rag",
        ),
    ],
)
def test_integrated_routing(
    question,
    expected_node,
    excluded_node,
):
    """Verify that questions follow the correct Stage 8 path."""

    with (
        patch(
            "app.graph.stage8_policy_rag",
            new=fake_policy_rag,
        ),
        patch(
            "app.graph.agent_stage7",
            new=fake_research_agent,
        ),
        patch(
            "app.graph.remember",
            new=fake_remember,
        ),
    ):
        graph = build_stage8_graph()

    events = list(
        graph.stream(
            {"messages": [HumanMessage(content=question)]},
            config={
                "configurable": {
                    "thread_id": f"test-{expected_node}"
                },
                "recursion_limit": 12,
            },
            context=Context(user_id="stage08-test-user"),
            stream_mode="updates",
        )
    )

    visited = [
        node_name
        for event in events
        for node_name in event
    ]

    assert "load_profile" in visited
    assert expected_node in visited
    assert excluded_node not in visited
    assert "remember" in visited


def test_workflow_passes_evidence_and_citations():
    """Verify that retrieved evidence reaches the answer model."""

    retrieved = [
        {
            "source": "ai_tools_policy.md",
            "start": 0,
            "text": (
                "Material generative AI use must be "
                "disclosed in a research manuscript."
            ),
        }
    ]

    with (
        patch(
            "app.rag_workflow.retrieve_docs",
            return_value=retrieved,
        ),
        patch("app.rag_workflow.ChatOpenAI") as mock_model,
    ):
        mock_model.return_value.invoke.return_value = AIMessage(
            content=(
                "Material AI use must be disclosed "
                "[ai_tools_policy.md]."
            )
        )

        graph = build_stage8_workflow_graph()

        result = graph.invoke({
            "question": "When must AI use be disclosed?"
        })

        model_messages = (
            mock_model.return_value.invoke.call_args.args[0]
        )

    assert result["sources"] == ["ai_tools_policy.md"]

    # The model receives the retrieved source and evidence.
    evidence_prompt = model_messages[-1].content

    assert "ai_tools_policy.md" in evidence_prompt
    assert "Material generative AI use" in evidence_prompt

    # Verify the mocked answer preserves the citation.
    assert "[ai_tools_policy.md]" in result["answer"]


def test_workflow_abstains_without_documents():
    """Verify that the workflow abstains when retrieval is empty."""

    with (
        patch(
            "app.rag_workflow.retrieve_docs",
            return_value=[],
        ),
        patch("app.rag_workflow.ChatOpenAI") as mock_model,
    ):
        graph = build_stage8_workflow_graph()

        result = graph.invoke({
            "question": "What is the policy for an unknown topic?"
        })

    assert (
        "could not find sufficient evidence"
        in result["answer"].lower()
    )

    # No LLM call is necessary when no evidence exists.
    mock_model.assert_not_called()


def test_agentic_rag_has_retrieval_tool():
    """Verify that the Agentic RAG graph exposes search_policies."""

    graph = build_stage8_agentic_graph()

    node_names = list(graph.get_graph().nodes.keys())

    assert "agent" in node_names
    assert "tools" in node_names

    assert any(
        tool.name == "search_policies"
        for tool in RAG_TOOLS
    )
