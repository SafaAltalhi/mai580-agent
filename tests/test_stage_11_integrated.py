
"""Stage 11: Integrated Hybrid and Human Oversight tests."""

from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from app.stage11_integrated_graph import build_stage11_integrated_graph
from app.state import Context


def make_test_graph(complexity="simple", write_agent=None):
    """Build the integrated graph with offline test doubles."""

    def fake_classifier(state):
        return {"complexity": complexity}

    def fake_direct(state):
        return {"messages": [AIMessage(content="DIRECT_OK")]}

    def fake_workflow(state):
        return {"messages": [AIMessage(content="WORKFLOW_OK")]}

    def fake_planning(state):
        return {"messages": [AIMessage(content="PLANNING_OK")]}

    def fake_write_agent(state):
        if write_agent is not None:
            return write_agent(state)

        raise AssertionError(
            "Research requests must not enter the write-agent branch."
        )

    with (
        patch(
            "app.stage11_integrated_graph.load_profile",
            new=lambda state: {"profile": {}},
        ),
        patch(
            "app.stage11_integrated_graph.remember",
            new=lambda state: {},
        ),
        patch(
            "app.stage11_integrated_graph.classify_complexity",
            new=fake_classifier,
        ),
        patch(
            "app.stage11_integrated_graph.direct_answer",
            new=fake_direct,
        ),
        patch(
            "app.stage11_integrated_graph.build_stage10_workflow_graph",
            return_value=fake_workflow,
        ),
        patch(
            "app.stage11_integrated_graph.build_stage9_graph",
            return_value=object(),
        ),
        patch(
            "app.stage11_integrated_graph.make_stage10_planning_node",
            return_value=fake_planning,
        ),
        patch(
            "app.stage11_integrated_graph.stage11_agent",
            new=fake_write_agent,
        ),
    ):
        return build_stage11_integrated_graph()


@pytest.mark.parametrize(
    "complexity, question, expected",
    [
        (
            "simple",
            "What is an AI agent?",
            "DIRECT_OK",
        ),
        (
            "predictable",
            "According to the research-policy documents, "
            "where should restricted datasets be kept?",
            "WORKFLOW_OK",
        ),
        (
            "complex",
            "Compare BERT (1810.04805) and "
            "ReAct (2210.03629) by year.",
            "PLANNING_OK",
        ),
    ],
)
def test_research_routes_remain_available(
    complexity,
    question,
    expected,
):
    """Research requests retain their Stage 10 execution paths."""

    graph = make_test_graph(complexity=complexity)

    config = {
        "configurable": {
            "thread_id": f"stage11-research-{complexity}"
        },
        "recursion_limit": 40,
    }

    result = graph.invoke(
        {"messages": [HumanMessage(content=question)]},
        config=config,
        context=Context(user_id="stage11-test-user"),
    )

    assert "__interrupt__" not in result
    assert result["messages"][-1].content == expected


def test_integrated_write_requires_approval():
    """The integrated graph must pause before executing a write."""

    def fake_agent(state):
        last = state["messages"][-1]

        if isinstance(last, ToolMessage):
            return {
                "messages": [
                    AIMessage(content="Approved note operation completed.")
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
                                "title": "Research Summary",
                                "content": "Summary of AI research papers.",
                            },
                            "id": "integrated-write-1",
                            "type": "tool_call",
                        }
                    ],
                )
            ]
        }

    graph = make_test_graph(write_agent=fake_agent)

    config = {
        "configurable": {
            "thread_id": "stage11-integrated-write"
        },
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

    pending = graph.get_state(config).values

    assert not any(
        isinstance(message, ToolMessage)
        for message in pending["messages"]
    )

    request = paused["__interrupt__"][0].value
    assert request["tool_calls"][0]["name"] == "save_research_note"

    resumed = graph.invoke(
        Command(resume={"action": "approve"}),
        config=config,
        context=context,
    )

    assert "__interrupt__" not in resumed

    successful_writes = [
        message
        for message in resumed["messages"]
        if isinstance(message, ToolMessage)
        and message.name == "save_research_note"
        and "mock_saved" in message.content
    ]

    assert len(successful_writes) == 1
    assert resumed["messages"][-1].content == (
        "Approved note operation completed."
    )
