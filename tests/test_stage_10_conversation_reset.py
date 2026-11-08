
"""Regression test for Stage 10 multi-turn planning state isolation.

This test runs entirely offline by replacing the model-dependent nodes.
It verifies that different requests in the same LangGraph thread do not
reuse previous planning results, while conversation history is preserved.
"""

from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage

from app.graph import build_stage10_graph
from app.state import Context


FIRST_QUESTION = (
    "Using the local catalogue, find ReAct (2210.03629) and "
    "Chain-of-Thought Prompting (2201.11903). "
    "Report their authors and calculate the year difference."
)

SECOND_QUESTION = (
    "Using the local catalogue, find BERT (1810.04805) and "
    "DPO (2305.18290). Report their authors and calculate "
    "the year difference."
)


class FakePlanningWorkflow:
    """Inspect every invocation and provide task-specific fake results."""

    def __init__(self):
        self.questions = []

    def invoke(self, state, config=None):
        # Planning must receive a fresh state, not the prior conversation.
        assert len(state["messages"]) == 1
        assert isinstance(state["messages"][0], HumanMessage)
        assert state.get("plan") == []
        assert state.get("past_steps") == []
        assert state.get("executed_tools") == []

        question = state["messages"][0].content
        self.questions.append(question)

        if question == FIRST_QUESTION:
            answer = (
                "ReAct: Shunyu Yao (2022); "
                "CoT: Jason Wei (2022). Gap: 0 years."
            )
            step = "first_request"

        elif question == SECOND_QUESTION:
            answer = (
                "BERT: Jacob Devlin (2018); "
                "DPO: Rafael Rafailov (2023). Gap: 5 years."
            )
            step = "second_request"

        else:
            raise AssertionError(
                f"Unexpected planning request: {question!r}"
            )

        return {
            "messages": [AIMessage(content=answer)],
            "past_steps": [(step, answer)],
            "executed_tools": [step],
        }


def test_sequential_complex_requests_do_not_reuse_prior_task_state():
    """Two complex questions in one thread receive independent plans."""

    fake_planner = FakePlanningWorkflow()

    def fake_classifier(state):
        return {"complexity": "complex"}

    def fake_load_profile(state):
        return {"profile": {}}

    def fake_remember(state):
        return {}

    with (
        patch(
            "app.graph.build_stage9_graph",
            return_value=fake_planner,
        ),
        patch(
            "app.graph.classify_complexity",
            new=fake_classifier,
        ),
        patch(
            "app.graph.load_profile",
            new=fake_load_profile,
        ),
        patch(
            "app.graph.remember",
            new=fake_remember,
        ),
    ):
        graph = build_stage10_graph()

    config = {
        "configurable": {
            "thread_id": "stage10-state-isolation-regression"
        },
        "recursion_limit": 40,
    }

    context = Context(
        user_id="stage10-regression-user"
    )

    # First complex request.
    first = graph.invoke(
        {
            "messages": [
                HumanMessage(content=FIRST_QUESTION)
            ]
        },
        config=config,
        context=context,
    )

    assert "Gap: 0 years" in first["messages"][-1].content

    # Second request uses the same thread and user.
    second = graph.invoke(
        {
            "messages": [
                HumanMessage(content=SECOND_QUESTION)
            ]
        },
        config=config,
        context=context,
    )

    assert "Gap: 5 years" in second["messages"][-1].content
    assert "ReAct" not in second["messages"][-1].content

    # Verify both requests were executed independently.
    assert fake_planner.questions == [
        FIRST_QUESTION,
        SECOND_QUESTION,
    ]

    # Conversation history must remain available.
    saved = graph.get_state(config).values

    user_messages = [
        message.content
        for message in saved["messages"]
        if isinstance(message, HumanMessage)
    ]

    assert user_messages == [
        FIRST_QUESTION,
        SECOND_QUESTION,
    ]

    # Only the second task's execution state should remain.
    assert saved.get("plan") == []


    # Verify that only the second request's planning results remain.
    saved_steps = saved.get("past_steps", [])

    assert len(saved_steps) == 1
    assert saved_steps[0][0] == "second_request"
    assert "Gap: 5 years" in saved_steps[0][1]


    assert saved.get("executed_tools") == [
        "second_request"
    ]
