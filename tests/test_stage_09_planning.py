
"""Stage 9: Automated tests for planning and replanning safety."""

from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage, HumanMessage

from app.planning import (
    Decision,
    MAX_PLAN_EXECUTIONS,
    make_executor,
    replanner,
    should_continue,
)


def test_executor_reuses_previous_results():
    """Verify that the executor receives results from earlier steps."""

    react_graph = Mock()
    react_graph.invoke.return_value = {
        "messages": [
            AIMessage(content="ReAct was published in 2022.")
        ]
    }

    executor = make_executor(react_graph)

    state = {
        "plan": ["Compare the ReAct and CoT papers."],
        "past_steps": [
            ("Find the ReAct paper.", "First author: Shunyu Yao.")
        ],
    }

    result = executor(state)

    prompt = react_graph.invoke.call_args.args[0]["messages"][0].content

    assert "Find the ReAct paper." in prompt
    assert "Shunyu Yao" in prompt
    assert "Compare the ReAct and CoT papers." in prompt

    assert result["past_steps"] == [
        (
            "Compare the ReAct and CoT papers.",
            "ReAct was published in 2022.",
        )
    ]


def test_replanner_does_not_repeat_last_step():
    """Verify that an identical failed step is not scheduled again."""

    failed_step = "Summarize the ReAct paper."
    next_step = "Compare available paper metadata."

    state = {
        "messages": [
            HumanMessage(content="Compare ReAct and CoT.")
        ],
        "plan": [failed_step, next_step],
        "past_steps": [
            (failed_step, "The paper content is unavailable.")
        ],
    }

    decision = Decision(
        done=False,
        remaining_steps=[failed_step, next_step],
    )

    with patch("app.planning.replanner_llm") as mock_llm:
        mock_llm.invoke.return_value = decision

        result = replanner(state)

    assert result["plan"] == [next_step]
    assert failed_step not in result["plan"]
    assert should_continue(result) == "executor"


def test_replanner_stops_at_execution_limit():
    """Verify that the planner stops after the maximum attempts."""

    state = {
        "messages": [
            HumanMessage(content="Compare research papers.")
        ],
        "plan": ["Summarize an unavailable paper."],
        "past_steps": [
            (f"Attempt {i}", "No evidence found.")
            for i in range(MAX_PLAN_EXECUTIONS)
        ],
    }

    with patch("app.planning.replanner_llm") as mock_llm:
        result = replanner(state)

    assert result["plan"] == []
    assert should_continue(result) == "__end__"

    final_message = result["messages"][-1].content

    assert "execution limit" in final_message.lower()
    assert "incomplete" in final_message.lower()

    # No additional LLM call should be made.
    mock_llm.invoke.assert_not_called()
