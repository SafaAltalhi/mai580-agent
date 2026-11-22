
"""Stage 11: Mock write confirmation regression tests."""

from unittest.mock import patch

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
)

from app.stage11_graph import stage11_agent


def test_mock_write_confirmation_is_accurate():
    """A mock write must not be presented as persistent storage."""

    tool_result = ToolMessage(
        content=(
            '{"status": "mock_saved", '
            '"title": "Stage 11 Verification", '
            '"message": "Mock operation completed."}'
        ),
        name="save_research_note",
        tool_call_id="mock-write-1",
    )

    state = {
        "messages": [
            HumanMessage(content="Save a research note."),
            tool_result,
        ]
    }

    with patch("app.stage11_graph.stage11_model") as mock_model:
        result = stage11_agent(state)

    response = result["messages"][0]

    assert isinstance(response, AIMessage)
    assert "simulated successfully" in response.content
    assert "no note was saved" in response.content
    assert "has been saved" not in response.content.lower()

    # The confirmation should not require another LLM call.
    mock_model.invoke.assert_not_called()


def test_failed_write_does_not_trigger_success_confirmation():
    """An unsuccessful write must not receive mock-success text."""

    tool_result = ToolMessage(
        content='{"status": "error", "message": "Invalid note."}',
        name="save_research_note",
        tool_call_id="failed-write-1",
    )

    state = {
        "messages": [
            HumanMessage(content="Save a research note."),
            tool_result,
        ]
    }

    with patch("app.stage11_graph.stage11_model") as mock_model:
        mock_model.invoke.return_value = AIMessage(
            content="The research note operation was not completed."
        )

        result = stage11_agent(state)

    response = result["messages"][0]

    assert "simulated successfully" not in response.content
    assert "not completed" in response.content

    # A failed tool result must bypass the success branch.
    mock_model.invoke.assert_called_once()
