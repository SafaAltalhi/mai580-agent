
import io
import runpy
from contextlib import redirect_stdout
from unittest.mock import patch

from langgraph.errors import GraphRecursionError


def test_recursion_limit_handling():
    """Verify graceful handling of a recursion-limit error."""

    output = io.StringIO()

    with (
        patch("app.graph.build_graph") as mock_build,
        patch("builtins.input", side_effect=[
            "test-user",
            "Find research papers",
            "exit",
        ]),
        redirect_stdout(output),
    ):
        # Simulate the graph reaching its step limit
        mock_build.return_value.invoke.side_effect = (
            GraphRecursionError("Step budget exceeded")
        )

        runpy.run_path("run.py", run_name="__main__")

    # Verify the user receives a clear error message
    assert "I could not complete this request" in output.getvalue()

    # Verify the graph was called with the correct limit
    call_args = mock_build.return_value.invoke.call_args
    assert call_args.kwargs["config"]["recursion_limit"] == 40
