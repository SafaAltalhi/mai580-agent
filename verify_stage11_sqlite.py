
"""Stage 11: Verify SQLite checkpoint persistence across restarts."""

import argparse
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from app.stage11_graph import build_stage11_graph
from app.state import Context


DB_PATH = Path("eval/stage11_sqlite_smoke.db")
THREAD_ID = "stage11-sqlite-test"

CONFIG = {
    "configurable": {"thread_id": THREAD_ID},
    "recursion_limit": 40,
}

CONTEXT = Context(user_id="stage11-test-user")


def fake_agent(state):
    """Request one mock write, then finish after execution."""
    last = state["messages"][-1]

    if isinstance(last, ToolMessage):
        return {
            "messages": [
                AIMessage(content="Approved mock note operation completed.")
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
                            "title": "SQLite Test",
                            "content": "Testing persistent human approval.",
                        },
                        "id": "sqlite-write-1",
                        "type": "tool_call",
                    }
                ],
            )
        ]
    }


def make_graph(saver):
    """Build a test graph without external LLM calls."""
    with (
        patch("app.stage11_graph.stage11_agent", new=fake_agent),
        patch(
            "app.stage11_graph.load_profile",
            new=lambda state: {"profile": {}},
        ),
        patch(
            "app.stage11_graph.remember",
            new=lambda state: {},
        ),
    ):
        return build_stage11_graph(checkpointer=saver)


def pause_test():
    """Pause before write and persist the pending approval."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    if DB_PATH.exists():
        raise SystemExit(
            "Test database already exists. "
            "Run --resume or remove the test database to restart."
        )

    with SqliteSaver.from_conn_string(str(DB_PATH)) as saver:
        graph = make_graph(saver)

        result = graph.invoke(
            {
                "messages": [
                    HumanMessage(content="Save a research note.")
                ]
            },
            config=CONFIG,
            context=CONTEXT,
        )

        assert "__interrupt__" in result

        pending = graph.get_state(CONFIG)
        assert pending.next

        # No write tool result should exist before approval.
        assert not any(
            isinstance(message, ToolMessage)
            for message in pending.values["messages"]
        )

        request = result["__interrupt__"][0].value
        assert request["tool_calls"][0]["name"] == (
            "save_research_note"
        )

        print("PAUSE PASSED")
        print("Write tool was NOT executed.")
        print("Pending approval saved to SQLite.")
        print(f"Database: {DB_PATH}")
        print(f"Thread ID: {THREAD_ID}")

    print("SQLite connection closed.")


def resume_test():
    """Restore the pending approval from SQLite."""
    if not DB_PATH.is_file():
        raise SystemExit(
            "No SQLite checkpoint found. Run --pause first."
        )

    with SqliteSaver.from_conn_string(str(DB_PATH)) as saver:
        graph = make_graph(saver)

        pending = graph.get_state(CONFIG)
        assert pending.next

        # Verify no write took place before approval.
        assert not any(
            isinstance(message, ToolMessage)
            for message in pending.values["messages"]
        )

        result = graph.invoke(
            Command(resume={"action": "approve"}),
            config=CONFIG,
            context=CONTEXT,
        )

        assert "__interrupt__" not in result

        successful_writes = [
            message
            for message in result["messages"]
            if isinstance(message, ToolMessage)
            and message.name == "save_research_note"
            and "mock_saved" in message.content
        ]

        assert len(successful_writes) == 1
        assert result["messages"][-1].content == (
            "Approved mock note operation completed."
        )
        assert not graph.get_state(CONFIG).next

        print("RESUME PASSED")
        print("Pending approval restored from SQLite.")
        print("Exactly one mock write completed after approval.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode",
        choices=["pause", "resume"],
    )
    args = parser.parse_args()

    if args.mode == "pause":
        pause_test()
    else:
        resume_test()
