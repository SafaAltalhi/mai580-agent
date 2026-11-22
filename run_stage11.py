
"""Interactive Stage 11 assistant with persistent human approval.

This runs separately from the Stage 10 application.
The research note write tool is a mock operation.
"""

import argparse
import uuid
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import GraphRecursionError
from langgraph.types import Command

from app.stage11_integrated_graph import build_stage11_integrated_graph
from app.state import Context


DB_PATH = Path("eval/stage11_cli_checkpoints.db")
RECURSION_LIMIT = 40


def configuration(thread_id: str) -> dict:
    """Preserve the thread identity for checkpoint recovery."""
    return {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": RECURSION_LIMIT,
    }


def pending_tool_calls(graph, config: dict) -> list[dict] | None:
    """Get proposed calls while human approval is pending."""
    snapshot = graph.get_state(config)

    if "approval" not in snapshot.next:
        return None

    for message in reversed(snapshot.values.get("messages", [])):
        if isinstance(message, AIMessage) and message.tool_calls:
            return message.tool_calls

    raise RuntimeError(
        "Approval is pending but no tool calls were found."
    )


def ask_decision(calls: list[dict]) -> dict | None:
    """Show proposed tool actions and collect a human decision."""
    print("\nAPPROVAL REQUIRED: no write tool has executed yet.")

    for index, call in enumerate(calls, start=1):
        print(f"\n{index}. {call['name']} (ID: {call['id']})")

        for key, value in call.get("args", {}).items():
            print(f"   {key}: {value}")

    while True:
        choice = input(
            "\nDecision [approve/reject/edit/later]> "
        ).strip().lower()

        if choice == "approve":
            return {"action": "approve"}

        if choice == "reject":
            reason = input("Reason (optional)> ").strip()
            return {
                "action": "reject",
                "reason": reason or "Not approved.",
            }

        if choice == "edit":
            write_calls = [
                call
                for call in calls
                if call["name"] == "save_research_note"
            ]

            if len(write_calls) != 1:
                print(
                    "Editing requires exactly one research note "
                    "tool call in this CLI."
                )
                continue

            call = write_calls[0]

            title = input("Revised title> ").strip()
            content = input("Revised content> ").strip()

            if not title or not content:
                print("Both title and content are required.")
                continue

            return {
                "action": "edit",
                "edits": {
                    call["id"]: {
                        "title": title,
                        "content": content,
                    }
                },
            }

        if choice == "later":
            return None

        print("Choose approve, reject, edit, or later.")


def show_answer(result: dict) -> None:
    """Print the final answer or report a pending interruption."""
    if "__interrupt__" in result:
        print("agent> Execution paused for human approval.")
        return

    for message in reversed(result.get("messages", [])):
        if (
            isinstance(message, AIMessage)
            and message.content
            and not message.tool_calls
        ):
            print(f"agent> {message.content}")
            return

    print("agent> No final response was produced.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--thread",
        help="Existing thread ID for resuming a pending approval",
    )
    args = parser.parse_args()

    user_id = ""

    while not user_id:
        user_id = input("Enter your user ID: ").strip()

    context = Context(user_id=user_id)
    thread_id = args.thread or str(uuid.uuid4())

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    with SqliteSaver.from_conn_string(str(DB_PATH)) as saver:
        graph = build_stage11_integrated_graph(
            checkpointer=saver
        )

        print(
            "\nAI Research Assistant - Stage 11 "
            "(Hybrid + Human Oversight)"
        )
        print(f"Thread ID: {thread_id}")
        print("Commands: /new, exit, quit")
        print("Write operations are MOCK actions.")

        while True:
            config = configuration(thread_id)

            calls = pending_tool_calls(graph, config)

            if calls is not None:
                decision = ask_decision(calls)

                if decision is None:
                    print("Approval remains pending in SQLite.")
                    print(
                        "Resume later with: "
                        f"python run_stage11.py --thread {thread_id}"
                    )
                    break

                try:
                    result = graph.invoke(
                        Command(resume=decision),
                        config=config,
                        context=context,
                    )
                except GraphRecursionError:
                    print(
                        "agent> Graph step limit reached "
                        "during resume."
                    )
                    continue

                show_answer(result)
                continue

            question = input("\nyou> ").strip()

            if not question:
                continue

            if question.lower() in {"exit", "quit"}:
                print("Session ended.")
                break

            if question.lower() == "/new":
                thread_id = str(uuid.uuid4())
                print(f"New thread ID: {thread_id}")
                continue

            try:
                result = graph.invoke(
                    {
                        "messages": [
                            HumanMessage(content=question)
                        ]
                    },
                    config=config,
                    context=context,
                )
            except GraphRecursionError:
                print(
                    "agent> Could not complete the request "
                    "within the step budget."
                )
                continue

            show_answer(result)


if __name__ == "__main__":
    main()
