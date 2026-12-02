"""Stage 15 secured CLI for the existing research assistant.

Stage 12 monitoring is integrated into both initial runs and human-approval
resumptions. Graph execution happens once per turn. The local operational trace
is written by app.monitor, while LangSmith records nested LangGraph runs when
tracing is enabled.

This runs separately from the Stage 10 application.
The research note write tool is a mock operation.
"""

import argparse
import os
import uuid
from pathlib import Path

from dotenv import load_dotenv

# Load the project's .env before importing LangChain / LangGraph. In
# particular, override stale environment values left by a terminal session.
load_dotenv(Path(__file__).resolve().parent / ".env", override=True)

# Agent-addressed LangSmith traces must not also carry a legacy project/session
# destination. These settings were used by earlier tracing configurations.
for _key in (
    "LANGSMITH_PROJECT",
    "LANGCHAIN_PROJECT",
    "LANGCHAIN_SESSION",
):
    os.environ.pop(_key, None)

# Prevent research questions, user identifiers, tool arguments, and responses
# from being included in cloud traces. Local JSONL logging is metadata-only.
os.environ["LANGSMITH_HIDE_INPUTS"] = "true"
os.environ["LANGSMITH_HIDE_OUTPUTS"] = "true"

import langsmith as ls
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tracers.langchain import wait_for_all_tracers
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import GraphRecursionError
from langgraph.types import Command

from app.monitor import run_traced
from app.security_budget import CostBudgetCallback
from app.stage15_graph import build_stage15_graph
from app.state import Context


DB_PATH = Path("eval/stage15_cli_checkpoints.db")
RECURSION_LIMIT = 40


def configuration(thread_id: str) -> dict:
    """Preserve the thread identity for checkpoint recovery."""
    return {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": RECURSION_LIMIT,
        "callbacks": [CostBudgetCallback(max_calls=12, budget_usd=0.10)],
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


def monitored_invoke(graph, inputs, *, config: dict, context: Context) -> dict:
    """Execute the graph ONCE with local JSONL and optional LangSmith tracing.

    app.monitor.run_traced() consumes a LangGraph event stream and returns only
    operational trace metadata, not the graph's final messages. The existing
    SQLite checkpointer supplies the final state for show_answer(). This also
    handles a pending interrupt and Command(resume=...) without replaying tools.
    """
    tracing_enabled = (
        os.getenv("LANGSMITH_TRACING", "").strip().lower() == "true"
    )

    client = ls.Client(auto_batch_tracing=False) if tracing_enabled else None

    def execute() -> dict:
        return run_traced(
            graph,
            inputs,
            config=config,
            context=context,
        )

    if tracing_enabled:
        agent_id = os.getenv("LANGSMITH_AGENT_ID")
        environment = os.getenv("LANGSMITH_AGENT_ENVIRONMENT", "local")
        if not agent_id:
            raise RuntimeError(
                "LANGSMITH_TRACING=true requires LANGSMITH_AGENT_ID in .env"
            )

        execute = ls.traceable(
            name="MAI580-Stage15-Secured-Run",
            address=ls.agent_address(agent_id, environment),
            client=client,
            enabled=True,
        )(execute)

    try:
        trace = execute()

        # Read the state already checkpointed by graph.stream(). Never invoke
        # the graph a second time, particularly after a human approval.
        snapshot = graph.get_state(config)
        result = dict(snapshot.values or {})

        if trace["status"] == "interrupted" or snapshot.next:
            result["__interrupt__"] = True

        return result
    finally:
        if client is not None:
            try:
                wait_for_all_tracers()
                client.flush(timeout=20)
            except Exception as exc:
                # Cloud tracing is observational: a transient upload failure
                # must not redo agent actions or discard persisted state.
                print("LangSmith delivery warning:", type(exc).__name__)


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
        graph = build_stage15_graph(checkpointer=saver)

        print(
            "\nAI Research Assistant - Stage 15 "
            "(Validated Research + Human Oversight)"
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
                        f"python run_stage15.py --thread {thread_id}"
                    )
                    break

                try:
                    result = monitored_invoke(
                        graph,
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

            if question.lower() in ("exit", "quit"):
                break

            if question.lower() == "/new":
                thread_id = str(uuid.uuid4())
                print(f"New thread ID: {thread_id}")
                continue

            try:
                result = monitored_invoke(
                    graph,
                    {"messages": [HumanMessage(content=question)]},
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
