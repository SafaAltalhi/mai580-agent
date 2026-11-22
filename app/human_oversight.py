
"""Stage 11: Human oversight for research assistant write tools."""

from langchain_core.messages import ToolMessage
from langgraph.types import Command, interrupt

from app.state import State
from app.tools import WRITE_TOOLS


def route_after_stage11_agent(state: State) -> str:
    """Route tool calls to approval or normal tool execution."""
    last = state["messages"][-1]
    calls = getattr(last, "tool_calls", None) or []

    if not calls:
        return "__end__"

    if any(call["name"] in WRITE_TOOLS for call in calls):
        return "approval"

    return "tools"


def approval(state: State) -> Command:
    """Review proposed tool calls before executing write actions."""
    last = state["messages"][-1]
    calls = last.tool_calls

    # This message also demonstrates node re-execution on resume.
    print("[Stage 11] Approval node entered.")

    # No tool execution or other side effects before interrupt.
    decision = interrupt({
        "question": "Approve these tool calls?",
        "tool_calls": [
            {
                "id": call["id"],
                "name": call["name"],
                "args": call["args"],
            }
            for call in calls
        ],
    })

    if not isinstance(decision, dict):
        raise ValueError("The approval decision must be a dictionary.")

    action = decision.get("action")

    if action == "approve":
        return Command(goto="tools")

    if action == "edit":
        edits = decision.get("edits", {})

        if not isinstance(edits, dict) or not edits:
            raise ValueError("Edit requires updated tool arguments.")

        call_ids = {call["id"] for call in calls}
        if not set(edits).issubset(call_ids):
            raise ValueError("Edits contain an unknown tool call ID.")

        updated_calls = []

        for call in calls:
            updated = dict(call)

            if call["id"] in edits:
                if call["name"] not in WRITE_TOOLS:
                    raise ValueError("Only write calls can be edited.")

                args = edits[call["id"]]

                if (
                    not isinstance(args, dict)
                    or not isinstance(args.get("title"), str)
                    or not isinstance(args.get("content"), str)
                ):
                    raise ValueError(
                        "Edited notes require a title and content."
                    )

                updated["args"] = {
                    "title": args["title"],
                    "content": args["content"],
                }

            updated_calls.append(updated)

        # Preserve the AI message ID so add_messages replaces it.
        edited_message = last.model_copy(
            update={"tool_calls": updated_calls}
        )

        return Command(
            goto="tools",
            update={"messages": [edited_message]},
        )

    if action == "reject":
        reason = decision.get("reason", "Not approved.")

        rejection_messages = [
            ToolMessage(
                content=f"Rejected by human reviewer: {reason}",
                tool_call_id=call["id"],
            )
            for call in calls
        ]

        return Command(
            goto="agent",
            update={"messages": rejection_messages},
        )

    raise ValueError(
        "Approval action must be approve, reject, or edit."
    )
