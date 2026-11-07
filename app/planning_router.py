
"""Stage 9: Route complex research tasks to the planning workflow."""

import re

from langchain_core.messages import HumanMessage

from app.rag_router import route_stage8


RESEARCH_ACTIONS = (
    "find",
    "retrieve",
    "list",
    "report",
    "compare",
    "calculate",
    "identify",
    "sort",
    "summarize",
    "evaluate",
)


def route_stage9(state: dict) -> str:
    """Select planning, policy RAG, or the research agent."""

    question = next(
        (
            message.content
            for message in reversed(state.get("messages", []))
            if isinstance(message, HumanMessage)
            and isinstance(message.content, str)
        ),
        "",
    )

    text = " ".join(question.lower().split())

    # Explicit requests for a research plan.
    explicit_planning = (
        text.startswith("/plan ")
        or bool(
            re.search(
                r"\b(plan|planning|multi-step|step-by-step)\b",
                text,
            )
        )
    )

    if explicit_planning:
        return "planning"

    # Preserve Stage 8 policy routing.
    existing_route = route_stage8(state)

    if existing_route == "policy_rag":
        return "policy_rag"

    # Route sufficiently complex, multi-action research tasks
    # to the planner.
    action_count = sum(
        bool(re.search(rf"\b{action}\b", text))
        for action in RESEARCH_ACTIONS
    )

    if action_count >= 3:
        return "planning"

    # Preserve the original research-agent behavior.
    return "agent"
