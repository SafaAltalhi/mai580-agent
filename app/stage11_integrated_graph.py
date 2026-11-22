
"""Stage 11: Integrate human oversight with the Stage 10 hybrid agent."""

import re

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, END, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.store.memory import InMemoryStore

from app.graph import (
    build_stage10_workflow_graph,
    build_stage9_graph,
    make_stage10_planning_node,
    reset_task_execution_state,
)
from app.human_oversight import (
    approval,
    route_after_stage11_agent,
)
from app.hybrid import (
    classify_complexity,
    direct_answer,
    route_complexity,
)
from app.nodes import load_profile, remember
from app.stage11_graph import stage11_agent
from app.state import State, Context
from app.tools import STAGE11_TOOLS


def route_stage11_request(state: State) -> str:
    """Select the approval-capable path for potential write requests.

    This is an initial routing heuristic. The actual write
    protection is enforced when tool calls enter the approval node.
    """
    question = next(
        (
            message.content
            for message in reversed(state.get("messages", []))
            if isinstance(message, HumanMessage)
            and isinstance(message.content, str)
        ),
        "",
    ).casefold()

    direct_write = bool(
        re.search(
            r"\b(save|store|record|persist|archive|log)\b",
            question,
        )
    )

    note_creation = bool(
        re.search(r"\b(create|add|write)\b", question)
        and re.search(r"\b(note|notes)\b", question)
    )

    if direct_write or note_creation:
        return "write_candidate"

    return "research"


def build_stage11_integrated_graph(checkpointer=None, store=None):
    """Combine hybrid research routing with human approval for writes."""
    builder = StateGraph(
        State,
        context_schema=Context,
    )

    # Preserve memory and reset task-specific execution state.
    builder.add_node("reset_task", reset_task_execution_state)
    builder.add_node("load_profile", load_profile)
    builder.add_node("remember", remember)

    # Preserve Stage 10 hybrid execution branches.
    builder.add_node("classify_complexity", classify_complexity)
    builder.add_node("direct_answer", direct_answer)
    builder.add_node("workflow", build_stage10_workflow_graph())
    builder.add_node(
        "planner",
        make_stage10_planning_node(build_stage9_graph()),
    )

    # Add Stage 11 tool execution and human approval.
    builder.add_node("agent", stage11_agent)
    builder.add_node("tools", ToolNode(STAGE11_TOOLS))
    builder.add_node(
        "approval",
        approval,
        destinations=("tools", "agent"),
    )

    builder.add_edge(START, "reset_task")
    builder.add_edge("reset_task", "load_profile")

    # Select the research or write-capable branch.
    builder.add_conditional_edges(
        "load_profile",
        route_stage11_request,
        {
            "research": "classify_complexity",
            "write_candidate": "agent",
        },
    )

    # Stage 10 complexity routing.
    builder.add_conditional_edges(
        "classify_complexity",
        route_complexity,
        {
            "simple": "direct_answer",
            "predictable": "workflow",
            "complex": "planner",
        },
    )

    for node in ("direct_answer", "workflow", "planner"):
        builder.add_edge(node, "remember")

    # Read tools execute normally; write tools require approval.
    builder.add_conditional_edges(
        "agent",
        route_after_stage11_agent,
        {
            "tools": "tools",
            "approval": "approval",
            "__end__": "remember",
        },
    )

    builder.add_edge("tools", "agent")
    builder.add_edge("remember", END)

    saver = (
        checkpointer
        if checkpointer is not None
        else InMemorySaver()
    )

    memory_store = (
        store
        if store is not None
        else InMemoryStore()
    )

    return builder.compile(
        checkpointer=saver,
        store=memory_store,
    )
