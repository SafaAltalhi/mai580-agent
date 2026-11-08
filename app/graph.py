from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Overwrite
from app.state import State
from app.tools import TOOLS
from langgraph.store.memory import InMemoryStore
from app.state import Context
from app.nodes import agent_stage7, load_profile, remember
from langchain_core.messages import AIMessage, HumanMessage
import re

from app.catalogue_workflow import (
    ARXIV_ID_PATTERN,
    build_stage10_catalogue_workflow,
)
from app.rag_router import route_stage8
from app.rag_workflow import build_stage8_workflow_graph
from app.planning import planner, make_executor, replanner, should_continue
from app.planning_router import route_stage9
from app.hybrid import (
    classify_complexity,
    direct_answer,
    route_complexity,
)
from app.nodes import (
    call_model,
    analyze,
    generate,
    review,
    classify,
    route_by_intent,
    answer_paper_info,
    answer_paper_comparison,
    answer_ai_concept,
    answer_research_methods,
    answer_other,
    agent,
    agent_stage6,
    final_answer,
)


# Stage 1: Single LLM baseline


def build_stage1_graph():
    builder = StateGraph(State)
    builder.add_node("model", call_model)
    builder.add_edge(START, "model")
    builder.add_edge("model", END)
    return builder.compile()


# Stage 2: Sequential workflow


def build_stage2_graph():
    builder = StateGraph(State)
    builder.add_node("analyze", analyze)
    builder.add_node("generate", generate)
    builder.add_node("review", review)
    builder.add_edge(START, "analyze")
    builder.add_edge("analyze", "generate")
    builder.add_edge("generate", "review")
    builder.add_edge("review", END)
    return builder.compile()


# Stage 3: Conditional routing


def build_stage3_graph():
    builder = StateGraph(State)
    builder.add_node("classify", classify)
    builder.add_node("answer_paper_info", answer_paper_info)
    builder.add_node(
        "answer_paper_comparison",
        answer_paper_comparison,
    )
    builder.add_node("answer_ai_concept", answer_ai_concept)
    builder.add_node(
        "answer_research_methods",
        answer_research_methods,
    )
    builder.add_node("answer_other", answer_other)
    builder.add_edge(START, "classify")
    builder.add_conditional_edges(
        "classify",
        route_by_intent,
        {
            "paper_info": "answer_paper_info",
            "paper_comparison": "answer_paper_comparison",
            "ai_concept": "answer_ai_concept",
            "research_methods": "answer_research_methods",
            "other": "answer_other",
        },
    )
    for node in [
        "answer_paper_info",
        "answer_paper_comparison",
        "answer_ai_concept",
        "answer_research_methods",
        "answer_other",
    ]:
        builder.add_edge(node, END)
    return builder.compile()


# Stage 4: Tool use (one tool round)


def build_stage4_graph():
    builder = StateGraph(State)
    # Classify the user's research question
    builder.add_node("classify", classify)
    # Tool-enabled agent
    builder.add_node("agent", agent)
    # Execute requested tool calls
    builder.add_node("tools", ToolNode(TOOLS))
    # Generate final answer from tool results
    builder.add_node("final_answer", final_answer)
    # Answer nodes for requests that do not need tools
    builder.add_node("answer_ai_concept", answer_ai_concept)
    builder.add_node(
        "answer_research_methods",
        answer_research_methods,
    )
    builder.add_node("answer_other", answer_other)
    # Start with classification
    builder.add_edge(START, "classify")
    # Route research-paper requests to the tool-enabled agent
    builder.add_conditional_edges(
        "classify",
        route_by_intent,
        {
            "paper_info": "agent",
            "paper_comparison": "agent",
            "ai_concept": "answer_ai_concept",
            "research_methods": "answer_research_methods",
            "other": "answer_other",
        },
    )
    # If the agent requests tools, execute them.
    # Otherwise, finish.
    builder.add_conditional_edges(
        "agent",
        tools_condition,
    )
    # Only one tool round in Stage 4
    builder.add_edge("tools", "final_answer")
    builder.add_edge("final_answer", END)
    # Direct answer branches
    builder.add_edge("answer_ai_concept", END)
    builder.add_edge("answer_research_methods", END)
    builder.add_edge("answer_other", END)
    return builder.compile()


# Stage 5: ReAct Agent Loop


def build_stage5_graph():
    """Build an agent that can use tools repeatedly."""
    builder = StateGraph(State)
    # Tool-enabled language model
    builder.add_node("agent", agent)
    # Execute requested research tools
    builder.add_node("tools", ToolNode(TOOLS))
    # Start with the agent
    builder.add_edge(START, "agent")
    # Call tools if requested; otherwise stop
    builder.add_conditional_edges(
        "agent",
        tools_condition,
    )
    # Return tool results to the agent
    builder.add_edge("tools", "agent")
    return builder.compile()


# Stage 6: Short-Term Memory


def build_stage6_graph(checkpointer=None, trim_enabled=True):
    """Build a ReAct agent with conversation memory."""
    builder = StateGraph(State)
    builder.add_node(
    "agent",
    agent_stage6 if trim_enabled else agent,
)
    builder.add_node("tools", ToolNode(TOOLS))
    # ReAct loop
    builder.add_edge(START, "agent")
    builder.add_conditional_edges(
        "agent",
        tools_condition,
    )
    builder.add_edge("tools", "agent")
    # Stage 6: Enable checkpointing
    saver = (
        checkpointer
        if checkpointer is not None
        else InMemorySaver()
    )
    return builder.compile(checkpointer=saver)


# Stage 7: Long-Term Memory Graph


def build_stage7_graph(checkpointer=None, store=None):
    """Build a research assistant with cross-thread user memory."""
    builder = StateGraph(
        State,
        context_schema=Context,
    )
    # Add long-term memory nodes.
    builder.add_node("load_profile", load_profile)
    builder.add_node("remember", remember)
    # Reuse the research agent and tools.
    builder.add_node("agent", agent_stage7)
    builder.add_node("tools", ToolNode(TOOLS))
    # Load the user profile before the agent responds.
    builder.add_edge(START, "load_profile")
    builder.add_edge("load_profile", "agent")
    # Preserve the ReAct tool-use loop.
    builder.add_conditional_edges(
        "agent",
        tools_condition,
        {
            "tools": "tools",
            "__end__": "remember",
        },
    )
    builder.add_edge("tools", "agent")
    # Save updated profile after the final response.
    builder.add_edge("remember", END)
    # Support dependency injection for tests.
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


# Stage 8: Integrated RAG Research Assistant


def stage8_policy_rag(state: State) -> dict:
    """Answer policy questions using the grounded RAG workflow."""
    question = next(
        (
            message.content
            for message in reversed(state.get("messages", []))
            if isinstance(message, HumanMessage)
            and isinstance(message.content, str)
        ),
        "",
    )
    if not question:
        return {
            "messages": [
                AIMessage(
                    content="Please provide a research-policy question."
                )
            ]
        }
    rag_graph = build_stage8_workflow_graph()
    result = rag_graph.invoke(
        {"question": question}
    )
    return {
        "messages": [
            AIMessage(content=result["answer"])
        ]
    }


def build_stage8_graph(checkpointer=None, store=None):
    """Build the Stage 8 agent with policy routing and RAG."""
    builder = StateGraph(
        State,
        context_schema=Context,
    )
    # Preserve Stage 7 long-term memory.
    builder.add_node("load_profile", load_profile)
    builder.add_node("remember", remember)
    # Preserve the existing research agent and tools.
    builder.add_node("agent", agent_stage7)
    builder.add_node("tools", ToolNode(TOOLS))
    # Add the Stage 8 grounded RAG branch.
    builder.add_node("policy_rag", stage8_policy_rag)
    builder.add_edge(START, "load_profile")
    # Route policy questions to RAG and other questions
    # to the existing research agent.
    builder.add_conditional_edges(
        "load_profile",
        route_stage8,
        {
            "policy_rag": "policy_rag",
            "agent": "agent",
        },
    )
    # Preserve the ReAct research-tool loop.
    builder.add_conditional_edges(
        "agent",
        tools_condition,
        {
            "tools": "tools",
            "__end__": "remember",
        },
    )
    builder.add_edge("tools", "agent")
    # Both paths update long-term memory.
    builder.add_edge("policy_rag", "remember")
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


# Stage 9: Planning Graph


def build_stage9_graph():
    """Build the Plan-Execute-Replan research workflow."""
    # Reuse the Stage 5 ReAct agent without a checkpointer.
    react_graph = build_stage5_graph()
    builder = StateGraph(State)
    # Add the planning nodes.
    builder.add_node("planner", planner)
    builder.add_node("executor", make_executor(react_graph))
    builder.add_node("replanner", replanner)
    # Create the initial plan.
    builder.add_edge(START, "planner")
    # Execute the first step.
    builder.add_edge("planner", "executor")
    # Review progress after each executed step.
    builder.add_edge("executor", "replanner")
    # Continue executing or finish.
    builder.add_conditional_edges(
        "replanner",
        should_continue,
        {
            "executor": "executor",
            "__end__": END,
        },
    )
    return builder.compile()


# Stage 9: Integrated Planning, RAG, and Research Agent


def build_stage9_integrated_graph(checkpointer=None, store=None):
    """Build the research assistant with planning intent routing."""
    # Compile the Stage 9 planning workflow once.
    planning_workflow = build_stage9_graph()
    def planning_node(state: State) -> dict:
        """Execute the planning workflow for the latest user request."""
        question = next(
            (
                message.content
                for message in reversed(state.get("messages", []))
                if isinstance(message, HumanMessage)
                and isinstance(message.content, str)
            ),
            "",
        )
        if not question:
            return {
                "messages": [
                    AIMessage(content="Please provide a research request.")
                ]
            }
        # Run planning in its own state so previous conversation
        # steps do not mix with this request's execution plan.
        result = planning_workflow.invoke(
            {
                "messages": [HumanMessage(content=question)],
                "plan": [],
                "past_steps": [],
                "executed_tools": [],
            },
            config={"recursion_limit": 40},
        )
        final_answer = next(
            (
                str(message.content)
                for message in reversed(result.get("messages", []))
                if isinstance(message, AIMessage)
                and message.content
            ),
            "The planning workflow did not produce a final answer.",
        )
        # Preserve the completed steps and tool calls in the
        # parent graph for inspection and debugging.
        return {
            "messages": [AIMessage(content=final_answer)],
            "past_steps": result.get("past_steps", []),
            "executed_tools": result.get("executed_tools", []),
        }
    builder = StateGraph(
        State,
        context_schema=Context,
    )
    # Preserve long-term memory.
    builder.add_node("load_profile", load_profile)
    builder.add_node("remember", remember)
    # Preserve the research agent and ReAct tools.
    builder.add_node("agent", agent_stage7)
    builder.add_node("tools", ToolNode(TOOLS))
    # Preserve Workflow RAG.
    builder.add_node("policy_rag", stage8_policy_rag)
    # Add Stage 9 planning.
    builder.add_node("planning", planning_node)
    builder.add_edge(START, "load_profile")
    # Route each request to the appropriate workflow.
    builder.add_conditional_edges(
        "load_profile",
        route_stage9,
        {
            "policy_rag": "policy_rag",
            "agent": "agent",
            "planning": "planning",
        },
    )
    # Preserve the ReAct loop.
    builder.add_conditional_edges(
        "agent",
        tools_condition,
        {
            "tools": "tools",
            "__end__": "remember",
        },
    )
    builder.add_edge("tools", "agent")
    # All three paths return through long-term memory.
    builder.add_edge("policy_rag", "remember")
    builder.add_edge("planning", "remember")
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


# Stage 10: Predictable workflow selection


def route_predictable_workflow(state: State) -> str:
    """Select the appropriate fixed workflow."""
    question = next(
        (
            message.content
            for message in reversed(state.get("messages", []))
            if isinstance(message, HumanMessage)
            and isinstance(message.content, str)
        ),
        "",
    )
    # Policy questions require document-grounded RAG.
    if route_stage8(state) == "policy_rag":
        return "policy_rag"
    # Paper metadata requests with arXiv IDs use the catalogue.
    if re.search(ARXIV_ID_PATTERN, question):
        return "catalogue"
    # Avoid sending unrelated questions to policy retrieval.
    return "unsupported"


def unsupported_predictable_request(state: State) -> dict:
    """Abstain when neither fixed workflow supports the request."""
    return {
        "messages": [
            AIMessage(
                content=(
                    "I cannot reliably answer this request "
                    "using the available fixed workflows. "
                    "Please provide an arXiv identifier for "
                    "paper metadata, or ask a question about "
                    "the research-policy documents."
                )
            )
        ]
    }


# Stage 10: Predictable research workflows


def build_stage10_workflow_graph():
    """Compile the predictable research workflows."""
    builder = StateGraph(State)
    # Workflow A: Document-grounded policy RAG.
    builder.add_node(
        "policy_rag",
        stage8_policy_rag,
    )
    # Workflow B: Compiled catalogue subgraph.
    builder.add_node(
        "catalogue",
        build_stage10_catalogue_workflow(),
    )
    # Safe fallback for unsupported requests.
    builder.add_node(
        "unsupported",
        unsupported_predictable_request,
    )
    # Select the appropriate predictable workflow.
    builder.add_conditional_edges(
        START,
        route_predictable_workflow,
        {
            "policy_rag": "policy_rag",
            "catalogue": "catalogue",
            "unsupported": "unsupported",
        },
    )
    builder.add_edge("policy_rag", END)
    builder.add_edge("catalogue", END)
    builder.add_edge("unsupported", END)
    return builder.compile()


def make_stage10_planning_node(planning_workflow):
    """Isolate each new planning request from earlier task executions.

    The parent graph retains the full chat history for short-term memory,
    while the planning subgraph receives only the latest user request.
    """

    def run_planning(state: State) -> dict:
        question = next(
            (
                message.content
                for message in reversed(state.get("messages", []))
                if isinstance(message, HumanMessage)
                and isinstance(message.content, str)
            ),
            "",
        )
        if not question:
            return {
                "messages": [
                    AIMessage(content="Please provide a research request.")
                ]
            }
        # Start every planning execution with fresh task-local state.
        result = planning_workflow.invoke(
            {
                "messages": [HumanMessage(content=question)],
                "plan": [],
                "past_steps": [],
                "executed_tools": [],
            },
            config={"recursion_limit": 40},
        )
        answer = next(
            (
                str(message.content)
                for message in reversed(result.get("messages", []))
                if isinstance(message, AIMessage) and message.content
            ),
            "The planning workflow did not produce a final answer.",
        )
        return {
            "messages": [AIMessage(content=answer)],
            "past_steps": result.get("past_steps", []),
            "executed_tools": result.get("executed_tools", []),
        }

    return run_planning


def reset_task_execution_state(state: State) -> dict:
    """Clear previous task execution data while preserving conversation memory."""
    return {
        "analysis": "",
        "draft": "",
        "intent": "",
        "plan": [],
        "past_steps": Overwrite([]),
        "executed_tools": Overwrite([]),
        "complexity": "",
    }


# Stage 10: Hybrid Architecture


def build_stage10_graph(checkpointer=None, store=None):
    """Build the hybrid AI Research Assistant."""
    workflow_graph = build_stage10_workflow_graph()
    planner_graph = build_stage9_graph()
    builder = StateGraph(
        State,
        context_schema=Context,
    )
    # Reset task-specific state at the beginning of each request.
    builder.add_node(
        "reset_task",
        reset_task_execution_state,
    )
    # Preserve user memory and select the appropriate architecture.
    builder.add_node("load_profile", load_profile)
    builder.add_node("remember", remember)
    builder.add_node("classify_complexity", classify_complexity)

    # Add the three execution architectures.
    builder.add_node("direct_answer", direct_answer)
    builder.add_node("workflow", workflow_graph)
    builder.add_node(
        "planner",
        make_stage10_planning_node(planner_graph),
    )
    builder.add_edge(START, "reset_task")
    builder.add_edge("reset_task", "load_profile")
    builder.add_edge("load_profile", "classify_complexity")
    builder.add_conditional_edges(
        "classify_complexity",
        route_complexity,
        {
            "simple": "direct_answer",
            "predictable": "workflow",
            "complex": "planner",
        },
    )
    # All paths return through long-term memory.
    builder.add_edge("direct_answer", "remember")
    builder.add_edge("workflow", "remember")
    builder.add_edge("planner", "remember")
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


# Current application architecture


def build_graph():
    """Return the latest AI Research Assistant with hybrid routing."""
    return build_stage10_graph()
