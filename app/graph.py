
from langgraph.graph import StateGraph, START, END

from app.state import State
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
def build_graph():
    builder = StateGraph(State)

    # Classification node
    builder.add_node("classify", classify)

    # Research-specific answer nodes
    builder.add_node("answer_paper_info", answer_paper_info)
    builder.add_node("answer_paper_comparison", answer_paper_comparison)
    builder.add_node("answer_ai_concept", answer_ai_concept)
    builder.add_node("answer_research_methods", answer_research_methods)
    builder.add_node("answer_other", answer_other)

    # Start by classifying the user's request
    builder.add_edge(START, "classify")

    # Route each intent to its corresponding answer node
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

    # Every answer node terminates the workflow
    builder.add_edge("answer_paper_info", END)
    builder.add_edge("answer_paper_comparison", END)
    builder.add_edge("answer_ai_concept", END)
    builder.add_edge("answer_research_methods", END)
    builder.add_edge("answer_other", END)

    return builder.compile()
