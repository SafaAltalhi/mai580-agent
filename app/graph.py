
from langgraph.graph import StateGraph, START, END

from app.state import State
from app.nodes import call_model, analyze, generate, review


def build_graph():
    """Build the Stage 2 sequential research workflow."""

    builder = StateGraph(State)

    # Add the three workflow nodes
    builder.add_node("analyze", analyze)
    builder.add_node("generate", generate)
    builder.add_node("review", review)

    # Connect the nodes in a fixed sequence
    builder.add_edge(START, "analyze")
    builder.add_edge("analyze", "generate")
    builder.add_edge("generate", "review")
    builder.add_edge("review", END)

    return builder.compile()

def build_stage1_graph():
    """Recreate the Stage 1 single-node baseline for comparison."""

    builder = StateGraph(State)

    builder.add_node("model", call_model)

    builder.add_edge(START, "model")
    builder.add_edge("model", END)

    return builder.compile()
