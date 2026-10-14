from langgraph.graph import StateGraph, START, END

from app.nodes import call_model
from app.state import State


def build_graph():
    """Build the Stage 1 graph with a single model node."""

    builder = StateGraph(State)

    builder.add_node("model", call_model)

    builder.add_edge(START, "model")
    builder.add_edge("model", END)

    return builder.compile()