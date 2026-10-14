from app.llm import model
from app.state import State


def call_model(state: State) -> dict:
    """Call the language model and return its response."""

    reply = model.invoke(state["messages"])

    return {"messages": [reply]}