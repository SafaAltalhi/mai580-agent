from typing import Annotated

from typing_extensions import TypedDict
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class State(TypedDict, total=False):
    """Shared state passed between the research assistant's graph nodes."""

    messages: Annotated[list[AnyMessage], add_messages]
    analysis: str
    draft: str
    intent: str