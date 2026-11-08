from typing import Annotated
from dataclasses import dataclass
from typing_extensions import TypedDict
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
import operator


class State(TypedDict, total=False):
    """Shared state passed between the research assistant's graph nodes."""

    messages: Annotated[list[AnyMessage], add_messages]
    analysis: str
    draft: str
    intent: str
    profile: dict

        # Stage 9: Planning state
    plan: list[str]
    past_steps: Annotated[list[tuple[str, str]], operator.add]
    executed_tools: Annotated[list[str], operator.add]

    # Stage 10: Hybrid architecture
    complexity: str


# Stage 7: Runtime user identity
@dataclass(frozen=True)
class Context:
    """User identity provided by the application at runtime."""

    user_id: str
