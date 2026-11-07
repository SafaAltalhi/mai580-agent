
# Stage 8: Policy Question Router

from langchain_core.messages import HumanMessage


POLICY_SIGNALS = (
    "policy",
    "policies",
    "disclos",
    "authorship",
    "listed as an author",
    "citation",
    "ai-suggested",
    "review protocol",
    "full-text study",
    "screening",
    "retain",
    "restricted research",
    "ethics approval",
    "human interview",
    "replication package",
    "research data",
    "collaborator",
    "peer reviewer",
    "confidential manuscript",
    "withdraw",
    "research training project",
    "research log",
)


def route_stage8(state: dict) -> str:
    """Route policy questions to RAG and other questions to the agent."""

    # Find the latest user message in the conversation.
    latest_question = next(
        (
            message.content
            for message in reversed(state.get("messages", []))
            if isinstance(message, HumanMessage)
            and isinstance(message.content, str)
        ),
        "",
    )

    question = latest_question.lower()

    if any(signal in question for signal in POLICY_SIGNALS):
        return "policy_rag"

    return "agent"
