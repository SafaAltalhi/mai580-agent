from langchain_core.messages import AIMessage, SystemMessage

from app.llm import model
from app.state import State


# Stage 1: Single LLM node
def call_model(state: State) -> dict:
    """Call the language model and return its response."""
    reply = model.invoke(state["messages"])
    return {"messages": [reply]}


# Stage 2: Step 1 — Analyze the research question
def analyze(state: State) -> dict:
    prompt = SystemMessage(
        "Restate the researcher's question in one sentence "
        "and list the information needed to answer it."
    )

    return {
        "analysis": model.invoke(
            [prompt] + state["messages"]
        ).content
    }


# Stage 2: Step 2 — Generate a draft answer
def generate(state: State) -> dict:
    prompt = SystemMessage(
        f"You are an AI research assistant. "
        f"Research question analysis:\n{state['analysis']}"
    )

    return {
        "draft": model.invoke(
            [prompt] + state["messages"]
        ).content
    }


# Stage 2: Step 3 — Review the answer
def review(state: State) -> dict:
    prompt = SystemMessage(
        "Rewrite the draft so it is accurate, clear, "
        "professional, and under 120 words. "
        "If it states a fact you cannot verify, "
        "say so explicitly. "
        "Do not claim to have retrieved or verified "
        "research papers.\n\nDRAFT:\n"
        + state["draft"]
    )

    final = model.invoke([prompt]).content

    return {"messages": [AIMessage(content=final)]}