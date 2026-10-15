
import pytest

from langchain_core.messages import HumanMessage
from app.graph import build_stage3_graph


@pytest.mark.parametrize("text,expected_intent", [
    (
        "What is self-attention in transformers?",
        "ai_concept",
    ),
    (
        "Compare BERT and GPT models.",
        "paper_comparison",
    ),
    (
        "What are the limitations of evaluating an AI model on one benchmark?",
        "research_methods",
    ),
])
def test_router(text, expected_intent):
    graph = build_stage3_graph()

    out = graph.invoke({
        "messages": [HumanMessage(content=text)]
    })

    assert out["intent"] == expected_intent
