
"""Stage 10: Regression tests for complexity routing safeguards."""

from unittest.mock import patch

import pytest

from langchain_core.messages import HumanMessage

from app.hybrid import Complexity, classify_complexity


@pytest.mark.parametrize(
    "question, model_prediction, expected",
    [
        (
            "Find ReAct and BERT, report their first authors "
            "and publication years, and calculate the year difference.",
            "predictable",
            "complex",
        ),
        (
            "Plan a multi-step comparison of three research papers.",
            "simple",
            "complex",
        ),
        (
            "According to our research-policy documents, "
            "when must generative AI use be disclosed?",
            "predictable",
            "predictable",
        ),
        (
            "What is an AI agent?",
            "simple",
            "simple",
        ),
    ],
)
def test_complexity_routing_guardrails(
    question,
    model_prediction,
    expected,
):
    """Verify that planning safeguards correct unsafe classifications."""

    state = {
        "messages": [
            HumanMessage(content=question)
        ]
    }

    with patch("app.hybrid.classifier_llm") as mock_classifier:
        mock_classifier.invoke.return_value = Complexity(
            level=model_prediction
        )

        result = classify_complexity(state)

        mock_classifier.invoke.assert_called_once()

    assert result["complexity"] == expected
