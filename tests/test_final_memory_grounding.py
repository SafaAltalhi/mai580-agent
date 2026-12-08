"""Offline regression tests for profile-grounded validation (no LLM calls)."""
from langchain_core.messages import HumanMessage
from app.reflection import get_evidence, profile_evidence_for_personal_question


def test_profile_evidence_supports_citation_preference():
    state = {
        "messages": [HumanMessage(content="What citation style do I prefer for my research notes?")],
        "profile": {"programme": "AI master's", "completed": [],
                    "preferences": ["IEEE citation style"]},
    }
    kind, evidence = get_evidence(state)
    assert kind == "user_stated_profile"
    assert "IEEE citation style" in evidence


def test_profile_is_not_used_as_external_research_evidence():
    state = {
        "messages": [HumanMessage(content="Who was the first author of the ReAct paper?")],
        "profile": {"preferences": ["IEEE citation style"]},
    }
    kind, evidence = get_evidence(state)
    assert kind != "user_stated_profile"
    assert "IEEE citation style" not in evidence


def test_missing_profile_does_not_create_fake_evidence():
    state = {"messages": [HumanMessage(content="What citation style do I prefer?")],
             "profile": {}}
    assert profile_evidence_for_personal_question(state) == ""
