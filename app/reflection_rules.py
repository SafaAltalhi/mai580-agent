"""Stage 15 pure retry and evidence helpers (offline-testable; no LLM imports)."""
from __future__ import annotations
import json
import re
from pathlib import Path

MAX_RETRIES = 2


def decide_next(score: float, retry_count: int, *, validator_failed: bool = False) -> str:
    """Pass, request a bounded re-answer, or abstain; never loop endlessly."""
    if validator_failed:
        return "abstain"
    if score >= 1.0:
        return "respond"
    if 0 <= retry_count < MAX_RETRIES:
        return "add_critique"
    return "abstain"


def reset_fields() -> dict:
    """Per-request (not per-thread) reflection state."""
    return {
        "evaluation_score": 0.0,
        "critique": [],
        "retry_count": 0,
        "abstained": False,
        "validator_failed": False,
        "retrieved_docs": [],
    }


def compact_catalogue(path: Path, char_limit: int = 6500) -> str:
    """Independent local catalogue evidence (not the candidate answer itself)."""
    if not path.is_file():
        return ""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            return ""
        safe = []
        for row in data:
            if isinstance(row, dict):
                safe.append({k: row[k] for k in
                             ("id", "title", "first_author", "year", "keywords")
                             if k in row})
        return json.dumps(safe, ensure_ascii=False)[:char_limit]
    except (OSError, ValueError, TypeError):
        return ""


def unique_current_messages(messages: list, type_name: str = "tool") -> list[str]:
    """Only capture tool results after the most recent real user request."""
    last_human = -1
    for i, msg in enumerate(messages):
        if getattr(msg, "type", None) == "human":
            last_human = i
    return [str(getattr(msg, "content", ""))[:4000] for msg in messages[last_human + 1:]
            if getattr(msg, "type", None) == type_name]


# Applied to BOTH Stage-14 OFF and Stage-15 ON answers for a comparable
# text-derived abstention proxy. Not an independently verified gold label.
_ABSTENTION_MARKERS = tuple(re.compile(p, re.I) for p in (
    r"\bi (?:cannot|can't|could not) (?:provide|verify|confirm|determine|find)\b",
    r"\bi (?:do not|don't) have (?:enough|access to|sufficient)\b",
    r"\b(?:insufficient|not enough) (?:reliable )?(?:evidence|information|data)\b",
    r"\bunable to (?:verify|confirm|provide|determine)\b",
    r"\b(?:no verified|no reliable) source\b",
    r"\bi (?:would rather|must) (?:abstain|decline)\b",
))

def abstention_proxy(answer: str) -> bool:
    """Same rule for both groups; explicitly a proxy, not human adjudication."""
    return bool(isinstance(answer,str) and any(p.search(answer) for p in _ABSTENTION_MARKERS))
