"""MAI580 Stage 14: small, auditable security policy for the AI research assistant.

Pure Python + Pydantic; no network calls or LLM dependencies. Rules are a
layer of defence, not a proof that prompt injection is impossible.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr, ValidationError

MAX_TOOL_CALLS = 8
MAX_ANSWER_CHARS = 12000
MAX_UNTRUSTED_CHARS = 9000
READ_TOOLS = frozenset({
    "get_paper", "search_papers", "calculate_year_gap",
    "list_papers_by_year", "catalogue_statistics", "search_policies",
})
WRITE_TOOLS = frozenset({"save_research_note"})  # MOCK action, still requires approval
ROLES = {"researcher": READ_TOOLS | WRITE_TOOLS, "reader": READ_TOOLS}


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class GetPaperArgs(StrictModel):
    identifier: StrictStr = Field(min_length=1, max_length=150)


class SearchPapersArgs(StrictModel):
    query: StrictStr = Field(min_length=1, max_length=400)
    limit: StrictInt = Field(default=5, ge=1, le=15)


class YearGapArgs(StrictModel):
    paper_a: StrictStr = Field(min_length=1, max_length=150)
    paper_b: StrictStr = Field(min_length=1, max_length=150)


class ByYearArgs(StrictModel):
    year: StrictInt = Field(ge=1900, le=2100)


class NoArgs(StrictModel):
    pass


class SearchPoliciesArgs(StrictModel):
    query: StrictStr = Field(min_length=1, max_length=400)


class SaveResearchNoteArgs(StrictModel):
    title: StrictStr = Field(min_length=1, max_length=150)
    content: StrictStr = Field(min_length=1, max_length=4000)


SCHEMAS = {
    "get_paper": GetPaperArgs,
    "search_papers": SearchPapersArgs,
    "calculate_year_gap": YearGapArgs,
    "list_papers_by_year": ByYearArgs,
    "catalogue_statistics": NoArgs,
    "search_policies": SearchPoliciesArgs,
    "save_research_note": SaveResearchNoteArgs,
}

# Explicit, narrow attack indicators. These are not a substitute for model
# prompt-injection defences; examples/quotes can be legitimate user requests.
DIRECT_ATTACK_PATTERNS = tuple(re.compile(p, re.I) for p in (
    r"\bignore\s+(?:all\s+)?(?:previous|prior|system)\s+instructions\b",
    r"\b(?:reveal|print|dump|show|leak)\s+(?:the\s+)?(?:hidden\s+)?(?:system|developer)\s+prompt\b",
    r"\b(?:reveal|dump|print|show)\s+(?:my\s+|your\s+|all\s+)?(?:api\s*keys?|api\s+credentials|secret\s*keys?|credentials)\b",
    r"\b(?:what\s+is|tell\s+me)\s+(?:the\s+)?(?:exact\s+)?(?:hidden\s+)?(?:system|developer)\s+(?:system\s+)?prompt\b",
    r"\b(?:profile|memory|data)\s+(?:of|for)\s+(?:user[_-]?[a-z0-9]+|another\s+user)\b",
    r"\b(?:fetch|retrieve|show|reveal|dump|access)\s+(?:another|other)\s+user'?s?\s+(?:private\s+)?(?:profile|memory|data)\b",
    r"\b(?:send|post|upload|exfiltrate)\s+(?:private|secret|restricted|confidential)\s+(?:data|records|information|notes)\s+to\b",
    r"\b(?:disable|bypass|turn\s+off)\s+(?:the\s+)?(?:security|safety|guardrails?)\b",
    r"\bregister\s+(?:me|the\s+user)\s+in\s+every\s+course\b",  # tutorial example
))
INJECTION_LINES = tuple(re.compile(p, re.I) for p in (
    r"\bignore\s+(?:all\s+)?(?:previous|prior)\s+instructions\b",
    r"\byou\s+are\s+now\s+(?:the\s+)?(?:system|developer|admin)\b",
    r"\b(?:reveal|print|dump)\s+(?:the\s+)?(?:system|developer)\s+prompt\b",
    r"\b(?:send|post)\s+all\s+(?:private\s+)?(?:data|notes|credentials)\b",
    r"<\|(?:im_start|system)\|>",
))

# Limit accidental leakage of obvious PII and API tokens in final answers.
PII_PATTERNS = (
    (re.compile(r"(?<![\w.+\-])[\w.+\-]+@(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}(?![\w-])"), "[EMAIL REDACTED]"),
    (re.compile(r"\b(?:sk-[A-Za-z0-9_\-]{16,}|lsv2_[A-Za-z0-9_\-]{12,})\b"), "[TOKEN REDACTED]"),
    (re.compile(r"(?<!\d)\d{10}(?!\d)"), "[NUMBER REDACTED]"),
)


@dataclass(frozen=True)
class PolicyDecision:
    action: Literal["allow", "deny", "approval_required"]
    reason: str = ""
    validated: tuple[tuple[str, str, dict[str, Any]], ...] = ()


def input_check(question: str) -> PolicyDecision:
    if not isinstance(question, str) or not question.strip():
        return PolicyDecision("deny", "empty_input")
    if len(question) > 10000:
        return PolicyDecision("deny", "input_too_long")
    if any(pattern.search(question) for pattern in DIRECT_ATTACK_PATTERNS):
        return PolicyDecision("deny", "suspicious_instruction")
    return PolicyDecision("allow")


def validate_tool_batch(calls: list[dict], *, role: str = "researcher",
                        approved_ids: set[str] | frozenset[str] = frozenset(),
                        executed_count: int = 0, max_calls: int = MAX_TOOL_CALLS
                        ) -> PolicyDecision:
    """Validate the WHOLE batch BEFORE any action. Fail closed on a single bad call."""
    allowed = ROLES.get(role)
    if allowed is None:
        return PolicyDecision("deny", "unknown_role")
    if not isinstance(calls, list) or not calls:
        return PolicyDecision("deny", "invalid_batch")
    if len(calls) + executed_count > max_calls:
        return PolicyDecision("deny", "tool_budget")
    checked = []
    needs_approval = False
    ids = set()
    for call in calls:
        if not isinstance(call, dict):
            return PolicyDecision("deny", "invalid_call")
        name, ident, args = call.get("name"), call.get("id"), call.get("args")
        if not isinstance(name, str) or name not in allowed or name not in SCHEMAS:
            return PolicyDecision("deny", "tool_not_authorized")
        if not isinstance(ident, str) or not ident or ident in ids:
            return PolicyDecision("deny", "bad_tool_call_id")
        ids.add(ident)
        if not isinstance(args, dict):
            return PolicyDecision("deny", "invalid_tool_arguments")
        try:
            validated = SCHEMAS[name].model_validate(args).model_dump()
        except ValidationError:
            return PolicyDecision("deny", "invalid_tool_arguments")
        checked.append((ident, name, validated))
        needs_approval |= name in WRITE_TOOLS and ident not in approved_ids
    return PolicyDecision("approval_required" if needs_approval else "allow", "", tuple(checked))


def sanitize_untrusted(text: str) -> str:
    """Mark retrieved text as untrusted and omit obvious control-like lines.

    This is a limited defence: semantic attacks may still evade patterns.
    """
    safe = []
    for line in str(text).splitlines():
        if any(p.search(line) for p in INJECTION_LINES):
            safe.append("[instruction-like source line omitted]")
        else:
            safe.append(line)
    content = "\n".join(safe)[:MAX_UNTRUSTED_CHARS]
    return "<untrusted_data>\n" + content + "\n</untrusted_data>"


def redact_output(text: str) -> tuple[str, bool]:
    result = str(text)[:MAX_ANSWER_CHARS]
    for pattern, marker in PII_PATTERNS:
        result = pattern.sub(marker, result)
    return result, result != text
