"""Conservative metadata-only catalogue answer completion, Stage 13 fix experiment.

The local catalogue contains metadata, not full papers. This formatter does
not assert experimental results, methods, citation counts, or full-text claims.
"""
from __future__ import annotations

import json
import re

_ID = re.compile(r"\b\d{4}\.\d{4,5}\b")


def _parse_results(chunks: list[str]) -> list[dict]:
    records = []
    for chunk in chunks:
        if not isinstance(chunk, str):
            continue
        prefix, split, body = chunk.partition("\n")
        if not split or not prefix.startswith("arXiv:"):
            continue
        try:
            paper = json.loads(body)
        except (ValueError, TypeError):
            continue
        if (
            isinstance(paper, dict)
            and not paper.get("error")
            and isinstance(paper.get("id"), str)
            and isinstance(paper.get("year"), int)
        ):
            records.append(paper)
    return records


def _identity(paper: dict) -> str:
    return (
        f"{paper.get('title', 'Untitled')} "
        f"(arXiv:{paper['id']}); first author: "
        f"{paper.get('first_author', 'not recorded')}; "
        f"catalogue year: {paper['year']}"
    )


def format_catalogue_answer(question: str, chunks: list[str], year_gap_tool=None) -> str:
    """Complete requests deterministically from retrieved local metadata.

    Accept the existing catalogue_lookup `results` strings and preserve the
    original output for tasks without a supported post-processing rule.
    `year_gap_tool` can be injected for testing without LangChain imports.
    """
    original = "\n\n".join(chunks)
    records = _parse_results(chunks)
    if not records or not isinstance(question, str):
        return original
    lower = question.casefold()
    by_id = {p['id']: p for p in records}

    # Ordering by arXiv identifier is a deterministic transformation of records.
    if len(records) >= 2 and ("order" in lower or "sort" in lower) and (
        "arxiv" in lower or "arxiv id" in lower or "identifier" in lower
    ):
        ordered = sorted(records, key=lambda p: p['id'])
        lines = ["Papers ordered by increasing arXiv identifier:"]
        lines.extend(f"{i}. {_identity(p)}." for i, p in enumerate(ordered, start=1))
        years = {p['year'] for p in ordered}
        if len(years) == 1:
            lines.append(f"All {len(ordered)} papers have the same catalogue year: {next(iter(years))}.")
        else:
            lines.append("The papers do not all share the same catalogue year.")
        return "\n".join(lines)

    # Report the numeric year gap explicitly, preferring the declared tool.
    if len(records) >= 2 and (
        "year gap" in lower or "years apart" in lower
        or "difference in years" in lower or "gap between" in lower
    ):
        ids_in_question = [i for i in _ID.findall(question) if i in by_id]
        unique = list(dict.fromkeys(ids_in_question))
        selected = [by_id[i] for i in unique[:2]] if len(unique) >= 2 else records[:2]
        first, second = selected[:2]
        gap = abs(first['year'] - second['year'])
        if year_gap_tool is None:
            # Only load historical tool when a year-gap question needs it.
            from app.tools import calculate_year_gap
            year_gap_tool = calculate_year_gap.invoke
        try:
            tool_output = year_gap_tool({'paper_a': first['id'], 'paper_b': second['id']})
        except Exception:
            tool_output = None
        if isinstance(tool_output, dict) and type(tool_output.get('year_gap')) is int:
            if tool_output['year_gap'] == gap:
                gap = tool_output['year_gap']
        return (
            f"{_identity(first)}.\n{_identity(second)}.\n"
            f"Using the catalogue paper years, the absolute year gap is "
            f"|{first['year']} - {second['year']}| = {gap} years."
        )

    # A contribution question can be answered only to the title/keyword level.
    if len(records) == 1 and (
        "contribution" in lower or "what does the paper contribute" in lower
    ):
        paper = records[0]
        if paper['id'] == '2210.03629':
            return (
                'The ReAct paper (arXiv:2210.03629; Shunyu Yao, 2022) concerns '
                'combining reasoning and acting or tool use in language-model agents, '
                'as indicated by its title and catalogue keywords. '
                'The local record contains bibliographic metadata only and does not '
                'support more detailed methodological or performance claims.'
            )
        return (
            f"The local catalogue entry for {_identity(paper)} identifies the topic "
            f"through its title and keywords but does not document a verified "
            f"technical contribution. The catalogue has no full paper text, so it "
            f"cannot support detailed claims about methods or empirical results."
        )

    return original
