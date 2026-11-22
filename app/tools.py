
import json
import re
from pathlib import Path

from langchain_core.tools import tool
from app.rag import search_policies


# Load the local research catalogue
CATALOGUE_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "catalogue.json"
)

PAPERS = json.loads(
    CATALOGUE_PATH.read_text(encoding="utf-8")
)


def _lookup_paper(identifier: str) -> dict:
    """Find one paper by its arXiv ID or title."""

    key = identifier.strip().casefold()

    if not key:
        return {"error": "A paper identifier is required."}

    exact_matches = [
        paper for paper in PAPERS
        if paper["id"].casefold() == key
        or paper["title"].casefold() == key
    ]

    if len(exact_matches) == 1:
        return exact_matches[0].copy()

    matches = [
        paper for paper in PAPERS
        if key in paper["title"].casefold()
    ]

    if len(matches) == 1:
        return matches[0].copy()

    if len(matches) > 1:
        return {
            "error": "Multiple papers match this title.",
            "matches": [
                {"id": p["id"], "title": p["title"]}
                for p in matches
            ],
        }

    return {
        "error": "Paper not found in the local catalogue.",
        "identifier": identifier,
    }


@tool
def get_paper(identifier: str) -> dict:
    """Look up an AI research paper by arXiv ID or title.

    Return bibliographic metadata from the local catalogue.
    This tool does not retrieve or read the full paper.
    """
    return _lookup_paper(identifier)


@tool
def search_papers(query: str, limit: int = 5) -> dict:
    """Search the local AI paper catalogue by topic or keywords.

    Return matching paper metadata, not full-text evidence.
    Use this tool to discover papers relevant to a topic.
    """
    if not 1 <= limit <= 15:
        return {"error": "limit must be between 1 and 15."}

    stopwords = {
        "a", "an", "the", "of", "for", "in",
        "on", "about", "find", "papers", "paper",
        "search", "related", "to", "me",
    }

    terms = [
        word for word in re.findall(
            r"[a-z0-9]+", query.casefold()
        )
        if word not in stopwords
    ]

    ranked = []

    for paper in PAPERS:
        searchable = " ".join([
            paper["title"],
            paper["first_author"],
            *paper["keywords"],
        ]).casefold()

        score = sum(
            term in searchable for term in terms
        )

        if score > 0:
            ranked.append((score, paper))

    ranked.sort(key=lambda item: item[0], reverse=True)

    results = [
        paper.copy()
        for _, paper in ranked[:limit]
    ]

    return {
        "query": query,
        "count": len(results),
        "results": results,
    }


@tool
def calculate_year_gap(
    paper_a: str,
    paper_b: str,
) -> dict:
    """Calculate the year gap between two catalogued AI papers.

    Identify each paper by arXiv ID or title.
    Years refer to first arXiv posting in this catalogue.
    """
    first = _lookup_paper(paper_a)
    second = _lookup_paper(paper_b)

    if "error" in first:
        return {"error": "First paper: " + first["error"]}

    if "error" in second:
        return {"error": "Second paper: " + second["error"]}

    gap = abs(first["year"] - second["year"])

    return {
        "paper_a": first["title"],
        "year_a": first["year"],
        "paper_b": second["title"],
        "year_b": second["year"],
        "year_gap": gap,
    }


# Stage 5: Additional Research Tools

@tool
def list_papers_by_year(year: int) -> dict:
    """List AI research papers first posted to arXiv in a given year.

    Search only the local research catalogue.
    Return paper titles, identifiers, and URLs.
    Do not search the internet.
    """

    matches = [
        {
            "id": paper["id"],
            "title": paper["title"],
            "year": paper["year"],
            "url": paper["url"],
        }
        for paper in PAPERS
        if paper["year"] == year
    ]

    return {
        "year": year,
        "count": len(matches),
        "papers": matches,
    }


@tool
def catalogue_statistics() -> dict:
    """Summarize the local AI research-paper catalogue.

    Return the total number of papers and counts by year
    of first arXiv posting. Do not use external data.
    """

    counts = {}

    for paper in PAPERS:
        year = str(paper["year"])
        counts[year] = counts.get(year, 0) + 1

    return {
        "total_papers": len(PAPERS),
        "counts_by_year": dict(sorted(counts.items())),
    }

TOOLS = [
    get_paper,
    search_papers,
    calculate_year_gap,
    list_papers_by_year,
    catalogue_statistics,
    search_policies,
]


# Stage 11: Human Oversight - Mock Write Tool

@tool
def save_research_note(title: str, content: str) -> dict:
    """Save a research note after human approval.

    This is a mock write tool used to test human oversight.
    It does not modify files, databases, or external services.
    """
    title = title.strip()
    content = content.strip()

    if not title or not content:
        return {
            "status": "error",
            "message": "Title and content are required.",
        }

    return {
        "status": "mock_saved",
        "title": title,
        "content": content,
        "message": f"MOCK: research note '{title}' saved.",
    }


# Write actions that require human approval.
WRITE_TOOLS = {"save_research_note"}

# Stage 11 uses the existing research tools plus the new write tool.
# Earlier stages keep their original tool configuration.
STAGE11_TOOLS = [*TOOLS, save_research_note]
