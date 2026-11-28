
"""Stage 10: Deterministic research catalogue workflow.

Stage 12: Custom retrieval monitoring events.
"""

import json
import re

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.config import get_stream_writer

from app.state import State
from app.tools import get_paper


ARXIV_ID_PATTERN = r"\b\d{4}\.\d{4,5}\b"


def emit_retrieval_event(count: int) -> None:
    """Emit retrieval metrics without exposing paper metadata."""

    # A stream writer may be unavailable outside a streaming graph.
    try:
        writer = get_stream_writer()
    except RuntimeError:
        writer = None

    if writer is not None:
        writer({
            "event": "retrieval",
            "n_docs": count,
        })


def catalogue_lookup(state: State) -> dict:
    """Retrieve paper metadata by arXiv ID and emit monitoring data."""

    question = next(
        (
            message.content
            for message in reversed(state.get("messages", []))
            if isinstance(message, HumanMessage)
            and isinstance(message.content, str)
        ),
        "",
    )

    identifiers = list(
        dict.fromkeys(
            re.findall(ARXIV_ID_PATTERN, question)
        )
    )

    if not identifiers:
        emit_retrieval_event(0)

        return {
            "messages": [
                AIMessage(
                    content=(
                        "Please provide an arXiv identifier "
                        "so I can retrieve the paper's "
                        "metadata from the local catalogue."
                    )
                )
            ]
        }

    results = []
    retrieved_count = 0

    for identifier in identifiers:
        raw = get_paper.invoke(
            {"identifier": identifier}
        )

        if isinstance(raw, dict):
            paper = raw

        elif isinstance(raw, str):
            try:
                paper = json.loads(raw)
            except json.JSONDecodeError:
                results.append(
                    f"arXiv:{identifier}\n{raw}"
                )
                continue

        else:
            results.append(
                f"arXiv:{identifier}\n{str(raw)}"
            )
            continue

        # Count only successfully retrieved paper records.
        if (
            isinstance(paper, dict)
            and "error" not in paper
        ):
            retrieved_count += 1

        results.append(
            f"arXiv:{identifier}\n"
            + json.dumps(
                paper,
                ensure_ascii=False,
                indent=2,
            )
        )

    # Stage 12: Emit only operational retrieval metadata.
    # Do not expose titles, identifiers, or user questions.
    emit_retrieval_event(retrieved_count)

    return {
        "messages": [
            AIMessage(content="\n\n".join(results))
        ]
    }


def build_stage10_catalogue_workflow():
    """Compile a workflow for catalogue metadata retrieval."""

    builder = StateGraph(State)

    builder.add_node(
        "catalogue_lookup",
        catalogue_lookup,
    )

    builder.add_edge(START, "catalogue_lookup")
    builder.add_edge("catalogue_lookup", END)

    return builder.compile()
