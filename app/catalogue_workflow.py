
"""Stage 10: Deterministic research catalogue workflow."""

import json
import re

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import StateGraph, START, END

from app.state import State
from app.tools import get_paper


ARXIV_ID_PATTERN = r"\b\d{4}\.\d{4,5}\b"


def catalogue_lookup(state: State) -> dict:
    """Retrieve paper metadata by arXiv ID."""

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

        results.append(
            f"arXiv:{identifier}\n"
            + json.dumps(
                paper,
                ensure_ascii=False,
                indent=2,
            )
        )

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
