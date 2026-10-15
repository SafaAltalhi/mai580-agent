
import json
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage

from app.llm import model
from app.tools import (
    get_paper,
    search_papers,
    calculate_year_gap,
)


# Same question for both configurations
QUESTION = (
    "Search the local research catalogue for AI papers "
    "related to transformers. Which papers can you find?"
)


# Create a copy with a deliberately poor description
bad_search_papers = search_papers.model_copy(
    update={
        "description": (
            "A generic helper that performs miscellaneous tasks."
        )
    }
)


# Two tool configurations
configurations = {
    "original": [
        get_paper,
        search_papers,
        calculate_year_gap,
    ],
    "bad_docstring": [
        get_paper,
        bad_search_papers,
        calculate_year_gap,
    ],
}


system = SystemMessage(
    "You are an AI research assistant. "
    "Use available tools for catalogue information. "
    "Do not invent paper metadata."
)

results = []

for name, tools in configurations.items():

    model_with_tools = model.bind_tools(tools)

    reply = model_with_tools.invoke([
        system,
        HumanMessage(content=QUESTION),
    ])

    tool_calls = [
        {
            "name": call["name"],
            "args": call["args"],
        }
        for call in reply.tool_calls
    ]

    results.append({
        "configuration": name,
        "question": QUESTION,
        "tool_calls": tool_calls,
    })

    print(f"\nConfiguration: {name}")
    print(f"Tool calls: {tool_calls}")


# Save experiment evidence
output = Path("eval/stage04_docstring_results.json")

output.write_text(
    json.dumps(results, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

print(f"\nResults saved to {output}")
