
from pathlib import Path

from langchain.agents import create_agent

from app.graph import build_stage5_graph
from app.llm import model
from app.tools import TOOLS


# Stage 5: Agent built manually with LangGraph
manual_agent = build_stage5_graph()

# Equivalent agent built with LangChain
prebuilt_agent = create_agent(
    model=model,
    tools=TOOLS,
)

# Extract the Mermaid diagrams
manual_diagram = manual_agent.get_graph().draw_mermaid()
prebuilt_diagram = prebuilt_agent.get_graph().draw_mermaid()

# Display the diagrams
print("\n=== MANUAL LANGGRAPH AGENT ===")
print(manual_diagram)

print("\n=== LANGCHAIN CREATE_AGENT ===")
print(prebuilt_diagram)

# Save diagrams for the milestone report
output = Path("notes/stage-05-graphs.md")

output.write_text(
    "# Stage 05 — Agent Architecture Comparison\n\n"
    "## Manually Built LangGraph Agent\n\n"
    "```mermaid\n"
    + manual_diagram
    + "\n```\n\n"
    "## LangChain create_agent\n\n"
    "```mermaid\n"
    + prebuilt_diagram
    + "\n```\n",
    encoding="utf-8",
)

print(f"\nDiagrams saved to {output}")
