
"""Stage 9: Verify and record the planning workflow."""

from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langgraph.errors import GraphRecursionError

from app.graph import build_stage9_graph


load_dotenv()

graph = build_stage9_graph()


QUESTION = (
    "Using only the local research-paper catalogue, "
    "retrieve the exact title, first author, and publication "
    "year of the ReAct paper (arXiv:2210.03629) and the "
    "Chain-of-Thought Prompting paper (arXiv:2201.11903). "
    "Then calculate the difference between their publication "
    "years and state whether they were published in the "
    "same year. Use the available research tools. "
    "Do not invent information or summarize full paper texts."
)

OUTPUT = Path("notes/stage09_plan_trace.md")

trace = [
    "# Stage 9: Planning Execution Trace",
    "",
    "## Original Research Request",
    "",
    QUESTION,
    "",
]

status = "COMPLETED"

print("\n=== STAGE 9: PLANNING WORKFLOW ===")
print("Research request:", QUESTION)

try:
    events = graph.stream(
        {
            "messages": [
                HumanMessage(content=QUESTION)
            ],
            "plan": [],
            "past_steps": [],
        },
        config={"recursion_limit": 30},
        stream_mode="updates",
    )

    for event in events:
        for node_name, update in event.items():
            print(f"\nNODE: {node_name}")

            trace.append(f"## Node: {node_name}")
            trace.append("")

            if "plan" in update:
                plan = update["plan"]

                print("Remaining plan:", plan)

                trace.append("### Plan")
                if plan:
                    for index, step in enumerate(plan, start=1):
                        trace.append(f"{index}. {step}")
                else:
                    trace.append("No remaining steps.")
                trace.append("")

            if "past_steps" in update:
                for step, result in update["past_steps"]:
                    print("Executed step:", step)
                    print("Result:", str(result)[:500])

                    trace.append("### Executed Step")
                    trace.append("")
                    trace.append(f"**Step:** {step}")
                    trace.append("")
                    trace.append(f"**Result:** {result}")
                    trace.append("")

            if "messages" in update:
                for message in update["messages"]:
                    if message.content:
                        print("Final answer:", message.content)

                        trace.append("### Generated Answer")
                        trace.append("")
                        trace.append(str(message.content))
                        trace.append("")

except GraphRecursionError as error:
    status = "INCOMPLETE: recursion limit reached"
    print("\nPlanning recursion limit reached:", error)
    trace.append(f"**Error:** {error}")
    trace.append("")

except Exception as error:
    status = f"FAILED: {type(error).__name__}"
    print("\nPlanning error:", repr(error))
    trace.append(f"**Error:** {type(error).__name__}: {error}")
    trace.append("")

trace.append(f"## Execution Status: {status}")
trace.append("")

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text("\n".join(trace), encoding="utf-8")

print("\n=== FINAL STATUS ===")
print(status)
print("Trace saved to:", OUTPUT)
