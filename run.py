
from langchain_core.messages import HumanMessage
from langgraph.errors import GraphRecursionError

from app.graph import build_graph


# Build the current Stage 5 ReAct agent
graph = build_graph()

# Maximum number of graph execution steps
RECURSION_LIMIT = 12


while True:
    question = input("you> ").strip()

    if question.lower() in {"exit", "quit"}:
        break

    if not question:
        continue

    try:
        result = graph.invoke(
            {
                "messages": [
                    HumanMessage(content=question)
                ]
            },
            config={
                "recursion_limit": RECURSION_LIMIT
            },
        )

        print(
            "agent>",
            result["messages"][-1].content
        )

    except GraphRecursionError:
        print(
            "agent> I could not complete this request "
            "within the allowed step budget. "
            "Please simplify your request or try again."
        )
