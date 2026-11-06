
import uuid

from langchain_core.messages import HumanMessage
from langgraph.errors import GraphRecursionError

from app.graph import build_graph


# Stage 6: ReAct Agent with Short-Term Memory
graph = build_graph()

RECURSION_LIMIT = 12

# Create a unique conversation thread
thread_id = str(uuid.uuid4())

print("AI Research Assistant — Stage 6")
print("Short-term memory enabled.")
print("Commands: /new, exit, quit")


while True:
    question = input("\nyou> ").strip()

    if question.lower() in {"exit", "quit"}:
        print("Session ended.")
        break

    # Start a new independent conversation
    if question.lower() == "/new":
        thread_id = str(uuid.uuid4())
        print("agent> New conversation started.")
        continue

    if not question:
        continue

    # Every request in this conversation uses
    # the same thread_id.
    config = {
        "configurable": {
            "thread_id": thread_id
        },
        "recursion_limit": RECURSION_LIMIT,
    }

    try:
        result = graph.invoke(
            {
                "messages": [
                    HumanMessage(content=question)
                ]
            },
            config=config,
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
