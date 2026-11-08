
import uuid

from langchain_core.messages import HumanMessage
from langgraph.errors import GraphRecursionError

from app.graph import build_graph
from app.state import Context



# Stage 10: Hybrid AI Research Assistant
graph = build_graph()

# Allow the nested planning workflow enough graph steps.
RECURSION_LIMIT = 40

print("AI Research Assistant - Stage 10 (Hybrid)")
print("Short-term and long-term memory enabled.")
print("Architectures: Direct LLM, Workflow, Planning")


# The application supplies the user identity.
user_id = input("Enter your user ID: ").strip()

while not user_id:
    print("A user ID is required.")
    user_id = input("Enter your user ID: ").strip()

context = Context(user_id=user_id)

# Each conversation has its own thread ID.
thread_id = str(uuid.uuid4())

print(f"Session started for user: {user_id}")
print("Commands: /new, /forget, exit, quit")


while True:
    question = input("\nyou> ").strip()

    if not question:
        continue

    if question.lower() in {"exit", "quit"}:
        print("Session ended.")
        break

    # Start a new conversation for the same user.
    if question.lower() == "/new":
        thread_id = str(uuid.uuid4())
        print("agent> New conversation started.")
        continue

    # Delete this user's long-term profile.
    if question.lower() == "/forget":
        namespace = ("students", context.user_id)

        graph.store.delete(namespace, "profile")

        # Start a new thread to avoid reusing old context.
        thread_id = str(uuid.uuid4())

        print(
            "agent> Long-term profile deleted. "
            "New conversation started."
        )
        continue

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
            context=context,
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
