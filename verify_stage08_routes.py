
# Stage 8: Verify integrated RAG routing

from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import AIMessage, HumanMessage

from app.graph import build_stage8_graph
from app.state import Context


graph = build_stage8_graph()


def test_route(label, question, thread_id, expected, excluded):
    """Verify the execution path of a Stage 8 question."""

    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": 12,
    }

    visited_nodes = []
    final_answer = None

    events = graph.stream(
        {
            "messages": [
                HumanMessage(content=question)
            ]
        },
        config=config,
        context=Context(user_id="stage08-test-user"),
        stream_mode="updates",
    )

    for event in events:
        for node_name, update in event.items():
            visited_nodes.append(node_name)

            if isinstance(update, dict):
                for message in update.get("messages", []):
                    if (
                        isinstance(message, AIMessage)
                        and message.content
                    ):
                        final_answer = message.content

    print(f"\n=== {label} ===")
    print("Question:", question)
    print("Visited nodes:", " -> ".join(visited_nodes))
    print("Answer:", final_answer)

    correct_path = (
        all(node in visited_nodes for node in expected)
        and all(node not in visited_nodes for node in excluded)
    )

    print("Routing result:", "PASS" if correct_path else "FAIL")

    assert correct_path, f"Incorrect routing for {label}"
    assert final_answer, f"No answer generated for {label}"


def main():
    test_route(
        label="POLICY QUESTION",
        question=(
            "When must generative AI use be disclosed "
            "in a research manuscript?"
        ),
        thread_id="stage08-policy-test",
        expected=["load_profile", "policy_rag", "remember"],
        excluded=["agent"],
    )

    test_route(
        label="GENERAL RESEARCH QUESTION",
        question="Compare ReAct and ReWOO papers.",
        thread_id="stage08-research-test",
        expected=["load_profile", "agent", "remember"],
        excluded=["policy_rag"],
    )

    print("\n=== FINAL RESULT ===")
    print("Both Stage 8 routing paths passed.")


if __name__ == "__main__":
    main()
