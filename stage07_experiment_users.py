
import json
import uuid
from pathlib import Path

from langchain_core.messages import HumanMessage

from app.graph import build_stage7_graph
from app.state import Context


# One graph and one shared store for both users.
graph = build_stage7_graph()

experiment_id = str(uuid.uuid4())[:8]

USER_A = f"stage07-user-A-{experiment_id}"
USER_B = f"stage07-user-B-{experiment_id}"


def ask(user_id, thread_id, question):
    """Run one conversation turn for a specific user."""

    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": 12,
    }

    result = graph.invoke(
        {"messages": [HumanMessage(content=question)]},
        config=config,
        context=Context(user_id=user_id),
    )

    answer = str(result["messages"][-1].content)

    print(f"\nUser: {user_id}")
    print(f"Thread: {thread_id}")
    print("Question:", question)
    print("Answer:", answer)

    return answer


def get_profile(user_id):
    """Read a user's profile directly from the store."""

    namespace = ("students", user_id)
    item = graph.store.get(namespace, "profile")

    return item.value if item else {}


def main():
    results = {}

    print("\n=== PART 1: TWO DIFFERENT USERS ===")

    # User A: first conversation.
    ask(
        USER_A,
        "user-A-thread-1",
        "My programme is Artificial Intelligence. "
        "My only completed course is SE 301. "
        "Please acknowledge briefly.",
    )

    # User B: first conversation.
    ask(
        USER_B,
        "user-B-thread-1",
        "My programme is Cybersecurity. "
        "My only completed course is CY 410. "
        "Please acknowledge briefly.",
    )

    print("\n=== PART 2: NEW THREAD FOR EACH USER ===")

    # User A: second conversation.
    results["user_a_recall"] = ask(
        USER_A,
        "user-A-thread-2",
        "Which programme am I studying, and which "
        "course have I completed?",
    )

    # User B: second conversation.
    results["user_b_recall"] = ask(
        USER_B,
        "user-B-thread-2",
        "Which programme am I studying, and which "
        "course have I completed?",
    )

    results["profile_a_before"] = get_profile(USER_A)
    results["profile_b"] = get_profile(USER_B)

    print("\n=== PART 3: CORRECT USER A'S RECORD ===")

    # Correct a previously stored fact in User A's
    # second conversation.
    ask(
        USER_A,
        "user-A-thread-2",
        "Correction: I did not complete SE 301. "
        "I completed SE 302 instead. "
        "My only completed course is SE 302.",
    )

    results["profile_a_after"] = get_profile(USER_A)
    results["profile_b_after"] = get_profile(USER_B)

    print("\n=== FINAL STORED PROFILES ===")

    print(
        "User A before correction:",
        results["profile_a_before"],
    )

    print(
        "User A after correction:",
        results["profile_a_after"],
    )

    print(
        "User B:",
        results["profile_b_after"],
    )

    # Check the underlying stored facts.
    completed_a = set(
        results["profile_a_after"].get("completed", [])
    )

    completed_b = set(
        results["profile_b_after"].get("completed", [])
    )

    checks = {
        "User A correction applied": (
            "SE 302" in completed_a
            and "SE 301" not in completed_a
        ),
        "User B memory retained": (
            "CY 410" in completed_b
        ),
        "No cross-user course leakage": (
            "CY 410" not in completed_a
            and "SE 302" not in completed_b
            and "SE 301" not in completed_b
        ),
    }

    print("\n=== EXPERIMENT CHECKS ===")

    for name, passed in checks.items():
        print(f"{name}: {'PASS' if passed else 'FAIL'}")

    results["checks"] = checks

    output = Path("eval/stage07_user_memory_results.json")
    output.parent.mkdir(parents=True, exist_ok=True)

    output.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\nResults saved to:", output)


if __name__ == "__main__":
    main()
