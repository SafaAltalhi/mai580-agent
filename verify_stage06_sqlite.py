
import sys
from pathlib import Path

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from app.graph import build_stage6_graph


# Local persistent database
DB_PATH = Path(__file__).resolve().parent / "stage06_memory.db"

# Keep the same thread across separate Python runs
THREAD_ID = "stage06-sqlite-demo"

CONFIG = {
    "configurable": {"thread_id": THREAD_ID},
    "recursion_limit": 12,
}


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in {"save", "recall"}:
        print("Usage: python verify_stage06_sqlite.py save|recall")
        return

    mode = sys.argv[1]

    # Open the SQLite database and compile the graph
    with SqliteSaver.from_conn_string(str(DB_PATH)) as saver:

        graph = build_stage6_graph(checkpointer=saver)

        if mode == "save":
            question = (
                "Please remember that my research "
                "project code word is Blue Lantern."
            )

            print("Saving information to SQLite...")

        else:
            # Check whether a previous conversation exists
            snapshot = graph.get_state(CONFIG)
            previous_messages = snapshot.values.get("messages", [])

            print("Previously saved messages:", len(previous_messages))

            if not previous_messages:
                print("No saved conversation. Run save first.")
                return

            question = (
                "What is my research project code word? "
                "Answer with the code word only."
            )

            print("Restoring memory from SQLite...")

        result = graph.invoke(
            {"messages": [HumanMessage(content=question)]},
            config=CONFIG,
        )

        print("\nQuestion:", question)
        print("Answer:", result["messages"][-1].content)

        # Inspect the saved state
        state = graph.get_state(CONFIG)

        print("\nSaved messages:", len(state.values["messages"]))
        print(
            "Total checkpoints:",
            len(list(graph.get_state_history(CONFIG)))
        )

    print("\nDatabase:", DB_PATH.name)


if __name__ == "__main__":
    main()
