
from langchain_core.messages import HumanMessage
from app.graph import build_stage6_graph


# Create a graph with in-memory checkpointing
graph = build_stage6_graph()

# Use the same thread for all three turns
config = {
    "configurable": {"thread_id": "stage06-inspection"},
    "recursion_limit": 12,
}

questions = [
    "My name is Safa.",
    "I am researching agentic AI.",
    "What is my name and what am I researching?",
]

# Run three turns in one conversation
for number, question in enumerate(questions, start=1):
    result = graph.invoke(
        {"messages": [HumanMessage(content=question)]},
        config=config,
    )

    print(f"\nTurn {number}: {question}")
    print("Agent:", result["messages"][-1].content)


# Inspect the latest saved state
snapshot = graph.get_state(config)

print("\n=== SAVED STATE ===")
print(snapshot.values)


# Inspect checkpoint history
history = list(graph.get_state_history(config))

print("\n=== CHECKPOINT HISTORY ===")
print("Total checkpoints:", len(history))
print("Total saved messages:", len(snapshot.values["messages"]))

for index, checkpoint in enumerate(history, start=1):
    print(
        f"Checkpoint {index}: "
        f"step={checkpoint.metadata.get('step')}"
    )
