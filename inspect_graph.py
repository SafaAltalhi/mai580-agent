
from langchain_core.messages import HumanMessage
from app.graph import build_stage2_graph


# Build the Stage 2 sequential workflow
graph = build_stage2_graph()

# Research question for inspection
question = "What is the main difference between BERT and GPT?"

inputs = {
    "messages": [HumanMessage(content=question)]
}

# Observe updates from each workflow node
for update in graph.stream(inputs, stream_mode="updates"):
    print(update)
