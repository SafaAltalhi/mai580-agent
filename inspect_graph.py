
from langchain_core.messages import HumanMessage
from app.graph import build_graph

graph = build_graph()

question = "What is the main difference between BERT and GPT?"

inputs = {
    "messages": [HumanMessage(content=question)]
}

for update in graph.stream(inputs, stream_mode="updates"):
    print(update)
