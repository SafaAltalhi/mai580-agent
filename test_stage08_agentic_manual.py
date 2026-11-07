
from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import HumanMessage, AIMessage
from app.rag_agentic import build_stage8_agentic_graph


graph = build_stage8_agentic_graph()

question = (
    "When must generative AI use be disclosed "
    "in a research manuscript?"
)

result = graph.invoke(
    {"messages": [HumanMessage(content=question)]},
    config={"recursion_limit": 12},
)

tool_calls = [
    call["name"]
    for message in result["messages"]
    if isinstance(message, AIMessage)
    for call in message.tool_calls
]

print("\n=== AGENTIC RAG RESULT ===")
print("Question:", question)
print("Tool calls:", tool_calls)
print("Search tool used:", "search_policies" in tool_calls)
print("Answer:", result["messages"][-1].content)
