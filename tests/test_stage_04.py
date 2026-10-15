
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode

from app.state import State
from app.tools import (
    TOOLS,
    get_paper,
    search_papers,
    calculate_year_gap,
)


# Test 1: Retrieve paper metadata
def test_get_paper():
    result = get_paper.invoke({
        "identifier": "1706.03762"
    })

    assert result["title"] == "Attention Is All You Need"
    assert result["year"] == 2017
    assert result["id"] == "1706.03762"


# Test 2: Search the local catalogue
def test_search_papers():
    result = search_papers.invoke({
        "query": "transformer",
        "limit": 5,
    })

    assert result["count"] >= 1

    titles = [
        paper["title"]
        for paper in result["results"]
    ]

    assert "Attention Is All You Need" in titles


# Test 3: Calculate publication year gap
def test_calculate_year_gap():
    result = calculate_year_gap.invoke({
        "paper_a": "1706.03762",
        "paper_b": "1810.04805",
    })

    assert result["year_a"] == 2017
    assert result["year_b"] == 2018
    assert result["year_gap"] == 1


# Test 4: Execute a tool through LangGraph
def test_tool_node_execution():

    # Build a small graph to provide runtime context
    builder = StateGraph(State)

    builder.add_node("tools", ToolNode(TOOLS))
    builder.add_edge(START, "tools")
    builder.add_edge("tools", END)

    graph = builder.compile()

    # Simulate an AI message requesting a tool
    tool_request = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "get_paper",
                "args": {
                    "identifier": "1706.03762"
                },
                "id": "test-call-1",
                "type": "tool_call",
            }
        ],
    )

    # Execute ToolNode inside the compiled graph
    result = graph.invoke({
        "messages": [tool_request]
    })

    # Find the returned ToolMessage
    tool_messages = [
        message
        for message in result["messages"]
        if isinstance(message, ToolMessage)
    ]

    assert len(tool_messages) == 1
    assert tool_messages[0].tool_call_id == "test-call-1"
    assert "Attention Is All You Need" in tool_messages[0].content
