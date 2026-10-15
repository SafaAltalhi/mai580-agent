
from langchain_core.messages import HumanMessage
from app.graph import build_stage5_graph


def test_agent_loop_uses_two_tools():
    graph = build_stage5_graph()

    question = (
        "First use search_papers to find vision transformer "
        "papers in the local catalogue. After reading the "
        "search result, use get_paper with the first result ID "
        "to retrieve its metadata. Do not call get_paper "
        "before seeing the search result."
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content=question)]},
        config={"recursion_limit": 12},
    )

    tool_rounds = [
        [call["name"] for call in message.tool_calls]
        for message in result["messages"]
        if getattr(message, "tool_calls", None)
    ]

    assert len(tool_rounds) >= 2
    assert "search_papers" in tool_rounds[0]
    assert "get_paper" in tool_rounds[1]
