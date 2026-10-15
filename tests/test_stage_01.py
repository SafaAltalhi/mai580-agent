
from langchain_core.messages import AIMessage, HumanMessage
from app.graph import build_stage1_graph


def test_single_node_answers():
    graph = build_stage1_graph()

    out = graph.invoke({
        "messages": [HumanMessage("Say OK")]
    })

    assert len(out["messages"]) == 2
    assert isinstance(out["messages"][-1], AIMessage)
