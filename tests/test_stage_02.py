from langchain_core.messages import HumanMessage
from app.graph import build_stage2_graph


def test_workflow_visits_three_nodes():
    graph = build_stage2_graph()

    visited = [
        list(update)[0]
        for update in graph.stream(
            {
                "messages": [
                    HumanMessage(
                        "What is the Transformer architecture?"
                    )
                ]
            },
            stream_mode="updates",
        )
    ]

    assert visited == ["analyze", "generate", "review"]