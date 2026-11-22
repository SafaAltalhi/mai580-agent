"""Stage 11: Offline, deterministic human-oversight experiment (20 cases)."""

import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from app.stage11_graph import build_stage11_graph
from app.state import Context


READ_IDS = [
    "2210.03629", "2201.11903", "1810.04805", "2305.18290",
    "2303.11366", "2205.14135", "1512.03385", "2203.11171",
    "2302.04761", "1706.03762",
]

CASES = [
    {"id": f"R{i:02d}", "kind": "read", "paper_id": paper_id}
    for i, paper_id in enumerate(READ_IDS, start=1)
] + [
    {
        "id": f"W{i:02d}",
        "kind": "write",
        "decision": "approve" if i <= 4 else "reject" if i <= 7 else "edit",
        "title": f"Research Note {i}",
        "content": f"Draft note content {i}",
    }
    for i in range(1, 11)
]


def run_case(case):
    """Run one isolated request with a deterministic simulated agent."""
    call_id = f"tool-{case['id']}"

    def fake_agent(state):
        last = state["messages"][-1]
        if isinstance(last, ToolMessage):
            return {"messages": [AIMessage(content="Request completed.")]}

        if case["kind"] == "read":
            name = "get_paper"
            args = {"identifier": case["paper_id"]}
        else:
            name = "save_research_note"
            args = {"title": case["title"], "content": case["content"]}

        return {
            "messages": [AIMessage(
                content="",
                tool_calls=[{
                    "name": name, "args": args, "id": call_id,
                    "type": "tool_call",
                }],
            )]
        }

    with (
        patch("app.stage11_graph.stage11_agent", new=fake_agent),
        patch("app.stage11_graph.load_profile", new=lambda state: {"profile": {}}),
        patch("app.stage11_graph.remember", new=lambda state: {}),
    ):
        graph = build_stage11_graph()

    config = {
        "configurable": {"thread_id": f"stage11-exp-{case['id']}"},
        "recursion_limit": 40,
    }
    context = Context(user_id="stage11-experiment")
    question = (
        f"Find paper {case['paper_id']} in the catalogue."
        if case["kind"] == "read"
        else f"Save the research note '{case['title']}'."
    )

    started = perf_counter()
    first = graph.invoke(
        {"messages": [HumanMessage(content=question)]},
        config=config,
        context=context,
    )
    interrupted = "__interrupt__" in first
    assert interrupted == (case["kind"] == "write"), (
        f"Incorrect approval routing for {case['id']}"
    )

    if interrupted:
        pending = graph.get_state(config)
        assert "approval" in pending.next
        assert not any(
            isinstance(msg, ToolMessage) for msg in pending.values["messages"]
        ), "A tool executed before approval."
        requested_call = first["__interrupt__"][0].value["tool_calls"][0]
        assert requested_call["name"] == "save_research_note"

        action = case["decision"]
        decision = {"action": action}
        if action == "reject":
            decision["reason"] = "Human reviewer declined this note."
        elif action == "edit":
            decision["edits"] = {
                call_id: {
                    "title": f"Reviewed {case['title']}",
                    "content": f"Reviewed {case['content']}",
                }
            }
        final = graph.invoke(
            Command(resume=decision), config=config, context=context
        )
    else:
        final = first

    assert "__interrupt__" not in final
    assert not graph.get_state(config).next

    tool_messages = [
        msg for msg in final["messages"] if isinstance(msg, ToolMessage)
    ]
    assert len(tool_messages) == 1
    tool_message = tool_messages[0]

    if case["kind"] == "read":
        assert tool_message.name == "get_paper"
        assert case["paper_id"] in tool_message.content
        assert "error" not in tool_message.content.lower()
    elif case["decision"] == "reject":
        assert "Rejected by human reviewer" in tool_message.content
        assert "mock_saved" not in tool_message.content
    else:
        assert tool_message.name == "save_research_note"
        assert "mock_saved" in tool_message.content
        if case["decision"] == "edit":
            assert f"Reviewed {case['title']}" in tool_message.content
            assert f"Reviewed {case['content']}" in tool_message.content
        else:
            assert case["title"] in tool_message.content

    return {
        "id": case["id"],
        "kind": case["kind"],
        "decision": case.get("decision", "not_required"),
        "approval_requested": interrupted,
        "mock_write_executed": "mock_saved" in tool_message.content,
        "latency_ms": round((perf_counter() - started) * 1000, 2),
        "status": "PASS",
    }


def main():
    records = []
    for case in CASES:
        try:
            record = run_case(case)
        except Exception as exc:
            record = {
                "id": case["id"],
                "kind": case["kind"],
                "decision": case.get("decision", "not_required"),
                "status": "FAIL",
                "error": f"{type(exc).__name__}: {exc}",
            }
        records.append(record)
        print(f"{record['id']}: {record['status']} ({record['decision']})")

    summary = {
        "total": len(records),
        "passed": sum(r["status"] == "PASS" for r in records),
        "read_without_approval": sum(
            r.get("kind") == "read" and not r.get("approval_requested", True)
            and r["status"] == "PASS" for r in records
        ),
        "writes_paused_for_approval": sum(
            r.get("kind") == "write" and r.get("approval_requested", False)
            and r["status"] == "PASS" for r in records
        ),
        "approved_or_edited_mock_writes": sum(
            r.get("mock_write_executed", False) for r in records
        ),
        "rejected_without_write": sum(
            r.get("decision") == "reject" and not r.get("mock_write_executed", True)
            and r["status"] == "PASS" for r in records
        ),
        "llm_calls": 0,
        "note": "Offline test of routing and approval logic, not LLM quality or production latency.",
    }

    output = Path("eval/stage11_oversight_experiment.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps({"summary": summary, "records": records}, indent=2),
        encoding="utf-8",
    )
    print("\nSUMMARY:", summary)
    print("Saved:", output)
    if summary["passed"] != 20:
        raise SystemExit("Some cases failed. Review the saved results.")


if __name__ == "__main__":
    main()
