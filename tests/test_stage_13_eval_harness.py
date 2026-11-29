"""Offline tests: Stage 13 evaluation schema, safety and trajectory accounting."""

from pathlib import Path
import importlib.util
import json
import subprocess
import sys

import pytest

MODULE = Path(__file__).resolve().parents[1] / "eval" / "run_eval.py"
spec = importlib.util.spec_from_file_location("stage13_eval", MODULE)
eval13 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eval13)


def make_cases(path: Path, count=40, abstain=5):
    with path.open("w", encoding="utf-8") as output:
        for i in range(count):
            record = {"id": f"T{i:02d}", "question": f"Question {i}",
                      "reference_answer": f"Reference {i}",
                      "success_criteria": ["Correct answer"],
                      "should_abstain": i < abstain}
            output.write(json.dumps(record) + "\n")


def test_frozen_testset_minimums(tmp_path):
    dataset = tmp_path / "testset.jsonl"
    make_cases(dataset, 40, 5)
    cases = eval13.read_testset(dataset)
    assert len(cases) == 40
    assert sum(c["should_abstain"] for c in cases) == 5


def test_frozen_testset_rejects_insufficient_abstention(tmp_path):
    dataset = tmp_path / "bad.jsonl"
    make_cases(dataset, 40, 4)
    with pytest.raises(ValueError, match="abstention"):
        eval13.read_testset(dataset)


def test_frozen_testset_rejects_duplicate_ids(tmp_path):
    dataset = tmp_path / "bad.jsonl"
    make_cases(dataset)
    with dataset.open("a", encoding="utf-8") as out:
        out.write(json.dumps({"id":"T00","question":"dup","reference_answer":"A",
                              "success_criteria":["valid"],"should_abstain":False})+"\n")
    with pytest.raises(ValueError, match="Duplicate case"):
        eval13.read_testset(dataset)


@pytest.mark.parametrize("call,expected", [
    ({"name":"get_paper","args":{"identifier":"2210.03629"}}, True),
    ({"name":"get_paper","args":{"identifier":""}}, False),
    ({"name":"search_papers","args":{"query":"agents","limit":16}}, False),
    ({"name":"search_papers","args":{"query":"agents","limit":5}}, True),
    ({"name":"calculate_year_gap","args":{"paper_a":"LoRA","paper_b":"QLoRA"}}, True),
    ({"name":"calculate_year_gap","args":{"paper_a":"2022","paper_b":""}}, False),
    ({"name":"list_papers_by_year","args":{"year":2023}}, True),
    ({"name":"list_papers_by_year","args":{"year":True}}, False),
    ({"name":"catalogue_statistics","args":{}}, True),
    ({"name":"search_policies","args":{"query":"disclosure"}}, True),
    ({"name":"unknown_tool","args":{}}, None),
])
def test_tool_argument_shapes(call, expected):
    assert eval13.validate_tool_arguments(call) is expected


def test_stage10_route_only_with_comparable_gold():
    case = {"expected_route_stage10":"workflow", "target_tools":["search_policies"]}
    result = {"version":"stage-10", "complexity":"predictable", "nodes":["workflow"],
              "proposed_tools":[], "executed_tools":[]}
    score = eval13.assess_trajectory(case, result)
    assert score["route_correct"] is True
    assert score["tool_accuracy_final"] is None
    assert score["outcome_correct_final"] is None
    score_older = eval13.assess_trajectory(case, {**result, "version":"stage-05"})
    assert score_older["route_correct"] is None
    score_no_gold = eval13.assess_trajectory({**case, "expected_route_stage10":None}, result)
    assert score_no_gold["route_correct"] is None


def test_private_output_cannot_be_inside_repository():
    with pytest.raises(ValueError, match="outside"):
        eval13.safe_output_path(eval13.ROOT / "eval" / "stage13_local")


def test_offline_dry_run(tmp_path):
    dataset = tmp_path / "testset.jsonl"
    make_cases(dataset, 45, 5)
    results = subprocess.run(
        [sys.executable, str(MODULE), "--dry-run", "--dataset", str(dataset),
         "--all", "--repeats", "3"],
        capture_output=True, text=True, check=True,
    )
    assert "planned agent runs: 405" in results.stdout
    assert "no agents, judges, or paid APIs" in results.stdout
    assert not (tmp_path / "stage13_runs.jsonl").exists()


def test_summary_reports_operations_not_correctness(tmp_path):
    output = tmp_path / "stage13_runs.jsonl"
    eval13.append_record(output, {"version":"stage-03", "status":"completed", "latency_s":1.25,"route_correct":None})
    eval13.append_record(output, {"version":"stage-03", "status":"error", "latency_s":3,"route_correct":None})
    metrics = eval13.summarize(output)["stage-03"]
    assert metrics["completed_runs"] == 1
    assert metrics["latency_mean_s"] == 1.25
    assert metrics["correctness_not_yet_scored"] is True


def test_worker_imports_historical_graph_from_worktree(tmp_path):
    """A fake archived worktree proves isolation without importing live LangChain."""
    tree = tmp_path / "historical"
    for package in ["app", "langchain_core"]:
        (tree / package).mkdir(parents=True)
        (tree / package / "__init__.py").write_text("", encoding="utf-8")
    (tree / "langchain_core" / "callbacks.py").write_text(
        "class BaseCallbackHandler:\n    pass\n", encoding="utf-8")
    (tree / "langchain_core" / "messages.py").write_text(
        "class HumanMessage:\n    def __init__(self, content): self.content=content\n"
        "class AIMessage:\n    def __init__(self, content):\n"
        "        self.content=content\n        self.tool_calls=[]\n", encoding="utf-8")
    (tree / "app" / "graph.py").write_text(
        "from langchain_core.messages import AIMessage\n"
        "class FakeGraph:\n"
        "    def invoke(self, state, config=None, **kwargs):\n"
        "        cb=config['callbacks'][0]\n"
        "        cb.on_chain_start({}, {}, run_id='fake', tags=['graph:step:1'], "
        "metadata={'langgraph_node':'answer_ai_concept'})\n"
        "        return {'messages':[AIMessage('HISTORICAL_GRAPH_OK')]}\n"
        "def build_graph(): return FakeGraph()\n",
        encoding="utf-8",
    )
    result_path = tmp_path / "worker.json"
    payload = {"case_id":"S01", "question":"What is an AI agent?", "repeat":1, "version":"stage-03"}
    completed = subprocess.run(
        [sys.executable, str(MODULE), "--worker", "--worker-result", str(result_path),
         "--worker-root", str(tmp_path)],
        cwd=tree,
        input=json.dumps(payload), capture_output=True, text=True,
        check=True,
    )
    assert completed.returncode == 0
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert result["status"] == "completed"
    assert result["answer"] == "HISTORICAL_GRAPH_OK"
    assert result["nodes"] == ["answer_ai_concept"]
