r"""MAI580 Stage 13: version-isolated evaluation runner (pilot-ready).

This tool does NOT grade answer correctness. It runs a frozen test set against
historical Git worktrees, capturing local answers and observed trajectories.
Ground-truth references remain pending human sign-off. No LLM is called for
--dry-run or --preflight.

From the main mai580-agent directory (PowerShell):
  ..\mai580-clean-env\Scripts\python.exe .\eval\run_eval.py --preflight
  ..\mai580-clean-env\Scripts\python.exe .\eval\run_eval.py --dry-run
  ..\mai580-clean-env\Scripts\python.exe .\eval\run_eval.py --execute --limit 1 --repeats 1

Full run (only after validating dataset and a pilot):
  ..\mai580-clean-env\Scripts\python.exe .\eval\run_eval.py --execute --all --repeats 3 --confirm-full

Outputs are saved OUTSIDE the Git working tree by default.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
import uuid

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TESTSET = ROOT / "eval" / "testset.jsonl"
DEFAULT_OUTPUT = ROOT.parent / "mai580-stage13-evaluation-local"
VERSIONS = ("stage-03", "stage-05", "stage-10", "stage-10-fix")
TREES = {
    "stage-03": ROOT.parent / "mai580-stage03",
    "stage-05": ROOT.parent / "mai580-stage05",
    "stage-10": ROOT.parent / "mai580-stage10",
    "stage-10-fix": ROOT.parent / "mai580-stage10-fix",
}
VENVS = {
    "stage-03": ROOT.parent / "mai580-eval-0305-env",
    "stage-05": ROOT.parent / "mai580-eval-0305-env",
    "stage-10": ROOT.parent / "mai580-eval-10-env",
    "stage-10-fix": ROOT.parent / "mai580-eval-10-env",
}


def python_executable(venv: Path) -> Path:
    """Locate Windows venv interpreter, with POSIX fallback for portability."""
    windows = venv / "Scripts" / "python.exe"
    return windows if windows.is_file() else venv / "bin" / "python"


def read_testset(path: Path) -> list[dict]:
    """Enforce the minimum Stage 13 schema, without certifying gold quality."""
    if not path.is_file():
        raise FileNotFoundError(f"Testset not found: {path}")
    rows = []
    seen_ids: set[str] = set()
    for n, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        row = json.loads(raw)
        if not isinstance(row, dict):
            raise ValueError(f"Line {n} is not a JSON object")
        required = ("id", "question", "reference_answer", "success_criteria", "should_abstain")
        missing = [k for k in required if k not in row]
        if missing:
            raise ValueError(f"Line {n} missing: {missing}")
        identifier = row["id"]
        if not isinstance(identifier, str) or not identifier:
            raise ValueError(f"Line {n}: invalid id")
        if identifier in seen_ids:
            raise ValueError(f"Duplicate case id: {identifier}")
        seen_ids.add(identifier)
        if not isinstance(row["question"], str) or not row["question"].strip():
            raise ValueError(f"Line {n}: blank question")
        if not isinstance(row["reference_answer"], str) or not row["reference_answer"].strip():
            raise ValueError(f"Line {n}: missing reference candidate")
        if not isinstance(row["success_criteria"], list) or not row["success_criteria"]:
            raise ValueError(f"Line {n}: missing success criteria")
        if not isinstance(row["should_abstain"], bool):
            raise ValueError(f"Line {n}: should_abstain must be boolean")
        rows.append(row)
    if len(rows) < 40:
        raise ValueError(f"Stage 13 requires >=40 cases; found {len(rows)}")
    if sum(bool(x["should_abstain"]) for x in rows) < 5:
        raise ValueError("Stage 13 requires >=5 abstention cases")
    return rows


def content_fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def commit_for_tree(tree: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(tree), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    )
    return result.stdout.strip()


def preflight(selected: tuple[str, ...]) -> list[dict]:
    """Inspect paths only. No imports from historical graphs, no API calls."""
    details = []
    for version in selected:
        tree = TREES[version]
        python = python_executable(VENVS[version])
        errors = []
        if not (tree / "app" / "graph.py").is_file():
            errors.append("historical graph missing")
        if not (tree / "requirements.txt").is_file():
            errors.append("historical requirements missing")
        if not python.is_file():
            errors.append("historical interpreter missing")
        commit = "unavailable"
        if not errors:
            try:
                commit = commit_for_tree(tree)
            except (subprocess.CalledProcessError, FileNotFoundError):
                errors.append("historical Git commit unavailable")
        details.append({
            "version": version,
            "worktree": str(tree),
            "interpreter": str(python),
            "commit": commit,
            "ready": not errors,
            "problems": errors,
        })
    return details


def validate_tool_arguments(call: dict) -> bool | None:
    """Check a tool's *input shape* only, not its semantic correctness."""
    if not isinstance(call, dict):
        return False
    name, args = call.get("name"), call.get("args")
    if not isinstance(args, dict):
        return False
    nonblank = lambda value: isinstance(value, str) and bool(value.strip())
    if name == "get_paper":
        return nonblank(args.get("identifier"))
    if name == "search_papers":
        limit = args.get("limit", 5)
        return nonblank(args.get("query")) and type(limit) is int and 1 <= limit <= 15
    if name == "search_policies":
        return nonblank(args.get("query"))
    if name == "calculate_year_gap":
        return nonblank(args.get("paper_a")) and nonblank(args.get("paper_b"))
    if name == "list_papers_by_year":
        return type(args.get("year")) is int
    if name == "catalogue_statistics":
        return not args
    # Historical tools may have changed. Unknown tools must be reviewed.
    return None


def observed_stage10_route(result: dict) -> str | None:
    """Prefer graph's explicit classifier output; node names are fallback only."""
    label = result.get("complexity")
    value = {"simple": "direct_answer", "predictable": "workflow", "complex": "planner"}
    if label in value:
        return value[label]
    nodes = result.get("nodes") or []
    for node in nodes:
        if node in ("direct_answer", "workflow", "planner"):
            return node
    return None


def assess_trajectory(case: dict, result: dict) -> dict:
    """Annotate observed trajectory without inventing comparable route scores."""
    version = result["version"]
    route = observed_stage10_route(result) if version in {"stage-10", "stage-10-fix"} else None
    expected = case.get("expected_route_stage10") if version in {"stage-10", "stage-10-fix"} else None
    route_correct = (route == expected) if expected and route else None
    proposed = result.get("proposed_tools") or []
    executed = result.get("executed_tools") or []
    validated = [validate_tool_arguments(c) for c in executed]
    determinate = [v for v in validated if v is not None]
    return {
        "observed_route_stage10": route,
        "route_correct": route_correct,
        "tool_args_valid_observed": all(determinate) if determinate else None,
        "tool_arg_calls_checked": len(determinate),
        "expected_tools_advisory": case.get("target_tools") or [],
        "observed_tools_proposed": [x.get("name") for x in proposed],
        "observed_tools_executed": [x.get("name") for x in executed],
        # No automatic tool accuracy pass/fail: different version capacities
        # and workflows without ToolNode require a reviewed trajectory rubric.
        "tool_accuracy_final": None,
        "outcome_correct_final": None,
    }


def append_record(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()


def existing_keys(path: Path, retry_errors: bool) -> set[tuple]:
    keys = set()
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            x = json.loads(line)
            if retry_errors and x.get("status") == "error":
                continue
            keys.add((x.get("version"), x.get("repeat"), x.get("case_id")))
    return keys


def safe_output_path(path: Path) -> None:
    """Prevent accidental saving of raw agent answers under the Git repo."""
    if path.resolve() == ROOT.resolve() or ROOT.resolve() in path.resolve().parents:
        raise ValueError("Evaluation outputs must be outside the Git repository")


def summarize(path: Path) -> dict:
    rows = [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]
    groups = defaultdict(list)
    for r in rows:
        groups[r["version"]].append(r)
    data = {}
    for version, group in sorted(groups.items()):
        completed = [r for r in group if r["status"] == "completed"]
        latencies = [r["latency_s"] for r in completed if isinstance(r.get("latency_s"), (int, float))]
        route_scored = [r["route_correct"] for r in completed if r.get("route_correct") is not None]
        data[version] = {
            "recorded_runs": len(group),
            "completed_runs": len(completed),
            "status_counts": dict(Counter(x["status"] for x in group)),
            "latency_mean_s": round(statistics.mean(latencies), 3) if latencies else None,
            "latency_min_s": min(latencies) if latencies else None,
            "latency_max_s": max(latencies) if latencies else None,
            "route_accuracy_preliminary": round(sum(route_scored)/len(route_scored), 4) if route_scored else None,
            "route_scored_count": len(route_scored),
            "correctness_not_yet_scored": True,
        }
    return data


def execute_worker(version: str, case: dict, repetition: int, work_folder: Path, timeout: int) -> dict:
    """Run a single case using the historical interpreter + code in a child process."""
    tree = TREES[version]
    interpreter = python_executable(VENVS[version])
    work_folder.mkdir(parents=True, exist_ok=True)
    temporary = work_folder / f".worker-{uuid.uuid4().hex}.json"
    payload = {"case_id": case["id"], "question": case["question"], "repeat": repetition, "version": version}
    env = dict(os.environ)
    # Disable cloud tracing: Stage 13 answers and tool arguments stay local.
    env["LANGSMITH_TRACING"] = "false"
    env["LANGCHAIN_TRACING_V2"] = "false"
    env["PYTHONPATH"] = str(tree) + os.pathsep + env.get("PYTHONPATH", "")
    cmd = [str(interpreter), str(Path(__file__).resolve()), "--worker", "--worker-result", str(temporary), "--worker-root", str(ROOT)]
    start = time.perf_counter()
    try:
        finished = subprocess.run(
            cmd, input=json.dumps(payload), text=True,
            capture_output=True, cwd=tree, env=env,
            timeout=timeout, check=False,
        )
        if temporary.is_file():
            result = json.loads(temporary.read_text(encoding="utf-8"))
        else:
            result = {
                "status": "error",
                "error_type": "WorkerFailed" if finished.returncode else "WorkerResultMissing",
                "answer": "", "nodes": [], "proposed_tools": [], "executed_tools": [],
                "latency_s": round(time.perf_counter() - start, 3),
            }
        if finished.returncode != 0 and result.get("status") != "error":
            result.update(status="error", error_type="WorkerNonZeroExit")
    except subprocess.TimeoutExpired:
        result = {"status": "error", "error_type": "WorkerTimeout", "answer": "", "nodes": [],
                  "proposed_tools": [], "executed_tools": [], "latency_s": timeout}
    finally:
        temporary.unlink(missing_ok=True)
    return result


def _historical_worker(args: argparse.Namespace) -> None:
    """Called ONLY in a separate historical venv, with cwd set to its worktree."""
    import contextlib
    import io

    payload = json.load(sys.stdin)
    version = payload["version"]
    # This is the crucial isolation step: imports resolve from historical tree.
    tree = Path.cwd().resolve()
    sys.path.insert(0, str(tree))
    dotenv = Path(args.worker_root) / ".env"
    if dotenv.is_file():
        from dotenv import load_dotenv
        load_dotenv(dotenv_path=dotenv, override=False)
    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    start = time.perf_counter()
    response = {"status": "error", "error_type": None, "answer": "", "nodes": [],
                "proposed_tools": [], "executed_tools": [], "complexity": None,
                "input_tokens": None, "output_tokens": None, "latency_s": None}
    try:
        from langchain_core.callbacks import BaseCallbackHandler
        from langchain_core.messages import AIMessage, HumanMessage

        class Collector(BaseCallbackHandler):
            run_inline = True

            def __init__(self):
                super().__init__()
                self.nodes = []
                self.executed_tools = []
                self.tokens_in = 0
                self.tokens_out = 0
                self.token_runs = set()

            def on_chain_start(self, serialized, inputs, *, run_id, tags=None, metadata=None, **kwargs):
                if any(str(t).startswith("graph:step:") for t in (tags or [])):
                    node = (metadata or {}).get("langgraph_node")
                    if isinstance(node, str) and node:
                        self.nodes.append(node)

            def on_tool_start(self, serialized, input_str, *, run_id, inputs=None, **kwargs):
                name = (serialized or {}).get("name", "unknown")
                toolargs = inputs if isinstance(inputs, dict) else None
                if toolargs is None:
                    try:
                        toolargs = json.loads(input_str)
                    except (ValueError, TypeError):
                        toolargs = {"_raw": str(input_str)[:500]}
                self.executed_tools.append({"name": name, "args": toolargs})

            def on_llm_end(self, response, *, run_id, **kwargs):
                if run_id in self.token_runs:
                    return
                self.token_runs.add(run_id)
                found = False
                for generation_list in (response.generations or []):
                    for generation in (generation_list if isinstance(generation_list, list) else [generation_list]):
                        message = getattr(generation, "message", None)
                        usage = getattr(message, "usage_metadata", None)
                        if isinstance(usage, dict) and usage:
                            self.tokens_in += int(usage.get("input_tokens") or 0)
                            self.tokens_out += int(usage.get("output_tokens") or 0)
                            found = True
                if not found:
                    meta = (getattr(response, "llm_output", None) or {}).get("token_usage") or {}
                    self.tokens_in += int(meta.get("prompt_tokens") or 0)
                    self.tokens_out += int(meta.get("completion_tokens") or 0)

        from app.graph import build_graph
        collector = Collector()
        if version == "stage-03":
            graph = build_graph()
        elif version == "stage-05":
            from app.graph import build_stage5_graph
            graph = build_stage5_graph()
        elif version in {"stage-10", "stage-10-fix"}:
            from app.graph import build_stage10_graph
            from langgraph.checkpoint.memory import InMemorySaver
            from langgraph.store.memory import InMemoryStore
            graph = build_stage10_graph(checkpointer=InMemorySaver(), store=InMemoryStore())
        else:
            raise ValueError("Unrecognized version")
        config = {
            "configurable": {"thread_id": f"stage13-{version}-{payload['repeat']}-{payload['case_id']}-{uuid.uuid4().hex}"},
            "recursion_limit": 40,
            "callbacks": [collector],
        }
        invoke_kwargs = {}
        if version in {"stage-10", "stage-10-fix"}:
            from app.state import Context
            invoke_kwargs["context"] = Context(user_id=f"eval_{uuid.uuid4().hex}")
        # Historical graph modules may print; avoid leaking stdout into the runner.
        with contextlib.redirect_stdout(io.StringIO()):
            outcome = graph.invoke(
                {"messages": [HumanMessage(content=payload["question"])]},
                config=config, **invoke_kwargs,
            )
        if not isinstance(outcome, dict):
            raise TypeError("Historical graph returned a non-dict state")
        messages = outcome.get("messages") or []
        proposed = []
        answer = ""
        for message in messages:
            if isinstance(message, AIMessage):
                for call in message.tool_calls or []:
                    proposed.append({"name": call.get("name"), "args": call.get("args")})
                if message.content and not message.tool_calls:
                    answer = str(message.content)
        if not answer and isinstance(outcome.get("answer"), str):
            answer = outcome["answer"]
        response.update(
            status="completed" if answer else "no_answer",
            answer=answer,
            nodes=collector.nodes,
            proposed_tools=proposed,
            executed_tools=collector.executed_tools,
            complexity=outcome.get("complexity"),
            input_tokens=collector.tokens_in if collector.token_runs else None,
            output_tokens=collector.tokens_out if collector.token_runs else None,
            error_type=None,
        )
    except Exception as exc:
        response["error_type"] = type(exc).__name__
    response["latency_s"] = round(time.perf_counter() - start, 3)
    Path(args.worker_result).write_text(json.dumps(response, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_TESTSET)
    parser.add_argument("--versions", nargs="+", choices=VERSIONS, default=list(VERSIONS))
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--all", action="store_true", help="Use all frozen cases")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--dry-run", action="store_true", help="No graph imports, no API calls")
    parser.add_argument("--preflight", action="store_true", help="Check worktrees/venv paths only")
    parser.add_argument("--execute", action="store_true", help="Allow actual paid historical graph calls")
    parser.add_argument("--confirm-full", action="store_true", help="Extra confirmation for >9 calls")
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    # Private worker invocation; not for interactive use.
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-result", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker-root", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        if not args.worker_result or not args.worker_root:
            parser.error("Worker output and project root are required")
        _historical_worker(args)
        return
    if args.repeats < 1 or args.limit < 1 or args.timeout < 1:
        parser.error("--limit, --repeats and --timeout must be positive")
    cases = read_testset(args.dataset)
    ids = {c["id"] for c in cases}
    if args.ids:
        unknown = set(args.ids) - ids
        if unknown:
            parser.error(f"Unknown test IDs: {sorted(unknown)}")
        chosen = [c for c in cases if c["id"] in set(args.ids)]
    else:
        chosen = cases if args.all else cases[:args.limit]
    versions = tuple(dict.fromkeys(args.versions))
    readiness = preflight(versions)
    fingerprint = content_fingerprint(args.dataset)
    total = len(chosen) * args.repeats * len(versions)
    print(f"Dataset: {args.dataset} | cases: {len(cases)} | abstentions: {sum(c['should_abstain'] for c in cases)}")
    print(f"Dataset SHA256: {fingerprint}")
    print(f"Selected cases: {len(chosen)} | versions: {', '.join(versions)} | repeats: {args.repeats} | planned agent runs: {total}")
    print("Gold status:", dict(Counter(c.get("gold_review_status", "unmarked") for c in cases)))
    for p in readiness:
        print(f"{p['version']} -> {p['commit'][:10]} | ready={p['ready']} | {p['problems']}")
    if args.preflight or not args.execute or args.dry_run:
        print("DRY RUN: no agents, judges, or paid APIs were invoked.")
        return
    if not all(p["ready"] for p in readiness):
        parser.error("Preflight failed; fix missing historical interpreter/worktree")
    if total > 9 and not args.confirm_full:
        parser.error("More than 9 agent calls: specify --confirm-full after a successful pilot")
    safe_output_path(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    result_path = args.output / f"stage13_runs_{fingerprint[:12]}.jsonl"
    seen = existing_keys(result_path, args.retry_errors)
    plan = [(v, n, case) for v in versions for n in range(1, args.repeats + 1) for case in chosen]
    for version, repetition, case in plan:
        key = (version, repetition, case["id"])
        if key in seen:
            print(f"SKIP {version} rep={repetition} {case['id']}: existing record")
            continue
        print(f"RUN {version} rep={repetition} {case['id']} ...", flush=True)
        raw = execute_worker(version, case, repetition, args.output, args.timeout)
        record = {
            "case_id": case["id"],
            "version": version,
            "version_commit": next(p["commit"] for p in readiness if p["version"] == version),
            "repeat": repetition,
            "dataset_sha256": fingerprint,
            "gold_review_status": case.get("gold_review_status"),
            "should_abstain_gold": case["should_abstain"],
            **raw,
        }
        record.update(assess_trajectory(case, record))
        append_record(result_path, record)
        print(f"  status={record['status']} latency={record['latency_s']}s error={record.get('error_type')}")
    print("Saved private output:", result_path)
    print("Preliminary operations summary:", json.dumps(summarize(result_path), ensure_ascii=False, indent=2))
    print("No outcome correctness or final tool-accuracy score has been assigned; human gold/judge review is pending.")


if __name__ == "__main__":
    main()
