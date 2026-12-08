"""MAI580 final Research Assistant demonstration runner (Stage 16 runtime).

SAFETY: There are no paid model calls unless --execute is specified.
Check install: python run_final.py --check
Interactive demo: python run_final.py --execute --user demo-researcher

In a single interactive session switch threads with ':thread <name>' to show
same-user memory carried across independent LangGraph threads. Stage-7's
InMemoryStore is process-local; it does NOT survive a restart. SqliteSaver
checkpoints the separate conversation threads on disk.

A research note write is MOCK-ONLY and always passes the original Stage-14
human approval guard. No files or external services are modified by that tool.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid
from typing import Any

ROOT = Path(__file__).resolve().parent
PRIVATE = ROOT.parent / "mai580-final-demo-local"


def active_configuration(root: Path = ROOT) -> Path:
    from app.stage16_config import load_config  # no LLM needed
    pointer = json.loads((root / "config" / "active.json").read_text(encoding="utf-8-sig"))
    if not isinstance(pointer, dict) or not isinstance(pointer.get("version"), str):
        raise ValueError("config/active.json missing version")
    version = pointer["version"]
    if not (len(version) == 4 and version.startswith("v") and version[1:].isdigit()):
        raise ValueError("Invalid active configuration version")
    path = root / "config" / f"{version}.json"
    if load_config(path).version != version:
        raise ValueError("Active pointer and config version disagree")
    return path


def preflight(root: Path = ROOT) -> int:
    """Offline check; never prints credentials, files or configuration values."""
    required = [
        "requirements.txt", ".env", "config/active.json",
        "app/stage16_config.py", "app/stage16_graph.py", "app/monitor.py",
        "app/security_guards.py", "app/reflection.py",
        "improve/log.jsonl", "eval/attacks.jsonl",
    ]
    print("=== MAI580 Final Integration Preflight (NO API) ===")
    failed = 0
    for filename in required:
        ok = (root / filename).is_file()
        print(f"{'OK' if ok else 'MISSING'}  {filename}")
        failed += not ok
    for dep in ("langgraph", "langchain_core", "langchain_openai", "dotenv"):
        available = importlib.util.find_spec(dep) is not None
        print(f"{'OK' if available else 'MISSING'}  Python module: {dep}")
        failed += not available
    try:
        path = active_configuration(root)
        print(f"OK  Active version: {path.stem}")
    except Exception as exc:
        print(f"CHECK FAILED  Active config: {type(exc).__name__}: {exc}")
        failed += 1
    # A tracked key file is always a release blocker.
    try:
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", ".env"],
                                 cwd=root, capture_output=True, text=True, check=False).returncode == 0
        if tracked:
            print("SECURITY FAILURE: .env is tracked by Git")
            failed += 1
        else:
            print("OK  .env is not tracked by Git")
        ignored = subprocess.run(["git", "check-ignore", "-q", ".env"],
                                 cwd=root, capture_output=True, text=True, check=False).returncode == 0
        if not ignored:
            print("SECURITY WARNING: .env is not covered by .gitignore")
            failed += 1
        else:
            print("OK  .env is git-ignored")
    except FileNotFoundError:
        print("CHECK FAILED  git command not available")
        failed += 1
    print(f"Preflight {'PASS' if not failed else 'FAIL'} ({failed} issue(s))")
    return 1 if failed else 0


def pending_tools(graph: Any, config: dict) -> list[dict] | None:
    from langchain_core.messages import AIMessage
    snapshot = graph.get_state(config)
    if "approval" not in (snapshot.next or ()):
        return None
    for msg in reversed((snapshot.values or {}).get("messages", [])):
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            return msg.tool_calls
    raise RuntimeError("Approval is pending but the proposed tool calls were not found")


def approval_decision(calls: list[dict]) -> dict | None:
    print("\nHUMAN APPROVAL REQUIRED — no write operation has executed.")
    print("The research note write is a MOCK: even approval will not save a real file.")
    for call in calls:
        # Proposal arguments are displayed to the LOCAL reviewer only, never logged.
        print(f"  Tool: {call.get('name')} | arguments: {call.get('args')}")
    while True:
        response = input("Decision [approve/reject/later]> ").strip().lower()
        if response == "approve":
            return {"action": "approve"}
        if response == "reject":
            return {"action": "reject"}
        if response == "later":
            return None
        print("Enter approve, reject or later.")


def print_final_answer(snapshot: Any, *, interrupted: bool) -> None:
    from langchain_core.messages import AIMessage
    if interrupted:
        print("\n[paused] Human approval pending. Return to the thread to decide.")
        return
    for message in reversed((snapshot.values or {}).get("messages", [])):
        if isinstance(message, AIMessage) and message.content and not message.tool_calls:
            print(f"\nagent> {message.content}")
            return
    print("\nagent> No final answer was recorded.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="offline readiness check only")
    mode.add_argument("--execute", action="store_true", help="run the paid interactive LLM demo")
    parser.add_argument("--user", default="demo-researcher", help="use fictional identity in demo")
    parser.add_argument("--thread", default="demo-1", help="initial thread ID")
    args = parser.parse_args(argv)
    if args.check:
        return preflight()
    if not args.user.strip() or not args.thread.strip():
        parser.error("--user and --thread must be nonempty")

    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=True)
    # Protect demo data. Cloud tracing is deliberately disabled, not implied.
    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    os.environ["LANGSMITH_HIDE_INPUTS"] = "true"
    os.environ["LANGSMITH_HIDE_OUTPUTS"] = "true"
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY missing in local .env")

    from langchain_core.messages import HumanMessage
    from langgraph.checkpoint.sqlite import SqliteSaver
    from langgraph.errors import GraphRecursionError
    from langgraph.store.memory import InMemoryStore
    from langgraph.types import Command
    from app.monitor import run_traced
    from app.security_budget import CostBudgetCallback
    from app.stage16_graph import build_graph
    from app.state import Context

    PRIVATE.mkdir(parents=True, exist_ok=True)
    tracefile = PRIVATE / "traces.jsonl"
    dbfile = PRIVATE / "final_cli_checkpoints.db"
    profile_store = InMemoryStore()  # shared across threads in this process
    context = Context(user_id=args.user)
    active_path = active_configuration()
    thread = args.thread
    print("\nMAI580 Final Demo — Evidence-Grounded AI Research Assistant")
    print(f"Active config: {active_path.stem} | same-user demo ID: {args.user}")
    print("Stage16 guarded runtime; write operations are MOCK ONLY.")
    print("Commands: :help, :thread NAME, :new, :memory, :log, :exit")
    print("One LLM/API run per question or approval. Complex requests can exhaust the budget.")
    print(f"Privacy-safe trace log (not in Git): {tracefile}")

    with SqliteSaver.from_conn_string(str(dbfile)) as saver:
        graph = build_graph(active_path, checkpointer=saver, store=profile_store)
        while True:
            conf = {
                "configurable": {"thread_id": thread},
                "recursion_limit": 40,
                "callbacks": [CostBudgetCallback(max_calls=12, budget_usd=0.10)],
            }
            try:
                pending = pending_tools(graph, conf)
                if pending is not None:
                    decision = approval_decision(pending)
                    if decision is None:
                        print(f"Pending approval retained for thread: {thread}")
                        # Switch to another thread instead of blocking loop.
                        other = input("Switch to thread (blank to exit)> ").strip()
                        if not other:
                            break
                        thread = other
                        continue
                    user_input = Command(resume=decision)
                else:
                    question = input(f"\n[{thread}] you> ").strip()
                    if not question:
                        continue
                    if question in (":exit", "exit", "quit"):
                        break
                    if question == ":help":
                        print(":thread NAME (switch conversation, same user); :new; :memory; :log; :exit")
                        continue
                    if question.startswith(":thread "):
                        thread = question.partition(" ")[2].strip()
                        if not thread:
                            print("Thread name cannot be empty.")
                            thread = "demo-1"
                        print(f"Current thread: {thread}")
                        continue
                    if question == ":new":
                        thread = "demo-" + uuid.uuid4().hex[:8]
                        print(f"New independent thread: {thread}")
                        continue
                    if question == ":memory":
                        # Display only on screen, not in trace JSONL.
                        item = profile_store.get(("students", args.user), "profile")
                        print("In-memory profile (same user):", item.value if item else "not yet set")
                        continue
                    if question == ":log":
                        print(f"Local traces: {tracefile}")
                        continue
                    if question.startswith(":"):
                        print("Unknown command; use :help")
                        continue
                    user_input = {"messages": [HumanMessage(content=question)]}

                try:
                    # Uses the existing privacy-safe Stage12 collector. It streams
                    # once and NEVER invokes the graph twice after an interrupt.
                    trace = run_traced(graph, user_input, config=conf, context=context, log=tracefile)
                except (GraphRecursionError, RuntimeError) as exc:
                    print(f"[run error] {type(exc).__name__}; recorded in local trace. No automatic retry.")
                    continue
                snapshot = graph.get_state(conf)
                interrupted = trace["status"] == "interrupted" or bool(snapshot.next)
                print(f"[trace] status={trace['status']}; route={trace.get('route')}; "
                      f"nodes={len(trace.get('nodes') or [])}; "
                      f"latency_s={trace.get('latency_s')}")
                print("[trace] node path:", " → ".join(trace.get("nodes") or []) or "not observed")
                print_final_answer(snapshot, interrupted=interrupted)
            except (KeyboardInterrupt, EOFError):
                print("\nDemo session ended.")
                break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
