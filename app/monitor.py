"""Stage 12: privacy-conscious JSONL monitoring of LangGraph runs.

The trace contains operational metadata only, never prompts, answers,
tool arguments, retrieved documents, user IDs, or approval contents.
"""

import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.callbacks import BaseCallbackHandler
from langgraph.types import Command


# Illustrative GPT-4.1-mini rates used in the Stage 10 benchmark.
# Verify current prices before using these numbers for financial reporting.
PRICE_USD_PER_1M = {"input": 0.40, "output": 1.60}
ALLOWED_CUSTOM_EVENTS = {
    "retrieval", "approval_requested", "approval_resumed", "retry", "security_block", "abstain"
}


def _safe_event(payload):
    """Keep only approved event labels and non-sensitive counters."""
    if not isinstance(payload, dict):
        return None
    name = payload.get("event")
    if name not in ALLOWED_CUSTOM_EVENTS:
        return None
    event = {"event": name}
    for key in ("n_docs", "attempt", "blocked"):
        value = payload.get(key)
        if isinstance(value, (int, bool)) and not isinstance(value, float):
            event[key] = value
    return event


class NodeTimingCollector(BaseCallbackHandler):
    """Time LangGraph nodes using callbacks without retaining state values.

    Parent subgraph timing includes child node time. Do not sum nested spans.
    """

    run_inline = True

    def __init__(self):
        super().__init__()
        self._started = {}
        self.durations = []

    def on_chain_start(
        self, serialized, inputs, *, run_id,
        tags=None, metadata=None, **kwargs
    ):
        # The node tag and metadata distinguish graph steps from other chains.
        if not any(
            str(tag).startswith("graph:step:")
            for tag in tags or []
        ):
            return

        node = (metadata or {}).get("langgraph_node")
        if isinstance(node, str) and node:
            self._started[run_id] = (node, time.perf_counter())

    def _finish(self, run_id, status):
        started = self._started.pop(run_id, None)
        if started is None:
            return
        node, start = started
        self.durations.append({
            "node": node,
            "duration_ms": round(
                (time.perf_counter() - start) * 1000, 2
            ),
            "status": status,
        })

    def on_chain_end(self, outputs, *, run_id, **kwargs):
        self._finish(run_id, "completed")

    def on_chain_error(self, error, *, run_id, **kwargs):
        self._finish(run_id, "error")


def _with_node_timing_callback(config, collector):
    """Copy run config and append the timing handler without mutating it."""
    updated = dict(config or {})
    original = updated.get("callbacks")

    if original is None:
        updated["callbacks"] = [collector]
    elif isinstance(original, (list, tuple)):
        updated["callbacks"] = [*original, collector]
    elif hasattr(original, "copy") and hasattr(original, "add_handler"):
        manager = original.copy()
        manager.add_handler(collector)
        updated["callbacks"] = manager
    else:
        raise TypeError("Unsupported callbacks configuration")

    return updated


def run_traced(graph, inputs, config, context, log="eval/traces.jsonl"):
    """Run a graph, write one JSONL trace, and return the trace metadata.

    The default (v1) LangGraph stream format is used. With multiple modes
    and subgraphs=True, each stream item is (namespace, mode, payload).
    """
    trace = {
        "run_id": str(uuid.uuid4()),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "completed",
        "route": None,
        "nodes": [],
        "tool_calls": [],
        "events": [],
        "tokens_in_observed": 0,
        "tokens_out_observed": 0,
        "usage_metadata_observed": False,
        "latency_s": 0.0,
        "estimated_llm_cost_usd": None,
        "error_type": None,
        "last_node": None,
        "node_timings": [],
    }
    if isinstance(inputs, Command) and inputs.resume is not None:
        trace["events"].append({"event": "approval_resumed"})
    started = time.perf_counter()
    seen_usage = set()
    seen_calls = set()
    timing = NodeTimingCollector()
    traced_config = _with_node_timing_callback(config, timing)

    def record_message(message, *, record_tools=False):
        usage = getattr(message, "usage_metadata", None)
        if isinstance(usage, dict) and usage:
            # Deduplicate observed usage across stream messages and node updates.
            message_id = getattr(message, "id", None) or id(message)
            if message_id not in seen_usage:
                seen_usage.add(message_id)
                trace["usage_metadata_observed"] = True
                trace["tokens_in_observed"] += usage.get("input_tokens", 0) or 0
                trace["tokens_out_observed"] += usage.get("output_tokens", 0) or 0

        # Streamed message chunks can carry incomplete tool calls whose
        # name or ID is empty. Record tools only from completed node updates.
        if not record_tools:
            return
        for call in getattr(message, "tool_calls", None) or []:
            if not isinstance(call, dict):
                continue
            name = call.get("name")
            call_id = call.get("id")
            if not isinstance(name, str) or not name.strip():
                continue
            if not isinstance(call_id, str) or not call_id.strip():
                continue
            if call_id not in seen_calls:
                seen_calls.add(call_id)
                trace["tool_calls"].append(name.strip())

    try:
        for namespace, mode, payload in graph.stream(
            inputs,
            config=traced_config,
            context=context,
            stream_mode=["updates", "messages", "custom"],
            subgraphs=True,
        ):
            if mode == "custom":
                event = _safe_event(payload)
                if event is not None:
                    trace["events"].append(event)
                continue

            if mode == "messages":
                if isinstance(payload, tuple) and len(payload) == 2:
                    record_message(payload[0])
                continue

            if mode != "updates" or not isinstance(payload, dict):
                continue

            for node, update in payload.items():
                if node == "__interrupt__":
                    trace["status"] = "interrupted"
                    trace["events"].append({"event": "approval_requested"})
                    continue

                path = [str(part).split(":")[0] for part in namespace]
                path.append(str(node))
                node_name = "/".join(path)
                trace["nodes"].append(node_name)
                trace["last_node"] = node_name

                if isinstance(update, dict):
                    if update.get("complexity") in ("simple", "predictable", "complex"):
                        trace["route"] = update["complexity"]
                    messages = update.get("messages") or []
                    if isinstance(messages, list):
                        for message in messages:
                            record_message(message, record_tools=True)

        if hasattr(graph, "get_state"):
            snapshot = graph.get_state(config)
            if getattr(snapshot, "next", ()):
                trace["status"] = "interrupted"

    except Exception as exc:
        trace["status"] = "error"
        trace["error_type"] = type(exc).__name__  # No exception text.
        raise

    finally:
        trace["latency_s"] = round(time.perf_counter() - started, 3)
        trace["node_timings"] = timing.durations
        if trace["usage_metadata_observed"]:
            trace["estimated_llm_cost_usd"] = round(
                (trace["tokens_in_observed"] * PRICE_USD_PER_1M["input"]
                 + trace["tokens_out_observed"] * PRICE_USD_PER_1M["output"])
                / 1_000_000,
                8,
            )
        path = Path(log)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(trace, ensure_ascii=False) + "\n")

    return trace
