# MAI580 Research Assistant — Stage 12 Monitoring Report

**Date:** 28 November 2026
**Component:** LangGraph operational monitoring, LangSmith tracing, and human-in-the-loop observability
**Core commit:** `e9a18a1` (`feat(stage12): integrate monitoring and LangSmith tracing`)
**Dependency commit:** `e844964` (`fix(stage12): pin validated LangSmith dependencies`)

## 1. Executive summary

Stage 12 implements privacy-conscious local JSONL monitoring and LangSmith cloud tracing for the MAI580 Research Assistant. Local smoke tests demonstrated execution monitoring for the actual Research Assistant, while LangSmith displayed nested LangGraph spans. A human-in-the-loop (HITL) scenario was interrupted for human review and then resumed from a SQLite checkpoint with a **reject** decision. The subsequent monitoring test verified the presence of the `approval_resumed` event without logging the decision text.

The latest reported offline regression suite passed: **71/71 tests in 41.96 seconds**. This is evidence of the tests executed; it does not establish answer quality or exhaustive security coverage.

## 2. Monitoring design and verification

| Component                | Evidence / observed result                                                                                                                                                                                                 |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Local operational traces | `app/monitor.py` writes JSONL records to `eval/traces.jsonl`; a real-agent run produced `completed` status, `simple` route, and recorded nodes.                                                                    |
| Cloud tracing            | LangSmith displayed the actual Research Assistant execution with nested LangGraph and LLM spans.                                                                                                                           |
| HITL interrupt           | The local log recorded `interrupted` with the `approval_requested` event.                                                                                                                                              |
| HITL resume / rejection  | A saved thread resumed via SQLite, and the agent returned a rejection confirmation; the local log recorded `completed` with the path `approval → agent → remember`.                                                  |
| Resume event regression  | A new test checks that `approval_resumed` is recorded without persisting the private reason or thread identifier.                                                                                                        |
| Regression suite         | 71 tests passed (last reported run: 41.96 s).                                                                                                                                                                              |
| Dependency compatibility | `pip check` reported `No broken requirements found`; `pip install --dry-run -r requirements.txt` reported all pinned requirements already satisfied, including `langsmith==0.14.9` and `langchain-core==1.6.11`. |

**Privacy boundary:** The local logger is designed to keep operational metadata and approved event labels, not prompts, answers, retrieval content, tool arguments, user identifiers, or approval content. Privacy behaviour has been tested for selected cases, but these results are not a comprehensive privacy or security audit. Cloud visibility of inputs and outputs was disabled in the tested configuration.

## 3. Thirty-run monitoring benchmark

*`eval/stage12_monitoring_summary.json`.*

| Metric                                           |             Observed value |
| ------------------------------------------------ | -------------------------: |
| Total runs                                       |                         30 |
| Completed runs                                   |                         30 |
| Recorded error rate                              |                         0% |
| Mean end-to-end latency (completed runs)         |                   9.0555 s |
| Median (p50) latency                             |                   5.7855 s |
| p95 latency                                      |                  22.6549 s |
| Observed input tokens                            |                     57,999 |
| Observed output tokens                           |                      7,501 |
| Estimated observed LLM cost, total               |              USD 0.0352012 |
| Estimated observed LLM cost, mean per priced run |             USD 0.00117337 |
| Runs with usage metadata                         |                         30 |
| Runs with node timing data                       |                         30 |
| Timed node spans                                 | 307 (all marked completed) |
| Custom retrieval events                          |                         11 |
| Retrieved documents counted in events            |                         28 |

**Routing distribution:** `simple`: 10 runs; `predictable`: 11; `complex`: 9.

**Observed tool calls:** `get_paper`: 21; `list_papers_by_year`: 1. Some workflow nodes retrieve data without tool calls.

### 3.1 Latency by selected node

These are measured callback-span durations, **not exclusive CPU time**. Parent spans may include child time and must not be added together.

| Node                    | Completed spans |        Mean |          p95 |
| ----------------------- | --------------: | ----------: | -----------: |
| `planner`             |              18 | 9,425.21 ms | 20,895.16 ms |
| `executor`            |              22 | 2,875.66 ms |  3,931.94 ms |
| `replanner`           |              22 | 2,786.52 ms |  5,078.84 ms |
| `agent`               |              44 | 1,434.94 ms |  2,415.30 ms |
| `classify_complexity` |              30 | 1,479.28 ms |  3,864.48 ms |
| `direct_answer`       |              10 | 2,260.58 ms |  3,367.47 ms |

The `planner` was the slowest **reported named component on average** among the selected nodes, with a maximum observed span of 20.904 s. This suggests a useful area for further profiling; it does not itself establish a causal performance bottleneck.

## 4. Interpretation and limitations

1. **Completion is not correctness.** Thirty completed runs and zero reported errors measure operational execution, not relevance, factuality, citation quality, or safety of answers.
2. **Sample size is limited.** p95 is linearly interpolated and can vary materially with a 30-run sample; do not present it as a production-level service guarantee.
3. **Cost estimates are partial.** The quoted LLM cost excludes embeddings, indexing, infrastructure, and any unobserved usage. Rates are illustrative and should be revalidated before financial reporting.
4. **Span timings overlap.** Nested parent timings include child spans, so sum of per-node timings does not equal total execution latency.
5. **Warnings remain for follow-up.** The LangSmith agent-addressing API emitted a beta warning during tracing tests; a Pydantic serializer warning was also observed on an HITL resume. Neither blocked the reported run, but they merit separate maintenance review.
6. **Data protection.** Raw trace logs, checkpoint databases, `.env`, and local development outputs should remain outside version control. This report intentionally excludes raw run IDs and thread/user identifiers.

## 5. Stage 12 completion and release status

- [X] Core Stage 12 code committed locally as `e9a18a1`.
- [X] Offline regression suite: 71/71 passed.
- [X] Real-agent local monitoring and cloud tracing observed.
- [X] HITL interruption, rejection, and SQLite resume observed.
- [X] `approval_resumed` privacy test passed.
- [X] `requirements.txt` pins the tested compatible versions; `pip check` and `pip install --dry-run -r requirements.txt` passed. Dependency commit: `e844964`.
- [X] Review and commit the Stage 12 benchmark and verification scripts required for reproducibility.
- [X] Re-check staged files for secrets, local traces, user data, and accidental artifacts.
- [X] Push validated commits to GitHub.
