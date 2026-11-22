
# MAI580 — Milestone 3 Progress Report

**Project:** AI Research Assistant
**Framework:** LangGraph
**Milestone:** M3 — Human Oversight, Monitoring, and Evaluation

---

## Stage 11: Human Oversight

### 1. Objective

Extend the Stage 10 Hybrid AI Research Assistant with human approval before executing write operations, while preserving the existing research, retrieval, planning, and memory capabilities.

### 2. Implementation

Implemented a Human-in-the-Loop (HITL) workflow using LangGraph's `interrupt()` and `Command(resume=...)`.

The implementation includes:

- `save_research_note`: A mock write tool that simulates saving research notes without modifying actual files or databases.
- `WRITE_TOOLS`: Explicit identification of actions requiring human approval.
- `approval`: An interrupt-based review node supporting approve, reject, and edit decisions.
- `route_after_stage11_agent`: Routes read operations directly to tools and write operations through human approval.
- `stage11_integrated_graph.py`: Combines Stage 10's direct LLM, workflow, and planning branches with the Stage 11 approval-capable agent.
- `run_stage11.py`: An interactive command-line interface for reviewing pending tool calls.
- `SqliteSaver`: Persists interrupted execution state so pending approvals can be recovered across process restarts.

The Stage 10 application remains available independently.

### 3. Human Approval Behaviour

| Decision | System Behaviour                                      |
| -------- | ----------------------------------------------------- |
| Approve  | Resume and execute the proposed mock write            |
| Reject   | Return a rejection result without executing the write |
| Edit     | Replace the proposed write arguments before execution |

The approval node performs no write operation before calling `interrupt()`.

### 4. Experiment Results

An offline experiment evaluated 20 requests using a deterministic mock agent.

| Metric                                  | Result |
| --------------------------------------- | -----: |
| Total test requests                     |     20 |
| Successful test cases                   |     20 |
| Read requests executed without approval |  10/10 |
| Write requests paused for approval      |  10/10 |
| Approved or edited mock writes          |    7/7 |
| Rejections handled without writing      |    3/3 |
| LLM calls during offline experiment     |      0 |

**Offline experiment success rate: 100%.**

These results verify approval logic and graph routing, not the accuracy of LLM tool-selection decisions or production latency.

Detailed results: `eval/stage11_oversight_experiment.json`.

### 5. SQLite Persistence Experiment

Two restart-recovery tests were performed:

1. Standalone Stage 11 approval graph.
2. Integrated Stage 10 + Stage 11 graph.

Both experiments:

- Paused before executing a proposed write.
- Saved the pending state using SQLite.
- Closed the initial Python process.
- Recovered the interruption in a new Python process using the same thread ID.
- Executed exactly one mock write after approval.

The SQLite checkpointer persists conversation execution state. Long-term user memory remains in `InMemoryStore` and is not guaranteed to survive application restarts.

### 6. Real LLM Verification

The integrated assistant was tested interactively using GPT-4.1-mini.

| Scenario          | Observed Result                                                 |
| ----------------- | --------------------------------------------------------------- |
| Approve           | Proposed write executed after human approval                    |
| Reject            | Agent acknowledged rejection without repeating the write        |
| Edit              | Agent used the revised title and content                        |
| Mock confirmation | Agent explicitly stated that no real file or database was saved |

All three human decision scenarios completed successfully.

An additional correction ensured that simulated write results are not presented as successful persistent storage.

### 7. Automated Testing

The complete project test suite passed:

**63 passed, 0 failed.**

Tests cover approval, rejection, editing, routing, integrated architecture behaviour, and accurate mock-write confirmations.

### 8. Reflection

**Why is human oversight necessary?**

Research assistants may generate useful content, but actions that change stored information require greater control. Human approval separates the agent's proposed action from authorization to execute it. This reduces the risk of unintended modifications.

**What happens when an interrupt occurs?**

LangGraph pauses execution and saves the relevant graph state. The user can inspect the proposed tool call and resume execution with an approval, rejection, or edited arguments. The same thread ID is required to recover the pending execution.

**What did the experiments reveal?**

The tested approval mechanism reliably prevented mock writes before authorization. SQLite checkpointing preserved pending approvals across Python restarts. Explicit handling of mock tool results was also necessary to prevent misleading success confirmations.

### 9. Limitations and Next Steps

- The write tool simulates persistence; no actual research note is stored.
- The 20-request experiment uses a mock agent and does not measure real-world LLM decision accuracy.
- The integrated research branches were verified with mocked routing tests; broader end-to-end evaluation is still needed.
- Initial write-intent routing uses a heuristic and may require additional coverage.
- SQLite checkpoint persistence does not imply persistent long-term user memory.

Stage 12 will add monitoring and execution metrics. Stage 13 will introduce systematic evaluation of the integrated assistant.
