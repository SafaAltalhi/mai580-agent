---

## Stage 9: Planning (Plan–Execute–Replan)

### Objective and implementation

Stage 9 extends the AI Research Assistant with a structured Planner, an Executor that uses the Stage 5 ReAct graph, and a Replanner that decides whether to execute additional steps or deliver a final answer. The planning state tracks the remaining `plan`, accumulated `past_steps`, and `executed_tools`. The Executor receives previous step results as context. To mitigate repeated execution, the Replanner filters the most recently attempted identical step and enforces a maximum of eight executions.

The first planning trace repeatedly attempted to summarize a paper whose full content was not available through the catalogue, eventually reaching `GraphRecursionError`. After adding prior-result context and retry limits, a metadata-based planning task completed successfully. This is evidence of a **tested fix for the specific failure mode**, not a general guarantee of termination under every possible state or prompt.

### Experiment: Stage 5 ReAct vs Stage 9 Planning

Eight multi-part requests were executed with each architecture (16 saved runs). All 16 graph invocations finished without an exception, but task completeness was assessed separately by manually examining the final answers.

| Metric | ReAct | Planning |
|---|---:|---:|
| Requests executed | 8 | 8 |
| Complete final answers (strict review) | 8/8 (100%) | 6/8 (75%) |
| Tool calls | 27 | 19 |
| Total LLM tokens | 16,031 | 37,666 |
| Total latency | 31.11 s | 73.28 s |
| Average latency per request | 3.89 s | 9.16 s |

Planning reduced tool calls by **29.6%** but used **135.0% more LLM tokens** and **135.6% more total latency**. This demonstrates that fewer external tool calls do not automatically mean better end-to-end efficiency.

**Observed quality failures:** In L03, Planning reported three papers in 2022 among the three named works, whereas the catalogue-wide total was four. This question is ambiguous; treating the count as limited to the named three papers would increase Planning completion to **7/8 (87.5%)**. In L08, Planning omitted the fourth 2022 catalogue paper, *FlashAttention*, from its final answer despite retrieving it in an intermediate step. L08 is incomplete under either interpretation.

**Case where Planning performed worse:** L08 required **1 tool call** with Planning versus **4** with ReAct, but Planning's final answer was incomplete and consumed more tokens (**2,527 vs 1,788**) and time (**5.73 vs 3.16 s**).

### Interpretation and limitations

For these bounded catalogue-metadata questions, direct ReAct was more reliable and efficient than the added planning workflow. Planning may prove more advantageous for genuinely dependent, lengthy or branching research tasks; this experiment does not establish that advantage. The 16 answers are single trials rather than replicated runs. Completion ratings are manual judgments from final answers, and L03 is reported with a sensitivity interpretation. Latency measurements depend on execution conditions, and token totals count LLM usage rather than all infrastructure costs.

The results motivate a complexity-aware architecture for Stage 10: use a direct agent for straightforward metadata tasks and reserve planning for tasks that genuinely require decomposition, execution, and revision.

### Evaluation artifacts

- `eval/stage09_comparison_results.json` — original raw experiment
- `eval/stage09_comparison_results_scored.json` — manual completion flags added non-destructively
- `eval/stage09_manual_review.csv` — per-answer evidence and reasons
- `eval/stage09_manual_review_summary.json` — summary and rubric
- `notes/stage09_evaluation_summary.md` — detailed analysis

Stage 9-specific safety tests previously passed (three tests). **A complete regression run across Stages 1–9 should be performed before creating the `stage-09` Git tag.**
