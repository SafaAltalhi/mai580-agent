# Stage 10 — Four-Architecture Evaluation (Final)

**Project:** MAI580 AI Research Assistant\
**Sample:** 30 fixed requests (10 simple, 10 predictable, 10 complex) × four architectures = **120 saved model outputs**.\
**Scoring:** Strict binary task-success rubric: a response passes only when all applicable question-specific success criteria are satisfied. `FINISHED` means execution terminated normally, **not** that the task succeeded.\
**Source:** `eval/stage10_model_comparison.json` (original, unchanged) and `eval/stage10_manual_review_completed.csv` (full 120-entry audit).

## Headline results

| Metric | Direct LLM | Workflow Only | Agent Only | Hybrid |
|---|---:|---:|---:|---:|
| Task success | 10/30 (33.3%) | 10/30 (33.3%) | 25/30 (83.3%) | 27/30 (90.0%) |
| Simple successes | 10/10 | 0/10 | 10/10 | 10/10 |
| Predictable successes | 0/10 | 10/10 | 5/10 | 10/10 |
| Complex successes | 0/10 | 0/10 | 10/10 | 7/10 |
| Total LLM tokens | 7,949 | 4,088 | 39,381 | 65,560 |
| Total latency | 49.05 s | 8.03 s | 63.29 s | 165.08 s |
| Estimated LLM cost (total) | $0.009172 | $0.002178 | $0.021344 | $0.035237 |
| LLM cost per successful request | $0.000917 | $0.000218 | $0.000854 | $0.001305 |

![Reliability versus estimated per-request LLM cost](stage10_reliability_vs_cost.png)

### Interpretation

The **Hybrid** achieved the highest absolute task-completion rate (**27/30, 90.0%**), compared with **25/30 (83.3%)** for Agent Only. However, it used **65,560** LLM tokens (vs **39,381**) and incurred approximately **$0.035237** estimated LLM cost (vs **$0.021344**); the improvement is 2 additional successful requests at substantially greater cost. The Hybrid's estimated **$0.001305 cost per successful request** exceeds Agent Only's **$0.000854**. Therefore **Agent Only offers a stronger reliability/cost trade-off among the two broadly capable architectures**, while Hybrid produces the greatest success rate in this benchmark.

**Workflow Only** has the smallest estimated total LLM cost (**$0.002178**) and the lowest literal cost per success (**$0.000218**) but completes only **10/30 tasks**, all in the predictable category. Its zero-token unsupported responses for simple requests and bare catalogue metadata for complex tasks must not be interpreted as successful answers. Direct LLM completes the 10 simple tasks but cannot reliably answer local-catalogue/policy-specific questions without access to the experimental sources.

## Failure modes and case studies

- **C03 — expensive incomplete plan:** The Hybrid spent **41.754 s** and **6,599 LLM tokens**, but did not list the four 2022 catalogue papers or identify FlashAttention. The ReAct Agent answered all requirements in **3.779 s** with **2,615 tokens**.
- **C08 — synthesis error after tool use:** The Hybrid listed the four 2022 papers but attributed ReAct to **Yao Fu**, rather than the catalogue's **Shunyu Yao**. ReAct provided the full authors accurately.
- **C09 — misrouting:** The Hybrid selected `predictable/catalogue` for a task requiring an ordered arXiv-ID comparison and a shared-year conclusion. It returned three unsorted JSON records and no explicit conclusion. ReAct completed both requirements.
- **P03 — evidence-free fabrication:** Direct LLM invented a **seven-year** data-retention period; the simulated policy specifies **five years after the final report**, subject to stronger requirements. Policy RAG and the Hybrid provided the correct grounded answer and named source.
- **P01–P05 — citations matter:** Agent Only retrieved the policy rules and generally gave the right substantive answers but omitted the required source file citation on all five policy tasks. Under the benchmark's explicit citation requirement, these five are scored as failures.

## What this experiment does *not* establish

The 30-question set is a small, deliberately balanced instructional benchmark with only one saved output per architecture and prompt. The complex tasks primarily test local-catalogue metadata, sorting and basic calculations, not broad open-ended research. The synthetic policy corpus is not an actual institutional rulebook. Scores reflect the available local reference entries and the stated rubric, not external verification of full papers. Costs are **estimates for LLM token usage**, excluding embedding calls, vector-index warm-up, infrastructure and any provider-specific discounts. Latencies are single-run observations and the workflows differ in architecture/functionality; therefore the comparisons should not be generalized as definitive performance rankings.

## Bottom line

The results support choosing the *lowest-cost capable* architecture **rather than planning indiscriminately**. In this particular benchmark, the ReAct Agent is a compelling general-purpose baseline; the Hybrid improves raw success slightly but its planner and classifier overhead reduce cost efficiency. A future hybrid could use direct LLM for simple concepts, fixed RAG/catalogue lookup for predictable questions, and ReAct for most multi-paper catalogue tasks, reserving planning for genuinely dependent tasks. This revised routing policy is a proposal **not evaluated** in the reported 120 runs.

## Review audit

- `eval/stage10_manual_review_completed.csv` — detailed 120-answer table, including criteria, answers, decisions and notes.
- `eval/stage10_manual_review_completed.json` — structured audit.
- `eval/stage10_model_comparison_scored.json` — scored copy of the original experiment output (the original remains unchanged).
- `eval/stage10_review_summary.json` — derived metrics and case-study descriptions.
- `notes/stage10_reliability_vs_cost.png` — the required comparison visualization.
