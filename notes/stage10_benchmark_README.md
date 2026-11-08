# MAI580 Stage 10 — Benchmark Manifest

File: `stage10_benchmark_30.json`

Contains exactly 30 fixed evaluation requests: 10 simple AI concepts, 10 predictable lookups (5 synthetic research-policy questions and 5 paper metadata lookups), and 10 complex multi-paper catalogue tasks. Each request contains a **manual success rubric**, not a pre-scored result. Sources: the Stage 8 synthetic policy corpus and the local 15-paper catalogue previously used in the MAI580 project.

Place the JSON under `eval/` in the Windows project. Do **not** add this README unless useful.

## Experimental safeguards

- Run all 30 prompts using the same text under four variants: `direct_llm`, `workflow_only`, `agent_only`, `hybrid`.
- No initial conversation history from previous cases. If using a shared store, use a separate per-case user_id and unique thread_id.
- For each evaluation record outcome, answer, model/input/output tokens, time, selected path, tool calls, and errors. Mark completion only after checking the full rubric.
- Baselines should share the same underlying model. Workflow-only baseline uses the same predictable policy+catalogue workflow; it will not solve all multi-step requests.
- Record embedding costs separately. Do not convert tokens into USD without verified contemporaneous model prices.
- General-concept answers do not require filename citations; policy questions are based on synthetic course documents; catalogue questions require accurate metadata.
- C03 and C08 explicitly ask for **all four** 2022 catalogue entries, avoiding Stage 9 benchmark ambiguity.
- Results are limited by a small constructed dataset and the simplicity of the deterministic catalogue workflow.
