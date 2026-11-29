# MAI580 — Stage 13 Evaluation Harness (pilot-ready)

This starter is adapted for the **AI Research Assistant**, not the tutorial's Academic Advisor example.

## Included files

- `eval/run_eval.py` — version-isolated runner with an offline preflight, a no-cost dry run, protected local outputs and preliminary trajectory observations.
- `tests/test_stage_13_eval_harness.py` — offline tests. These do **not** invoke OpenAI.
- `notes/stage13_evaluation_harness_README.md` — this document.

Use the existing `eval/testset.jsonl` (45 test cases). Do not overwrite your source-grounded candidate or old draft. The testset is **not** yet a signed-off gold standard: 10 conceptual references require manual review and 35 corpus-grounded answers await final human approval.

## Environment assumptions

From `C:\Users\amil\mai580-agent`:

- Stage-03 worktree: `..\mai580-stage03` (tag `stage-03`).
- Stage-05 worktree: `..\mai580-stage05` (tag `stage-05`).
- Stage-10 worktree: `..\mai580-stage10` (tag `stage-10`).
- Historical venvs: `..\mai580-eval-0305-env` (03 & 05), `..\mai580-eval-10-env` (10).
- The main `.env` carries the local OpenAI key, but the runner never prints it. LangSmith tracing is disabled inside historical worker processes by default.

## Step 1 — Offline check (no API charges)

```powershell
..\mai580-clean-env\Scripts\python.exe -m pytest .\tests\test_stage_13_eval_harness.py -q
..\mai580-clean-env\Scripts\python.exe .\eval\run_eval.py --preflight
..\mai580-clean-env\Scripts\python.exe .\eval\run_eval.py --dry-run --all --repeats 3
```

Expect **45 cases**, **5 abstentions**, **three versions**, and **405 planned agent runs**. `--preflight` should report `ready=True` for all historical worktrees. None of these commands call a model.

## Step 2 — Small pilot (will use OpenAI API)

**Only after Step 1 succeeds and you want a live pilot**, run:

```powershell
..\mai580-clean-env\Scripts\python.exe .\eval\run_eval.py --execute --limit 1 --repeats 1
```

This invokes a single prompt once on each of the **three versions** (three paid agent executions). It does **not** run an LLM judge. Inspect statuses and outputs before spending more.

Outputs are created **outside Git** by default, in `C:\Users\amil\mai580-stage13-evaluation-local\`, under a filename containing the frozen testset SHA256 prefix. Answers, tool inputs and execution data are intentionally *local only*. Do not upload the run log to GitHub.

## Important interpretation rules

- Stage-03 uses **intent routing** (e.g. `answer_ai_concept`), Stage-05 uses a **ReAct tool loop**, and Stage-10 uses **simple / predictable / complex**. Raw route accuracy is only computed on Stage-10 cases having an explicit expected-route label; this is preliminary until manual route review.
- `target_tools` are advisory and version-aware. Some Stage-10 workflow nodes retrieve data directly, without a visible `ToolNode`. The script records both model-proposed and actually executed tool calls without auto-grading final tool accuracy.
- A valid argument *shape* (`get_paper(identifier=...)`) is not proof the argument chooses the correct paper. Semantic argument validity requires a source-backed rubric.
- The runner **does not score correctness or groundedness**. The reference answers must be human-approved, then a separate LLM judge should score each answer against the same frozen rubric, and **20 cases** must be graded manually to measure judge agreement.
- The final assignment also requires 3 repeats for each version, failures categorized and the largest failure class fixed, followed by re-evaluation. No claim of completing those tasks is made by this starter.
- Any model-dependent execution uses paid external API calls. To avoid surprise usage, the script defaults to offline mode and requires `--execute` to run agents, plus `--confirm-full` for more than 9 planned calls.
- Keep the historical worktrees untouched and do not `pip install` new packages into them. Preserve snapshots, code versions and dataset SHA for reproducibility.

## After a successful pilot

We will build the reference-based judge and the 20-case human grading sheet. Then we can perform repeat comparisons and failure analysis once the gold set has been approved.
