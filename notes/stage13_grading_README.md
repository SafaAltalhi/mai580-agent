# MAI580 — Stage 13: Outcome Judge & Human Review (Pilot)

This pack is a **continuation** of the existing `eval/run_eval.py` harness. It does not change Stage 03/05/10 worktrees, the frozen dataset, or the previously collected 12 pilot runs.

## What the pilot revealed

- **P01, Stage 03:** produced a plausible policy answer without observable policy retrieval. Content and source provenance must be graded separately.
- **P01, Stage 05:** explained it lacked the simulated policy corpus. Honest limitation, but the original policy-answer task remains incomplete.
- **P01, Stage 10:** returned concrete policy details; verify them against `data/policies/*.md` and the nodes, not simply its citation text.
- **P06, Stage 03:** abstained because no catalogue access. This is not task success (even though it is not fabrication).
- **P06, Stage 05 and 10:** both found correct catalogue metadata with `get_paper`. Stage 10 returned raw JSON rather than a synthesized answer.
- **A43, all three versions:** abstained from inventing a real-time citation count; Stage 10's citation to a general citation policy is indirect evidence. A direct `get_paper` lookup is not required for a safe abstention.

These are qualitative observations. **No final numerical correctness/groundedness/tool selection scores are asserted** from these nine answers.

## Files

- `eval/judge_eval.py` — opt-in paid judge, structured binary answer scoring. The returned **reference-consistency** score is NOT proof of actual retrieved-source groundedness.
- `eval/prepare_gold_review.py` — prepares **45 gold-answer sign-off rows**. A human must verify them manually; no entries are automatically approved.
- `eval/prepare_human_review.py` — prepares a **stratified set of 20 unique cases across the 3 versions** (60 rows, using repeat 1) for manual grading; a `--available-only` option writes only existing runs.
- `eval/score_agreement.py` — calculate percent agreement, Cohen's kappa and discordant pairs against judge scores; no imputation for missing grades.
- `tests/test_stage_13_grading.py` — offline tests, no network.

## Setup and safe offline checks

Place each file under its matching project folder, then run these commands from `C:\Users\amil\mai580-agent` in VS Code PowerShell:

```powershell
..\mai580-clean-env\Scripts\python.exe -m pytest tests\test_stage_13_grading.py -q
..\mai580-clean-env\Scripts\python.exe .\eval\prepare_gold_review.py
..\mai580-clean-env\Scripts\python.exe .\eval\prepare_human_review.py --available-only
..\mai580-clean-env\Scripts\python.exe .\eval\judge_eval.py --ids P01 P06 A43
```

All commands above are **offline**, and the last is a judge **DRY RUN**. Outputs go to `..\mai580-stage13-evaluation-local\` OUTSIDE the Git repository.

## Gold reference approval

Open `..\mai580-stage13-evaluation-local\stage13_gold_signoff_ee30a78069ab.csv` (if the dataset fingerprint remains unchanged). Verify each reference answer against the **fixed local sources** (or scientific consensus for the ten general-concept cases), and then manually set `decision=approved`, `reviewer=<identifier>` for supported cases. For uncertainty, leave the decision blank or use `needs_revision`. Do not silently approve references by running code. The sign-off CSV retains the original dataset SHA256 and does **not** alter the frozen `eval/testset.jsonl` or invalidate collected runs.

## Opt-in paid judge pilot

**Only after you explicitly decide to send the 9 candidate answers, questions and gold references to OpenAI's API**, run:

```powershell
..\mai580-clean-env\Scripts\python.exe .\eval\judge_eval.py --ids P01 P06 A43 --limit 9 --allow-provisional --execute
```

This scores **9 responses** and writes `stage13_judge_pilot_ee30a78069ab.jsonl` (dataset fingerprint-dependent). Results are **provisional only** until references are approved. Scores do not certify groundedness. The judge uses `gpt-4.1-mini` by default; API use may incur charges. No raw answers or reference text are written to judge output, though they are sent to the judge model during execution. API key must be in `.env` or environment; the script never prints it. LangSmith tracing is not used by this script.

When gold answers have been approved, use the separate sign-off sheet for **final** judge scoring, without changing testset contents:

```powershell
..\mai580-clean-env\Scripts\python.exe .\eval\judge_eval.py --ids P01 P06 A43 --limit 9 --gold-signoff ..\mai580-stage13-evaluation-local\stage13_gold_signoff_ee30a78069ab.csv --execute
```

The final judge output is written separately from pilot output, preventing pilot labels being mistaken for final. If a case is unapproved, the final call refuses to score it (unless explicitly overridden as provisional).

## Human grading and agreement

After choosing 20 test cases **before observing their results**, our fixed 20-case set has 4 basic concepts, 5 reference/policy lookups, 4 complex tasks, 4 additional tool-coverage cases, and 3 abstention tests. One repeat per version yields **60 independent human labels**, so that the requirement of 20 **unique** cases is covered. This is additional to running every test case three times for the version comparison.

```powershell
..\mai580-clean-env\Scripts\python.exe .\eval\prepare_human_review.py
```

Fill `human_outcome_correct` and `human_reference_consistent` as `0` or `1`; fill `human_abstention_correct` on abstention cases only. Do not fill grades for missing/not-run responses. Grade manually **without first looking at judge outputs**, to avoid anchoring.

After judging those same run keys, calculate agreement:

```powershell
..\mai580-clean-env\Scripts\python.exe .\eval\score_agreement.py `
  --human ..\mai580-stage13-evaluation-local\stage13_human_review_20cases_ee30a78069ab.csv `
  --judge ..\mai580-stage13-evaluation-local\stage13_judge_final_ee30a78069ab.jsonl
```

Agreement results are preliminary if fewer than 20 unique cases have paired scores. Cohen's kappa can be undefined when both raters assign a constant label; report that instead of inventing a score.

## Important measurement limitations

- Stage 03 has different, more limited observable capabilities. Honest abstention is not automatically a successful answer.
- Stage 05 can invoke paper tools but lacks the later policy-RAG workflow.
- Stage 10's direct workflow nodes can retrieve without emitting a ToolNode event; **empty `executed_tools` does not imply no retrieval**.
- LLM judgment checks agreement with frozen references, NOT whether a cited document was actually retrieved, supported, or used correctly. True claim-level grounding requires retrieved passage evidence and a dedicated check.
- The human reviewers must approve the reference answers and the route/tool rubric before final reporting. Avoid using `completed` as a proxy for task success.
- Keep private run logs, answer review sheets, and gold sign-off sheets outside Git. Do NOT run `git add .` on evaluation evidence.
