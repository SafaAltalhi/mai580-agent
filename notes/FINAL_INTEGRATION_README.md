# MAI580 — Final Integration Verification (No Rework of Stages 01–16)

This package keeps the pre-existing `eval/summary.py` (Stage 12) unchanged. The Final Integration summary is a separate `eval/final_summary.py`.

This supplement is for the professor's **Final Integration & Demo**. The existing stage tags and stage code are not modified. It provides a Stage 16 demo CLI, an offline trace summary, self-tests, a clean-clone script and a 10-minute demo rehearsal script.

## Step 1 — Put new files in your existing repository

Extract the ZIP into `C:\Users\amil\mai580-agent` while retaining the folders. **It adds, but does not overwrite,** these files:

- `run_final.py`
- `eval/final_summary.py`
- `tests/test_final_summary.py`
- `tests/test_final_runner_preflight.py`
- `tools/verify_clean_clone.ps1`
- `notes/final_demo_script.md`
- `notes/FINAL_INTEGRATION_README.md`

## Step 2 — Verify the exact current stage and local requirements (FREE)

In your existing PowerShell virtual environment:

```powershell
..\mai580-clean-env\Scripts\python.exe run_final.py --check
..\mai580-clean-env\Scripts\python.exe -m pytest tests\ -q
..\mai580-clean-env\Scripts\python.exe -m eval.final_summary
```

`--check` does not call the API, and only reports whether `.env` exists and is ignored by Git; it does **not** print the secret. The summary generator is also free. If no demo traces exist yet, it explicitly reports zero traces rather than claiming success.

If `.env` or `requirements.txt` is missing, do not fabricate them. Reconcile the project's original environment and dependencies before claiming clean-clone readiness.

## Step 3 — Commit the final-integration additions (after tests pass)

```powershell
git add -- run_final.py eval/final_summary.py tests/test_final_summary.py tests/test_final_runner_preflight.py tools/verify_clean_clone.ps1 notes/final_demo_script.md notes/FINAL_INTEGRATION_README.md
git diff --cached --check
git --no-pager diff --cached --stat
git commit -m "Add final integration runner, trace summary, and demo verification"
git push origin main
```

Do not stage `.env`, private run outputs, local checkpoint databases, ZIPs or unrelated untracked files. `stage-16` remains unchanged; this is a new commit after the stage tag.

## Step 4 — True clean-clone test on Windows

Run from the ORIGINAL repo **after the push**, with access to GitHub and package repositories:

```powershell
.\tools\verify_clean_clone.ps1 -CopyEnv
```

This makes a new sibling clone `..\mai580-final-clean-clone`, makes a fresh Python 3.13 virtual environment, installs `requirements.txt`, runs `pip check`, the full pytest suite and `run_final.py --check`, then removes the copied `.env` from the clone. It never invokes an LLM. The sanitized result is written outside Git to `..\mai580-final-demo-local\clean_clone_result.txt`. It will refuse to run if the destination exists, `.env` is not ignored, or required files are absent. If an install or test fails, it reports a genuine incomplete/failed check rather than success.

## Step 5 — Interactive full-pipeline demo (PAID only when explicitly requested)

```powershell
..\mai580-clean-env\Scripts\python.exe run_final.py --execute --user demo-researcher --thread route-1
```

Demonstrate all six items from `notes/final_demo_script.md`. The graph reads `config/active.json` (currently v001 after rollback). This is **the Stage 16 secured, validated and memory-enabled graph**, not the obsolete Stage 10 entrypoint. It uses original Stage 14 authorisation/guards and the Stage 12 trace collector. A mocked note write requires an `interrupt()` and explicit `approve`/`reject` decision.

**Privacy:** the trace lives in `..\mai580-final-demo-local\traces.jsonl` and contains operational metadata, not user requests or model answers. Cloud tracing is disabled. The stage-7 profile store is process-local: use `:thread` to demonstrate shared memory across two threads without restarting the runner. SQLite checkpoints the conversation threads to disk.

**Limitations to say out loud:** complex requests can exhaust the unchanged Stage 14 budget; runtime performance is stochastic; none of the demonstrated local/synthetic results proves real-world production readiness.

## Step 6 — Generate `eval/final_summary.py` output (FREE)

```powershell
..\mai580-clean-env\Scripts\python.exe -m eval.final_summary
Get-Content ..\mai580-final-demo-local\summary.md
```

The generator saves `summary.json` and `summary.md` OUTSIDE Git. It aggregates recorded statuses, complexity routes, tool counts, event counts, latency, observed tokens and estimated LLM costs, improvement statuses and rollback events. It does not imply output quality or count undocumented attacks. The separately preserved Stage 10 four-architecture table, Stage 13 failure analysis and Stage 16 evaluation results are in the final report and demo script.

## Step 7 — Instructor's submission readiness

The professor asks for (a) a reproducible clean clone, (b) passing stage tests, (c) the complete integration pipeline, (d) one trace per run and an offline summary, (e) architecture/evaluation/security/improvement evidence, (f) a **10-minute demo + 5-minute Q&A**, and (g) a **final report within 12 pages**, with AI-tool disclosure and no secrets in Git.

Do not mark the demonstration or clean-clone test as complete until their actual outputs confirm success. The report has already been prepared separately; the demonstration does not require rerunning the costly 405 Stage-13 or 4× Stage-16 candidate evaluations.
