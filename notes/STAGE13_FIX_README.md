# MAI580 Stage 13 — Controlled remediation of missing information

This patch tests the root cause diagnosed from **E39, C09, E33**: the Stage-10 predictable `catalogue_lookup` workflow retrieves correct metadata but returns raw JSON without satisfying synthesis, ordering, or year-gap requests.

**Safety & evaluation validity:** `mai580-stage10` stays unchanged. A new isolated worktree (`mai580-stage10-fix`) starts from the frozen `stage-10` tag. All private evaluation logs and answers remain **outside the Git repository**. Existing baselines (`405/405` runs and judge scores, dataset SHA256 `ee30a78069ab...`) remain intact.

## Install

Extract the ZIP **into the main `C:\Users\amil\mai580-agent` project**, preserving folders. Do not overwrite existing `eval/run_eval.py` or historical worktrees.

## Prepare isolated experimental fix (offline)

```powershell
..\mai580-clean-env\Scripts\python.exe -m pytest tests\test_stage13_catalogue_fix.py -q
..\mai580-clean-env\Scripts\python.exe .\stage13_prepare_fix.py
..\mai580-clean-env\Scripts\python.exe -m py_compile .\eval\run_eval_stage10_fix.py ..\mai580-stage10-fix\app\catalogue_workflow.py ..\mai580-stage10-fix\app\stage13_catalogue_answer.py
```

If a pre-existing directory exists or the code differs from the known Stage-10 anchor, the prepare script stops instead of overwriting code. Report the error; do not force the patch.

## Dry run (no API calls)

```powershell
..\mai580-clean-env\Scripts\python.exe .\eval\run_eval_stage10_fix.py --dry-run --versions stage-10-fix --ids E39 C09 E33 --repeats 3 --output ..\mai580-stage13-fix-local
```

## Targeted repaired-agent evaluation (9 paid agent runs)

```powershell
..\mai580-clean-env\Scripts\python.exe .\eval\run_eval_stage10_fix.py --execute --versions stage-10-fix --ids E39 C09 E33 --repeats 3 --output ..\mai580-stage13-fix-local
```

## Score only these nine repaired answers (9 paid judge calls)

```powershell
..\mai580-clean-env\Scripts\python.exe .\eval\judge_eval.py --execute --runs ..\mai580-stage13-fix-local\stage13_runs_ee30a78069ab.jsonl --output ..\mai580-stage13-fix-local\stage13_judge_fix_ee30a78069ab.jsonl --ids E39 C09 E33 --limit 9 --gold-signoff ..\mai580-stage13-evaluation-local\stage13_gold_signoff_ee30a78069ab_reviewed.csv
```

## Compare before/after (offline)

```powershell
..\mai580-clean-env\Scripts\python.exe .\eval\compare_stage13_fix.py
```

Only if the fix improves correctness and does not regress other behavior should it be presented as a validated improvement. Since these cases were chosen based on known failures, the report must disclose the selected-case nature of the comparison. For an unbiased regression check, score previously passing cases as a separate holdout; re-run tests after any change.

## Limitations

* The output formatter is intentionally narrow: it addresses ordering by arXiv ID, year-gap reporting, and a conservative catalogue-only contribution summary. It does not hallucinate details absent from the catalogue.
* This is a **controlled Stage-10 experimental variant**, not a silent replacement of Stage 10 results. It is not yet merged into `main`.
* The fix may improve outcomes without changing Stage-10's original routing choices; measure routing and tool accuracy separately.
* The default local evaluation exports may contain answers and tool arguments: do not commit them.
