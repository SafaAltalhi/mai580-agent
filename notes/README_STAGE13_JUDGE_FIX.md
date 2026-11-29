# MAI580 Stage 13 — Judge schema & retry fix

**Problem:** Two of nine judge results were recorded as `ValueError`, not as incorrect agent answers. The previous `json_object` mode could produce JSON that violates judge-specific validation rules.

**Changes:**
- Require strict `json_schema` for `gpt-4.1-mini`, including `abstention_correct: null` on ordinary cases and binary 0/1 only on abstention cases.
- Preserve already-scored rows. On retry, replace the old failed row for the same `(case_id, version, repeat)` rather than appending a duplicate that would break later agreement analysis.
- Store safe, validator-only error codes if validation fails, without persisting raw output.
- No agent reruns and no changes to the frozen 45-case test set.

## Install

Extract the ZIP into `C:\Users\amil\mai580-agent` and allow **only `eval/judge_eval.py`** to be replaced. The additional offline test `tests/test_stage13_judge_retry_fix.py` is new. Do **not** replace existing gold, human, or agent-run evidence.

## Validate offline

```powershell
..\mai580-clean-env\Scripts\python.exe -m pytest tests\test_stage_13_grading.py tests\test_stage13_judge_retry_fix.py -q
..\mai580-clean-env\Scripts\python.exe .\eval\judge_eval.py --ids P01 P06 --limit 2 --gold-signoff ..\mai580-stage13-evaluation-local\stage13_gold_signoff_ee30a78069ab.csv
```

The dry-run should show two pending entries, with no API calls.

## Rerun only failed judge cases

```powershell
..\mai580-clean-env\Scripts\python.exe .\eval\judge_eval.py --execute --ids P01 P06 --limit 2 --gold-signoff ..\mai580-stage13-evaluation-local\stage13_gold_signoff_ee30a78069ab.csv
```

Two billable judge API calls are expected, not nine; all 7 already-scored rows are preserved.

## Verify

```powershell
$path = "..\mai580-stage13-evaluation-local\stage13_judge_final_ee30a78069ab.jsonl"
$rows = @(Get-Content $path | ConvertFrom-Json)
"Rows: $($rows.Count)"
"Scored: $(@($rows | Where-Object { $_.judge_status -eq 'scored' }).Count)"
"Errors: $(@($rows | Where-Object { $_.judge_status -eq 'error' }).Count)"
$rows | Where-Object { $_.judge_status -eq 'error' } | Select-Object case_id,version,error_type,error_detail
```

Expected if the reruns succeed: 9 rows, 9 scored, zero errors. Do not put this JSONL or the approval CSV in Git.
