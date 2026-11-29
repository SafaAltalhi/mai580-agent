# MAI580 — Stage 13: Evaluation Report

- **Use case:** Evidence-grounded AI Research Assistant
- **Evaluation date:** 29 November 2026
- **Dataset:** 45 fixed cases (including 5 abstention cases)
- **Dataset SHA-256:** `ee30a78069aba771837116d83ea7d4f42662d83ab300b016773ccf58d7472ac6`
**Status:** Full baseline comparison and targeted-fix re-evaluation completed; final repository regression check and Git tag pending.

## 1. Evaluation design

Three preserved historical architectures were evaluated using the same dataset:

| Version | Architecture | Historical Git commit |
|---|---|---|
| Stage 03 | Intent classifier + specialized response nodes | `937097a` |
| Stage 05 | ReAct agent with research tools | `8ba7c57` |
| Stage 10 | Hybrid simple/workflow/planning router | `91fe1d6` (Stage-10 tag target reported in worktree) |

The fixed 45-case set was run **three times per version**: 45 × 3 × 3 = **405 agent executions**. All 405 run records and their 405 corresponding LLM-as-Judge results were reported as present. The gold-reference sign-off shows **45/45 approved**, against the supplied simulated policy documents and local 15-paper catalogue (general-concept definitions required human review). These scores measure answer correctness under the frozen test set; successful execution alone is not correctness.

## 2. Full baseline comparison

| Measure | Stage 03 | Stage 05 | Stage 10 |
|---|---:|---:|---:|
| Agent runs | 135 | 135 | 135 |
| Completed / judged | 135 / 135 | 135 / 135 | 135 / 135 |
| Mean LLM-judge outcome correctness | 38.52% | 85.93% | 74.08% |
| Mean correctness standard deviation across 3 repeats | 3.39 percentage points | 1.29 pp | 2.57 pp |
| Mean execution latency | 4.998 s | 4.492 s | 7.014 s |
| Execution latency standard deviation | 2.573 s | 1.434 s | 5.845 s |

The repeat-level correctness values were: Stage 03 = 37.78%, 35.56%, 42.22%; Stage 05 = 84.44%, 86.67%, 86.67%; Stage 10 = 71.11%, 75.56%, 75.56%. Stage 05 performed best on this particular fixed dataset. This does **not** establish superiority on external research tasks or capabilities that earlier versions did not have.

### Human grading and judge agreement

Twenty distinct cases, each with an answer from all three versions, produced **60 paired human–judge decisions**. Agreement was **95.00% (57/60)** and Cohen's **κ = 0.8968**. The three discrepancies were A41 / Stage 10, A43 / Stage 03 and A43 / Stage 10, each at repeat 1 (human = 0, judge = 1). The record shows a stricter human interpretation of completeness/abstention in these cases. Human judgments were preserved, not adjusted to match the judge. The agreement statistic is specific to the selected 20 cases and the binary outcome rubric.

## 3. Failure analysis

The baseline judge identified the following error categories (counts are **failed runs**, not unique questions):

| Failure category | Stage 03 | Stage 05 | Stage 10 | Total |
|---|---:|---:|---:|---:|
| Missing information | 43 | 15 | 18 | **76** |
| Factual error | 28 | 1 | 3 | 32 |
| Inappropriate abstention | 12 | 1 | 14 | 27 |
| Unsupported claim | 0 | 2 | 0 | 2 |

The largest category was **missing information**. In Stage 10, cases **E39**, **C09**, and **E33** each failed 3/3 repeats in that category. Examination of their outputs showed successful catalogue lookup but insufficient post-processing:

- **E39:** Returned ReAct metadata but did not explain its contribution within the evidence limits of the catalogue.
- **C09:** Returned metadata for three 2023 papers but omitted the requested ascending arXiv-ID ordering and shared-year conclusion.
- **E33:** Returned LoRA (2021) and QLoRA (2023) metadata but omitted an explicit **2-year gap**.

## 4. Controlled improvement experiment

A conservative, metadata-only catalogue response formatter was added to an **isolated Stage-10-fix worktree**, preserving the original Stage 10 baseline and the main project. The formatter completes supported ordering, year-gap and contribution requests from retrieved catalogue metadata without inventing full-text research claims.

**Targeted re-test (3 cases × 3 repeats):**

| Case | Baseline correct | Fixed correct |
|---|---:|---:|
| E39 | 0/3 | 3/3 |
| C09 | 0/3 | 3/3 |
| E33 | 0/3 | 3/3 |
| **Total** | **0/9** | **9/9** |

To check for side effects, the full set of 45 questions was re-run **three times** on the fixed Stage 10 worktree, producing **135 agent runs and 135 LLM-judge scores**.

| Metric | Historical Stage 10 | Stage-10-fix |
|---|---:|---:|
| Correct runs | 100/135 | 111/135 |
| Correctness | **74.07%** | **82.22%** |
| Absolute change | — | **+8.15 percentage points** |
| Previously wrong → correct | — | 12 runs |
| Previously correct → wrong | — | **1 run** |
| Net improvement | — | **+11 correctly scored runs** |

### Observed regression: C03, repeat 2

One comparison item deteriorated: **C03**, which asks for metadata on ReAct, Chain-of-Thought Prompting and Self-Consistency, plus an exhaustive list of **all four** papers in the local catalogue from 2022 (including **FlashAttention**).

- **Baseline:** repeat 1 incorrect (incomplete year listing); repeats 2 and 3 correct (**2/3**).
- **Stage-10-fix:** repeats 1 and 2 incorrect (missing complete year listing / FlashAttention); repeat 3 correct (**1/3**).
- **Interpretation:** The fixed formatter's explicit transformations handle ordering, year gaps and contribution descriptions; this C03 full-year catalogue listing does not match those specific rules and may pass through unchanged. The data show a **real one-run score regression**, but do **not** establish that the new formatter causally caused it: nondeterministic agent behavior or changed tool routing are also possible. Do not claim "zero regressions" or "no other cases broken."

**Conclusion:** The controlled change improved aggregate correctness and fully repaired the three selected failures, while **one measurable regression remains**. This satisfies a transparent before/after analysis but **does not meet a strict zero-regression criterion**. Any claim of no negative side effects would require further controls or remediation of C03.

## 5. Agent behavior, retrieval and measurement limitations

- Stage 10's observed preliminary route accuracy was **96.67% of 90 route-scored executions** in the recorded summaries; this is **not a final audited trajectory/tool-argument accuracy**. Stage 03 and Stage 05 have different routing architectures and should not be assigned Stage-10-specific route labels.
- Catalogue metadata alone does not justify claims about detailed paper methods, experimental gains or live citation counts. Simulated research policies are task-specific evidence, not real institutional rules.
- Tool-counting is not equivalent to tool correctness. A deterministic workflow can retrieve source data without an explicit `ToolNode` call; some tests have no uniquely required tool sequence.
- The 45 cases were authored for the project; results should not be generalized beyond the fixed local corpus and these versions. LLM-as-Judge can have systematic rubric biases, although the 20-case human comparison gives a useful agreement check.
- The before/after comparison uses separate stochastic model calls. Repeat pairing by question and repeat index is useful for bookkeeping, not a matched-seed causal guarantee.

## 6. Reproducibility and privacy

The original evaluation ran the historical Git worktrees at fixed commits. The evaluation dataset checksum is recorded above. The isolated fix is recreated from the Stage-10 tag using `stage13_prepare_fix.py` and `eval/stage13_catalogue_answer.py`, then run with `eval/run_eval_stage10_fix.py`.

Keep **agent answers, judge outputs, gold-review sign-off and human-review CSVs** in the external local evaluation directory; do **not** commit them or API secrets. Committable artifacts include the evaluation scripts, test set, source manifest, offline tests, fix-recreation script, sanitized aggregate metrics/report and documented environment requirements.

**Release gate remaining:** run the complete local regression suite and Git secret/ignore checks, commit only reviewed source/test/report files, push, then create and push annotated `stage-13` tag. Preserve the known C03 regression as an explicit limitation in the final milestone evidence.
