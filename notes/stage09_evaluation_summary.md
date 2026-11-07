# MAI580 — Stage 9 Manual Completion Evaluation

## Scope and scoring

This report reviews the 16 saved final answers from **eight long, multi-part research requests**, comparing **Stage 5 ReAct** with **Stage 9 Planning**. A request scores **Complete** only when its final answer contains every requested element accurately, including all catalogue entries, authors, years, keywords where asked, ordering, and arithmetic. A graph ending with `FINISHED` is **not** itself evidence of task completion.

The review uses `stage09_comparison_results.json`. The L08 Planning executor trace contains **four** catalogue papers from 2022, including **FlashAttention**; that evidence is used when evaluating L03 and L08. The original raw file is left unchanged; the scored JSON is a separate copy.

## Results

| Metric | Stage 5 ReAct | Stage 9 Planning |
|---|---:|---:|
| Evaluated requests | 8 | 8 |
| Fully complete (strict rubric) | **8/8 (100%)** | **6/8 (75%)** |
| Requests ending without an exception | 8/8 | 8/8 |
| Executed tool calls | **27** | **19** |
| Input LLM tokens | 13,995 | 32,717 |
| Total LLM tokens | **16,031** | **37,666** |
| Total latency | **31.11 s** | **73.28 s** |
| Mean latency/request | **3.89 s** | **9.16 s** |

Planning executed **8 fewer tool calls (29.6% fewer)** but consumed **21,635 extra LLM tokens (135.0% more; 2.35×)** and required **42.17 additional seconds (135.6% more; 2.36×)**. These figures are for the saved runs and do not establish statistical significance.

## Per-request completion

| Request | ReAct | Planning | Observation |
|---|---|---|---|
| L01 | Complete | Complete | Both complete. |
| L02 | Complete | Complete | Both complete. |
| L03 | Complete | Incomplete | Planning says 3 in 2022; catalogue-wide total is 4. |
| L04 | Complete | Complete | Both complete. |
| L05 | Complete | Complete | Both complete. |
| L06 | Complete | Complete | Both complete. |
| L07 | Complete | Complete | Both complete. |
| L08 | Complete | Incomplete | Planning omits FlashAttention and shortens authors to surnames. |

## Key errors and evidence

**L03 — catalogue-wide year count (Planning incomplete under the strict reading).** The question asks for the first authors and years of three papers and then asks how many papers were published in their common year. The three named papers are from 2022, but the **local catalogue contains four papers from 2022**. ReAct gave the catalogue-wide figure **4**; Planning answered **3 among the three named papers**. The final answer is therefore incomplete for a catalogue-wide count. **Ambiguity:** If the grader interprets the count as covering only the *three named papers*, Planning L03 is complete, and the Planning completion score becomes **7/8 (87.5%)**. Record this sensitivity rather than concealing the ambiguity.

**L08 — missing catalogue entry (Planning incomplete on either reading).** The question explicitly requests *all* 2022 catalogue papers. The Planning executor step retrieved four titles, including *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness* (arXiv:2205.14135), but the **final answer omitted FlashAttention** and listed only the three specifically named papers. It also abbreviated the requested first authors to surnames. ReAct included all four titles and full first-author names for the three named works. This is a clear instance of **information loss during replanning/final synthesis**, not a failure to retrieve.

**Where Planning was worse than ReAct:** L08 provides the clearest quality difference: Planning performed **1 tool call vs ReAct's 4**, yet returned an **incomplete final answer**, while also using **2,527 vs 1,788 tokens** and **5.73 vs 3.16 seconds**. It shows that fewer tool calls do not guarantee a better or cheaper result.

**L05 and L06 show overhead without quality gain.** Both approaches completed the requests with **two tool calls each**. Planning used more tokens and latency because the planning and replanning model calls added overhead.

## Interpretation

On these **short, well-scoped, metadata-only tasks**, the additional Planner and Replanner overhead did not yield higher answer completeness. ReAct handled the requests directly with fewer LLM tokens and less time, despite making more tool calls. Planning's benefit may emerge in longer tasks with dependencies, branching, and iterative evidence gathering, but this dataset does not establish that advantage. Do not generalize these eight controlled requests to all research workflows.

## Methodological limitations

- The completion scores are manual judgments from **saved final answers**, not a blind multi-rater evaluation.
- L03 has a genuine interpretation ambiguity; both strict and lenient scores are reported.
- Each request/approach appears once; LLM variability and network latency were not averaged over replicates.
- Author/year metadata and the four-entry 2022 catalogue list were checked against the saved experimental evidence. No independent audit of every underlying catalogue record was performed here.
- Tool-call counts refer to executed research tools; total LLM tokens include additional Planner/Replanner model calls and exclude embedding costs (if any).
- `FINISHED` measures termination without a graph exception, not semantic completeness.

## Suggested engineering improvements

1. Add an explicit **requirement checklist** and verify that all requested subparts appear in the final answer before `done=True`.
2. Preserve **all retrieved structured facts** between executor and replanner, rather than relying only on free-text summaries.
3. Use a **hybrid router**: prefer direct ReAct for simple catalogue requests; reserve planning for long, dependent tasks (Stage 10).
4. Add regression tests for both the **four-paper catalogue count** and **complete 2022 listing**.

## Files

- `eval/stage09_comparison_results.json` — original experiment (already in the user's repository; not modified by this package)
- `eval/stage09_comparison_results_scored.json` — original 16 records plus manual completion labels and reasons
- `eval/stage09_manual_review.csv` — 16-row review sheet
- `eval/stage09_manual_review_summary.json` — summary metrics and ambiguity note
- `notes/stage09_evaluation_summary.md` — this report
