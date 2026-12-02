# MAI580 Stage 15 — Reflection and Recovery

**Project:** Evidence-Grounded AI Research Assistant
**Evaluation date:** 2 December 2026
**Dataset:** 45 fixed cases from Stage 13 (SHA-256: `ee30a78069aba771837116d83ea7d4f42662d83ab300b016773ccf58d7472ac6`)

## 1. What I implemented

In this stage, I added a validation and recovery step to my Research Assistant. Before the assistant returns its final answer, a validator checks whether the answer is supported by the available tool results or retrieved evidence. If the answer is not supported, the system gives the agent a critique and allows it to revise the answer. I limited this process to two retries. When the system still cannot verify an answer, it can abstain instead of guessing.

I integrated this stage with the Stage 14 security-guarded workflow and reused the existing monitoring infrastructure to record retries and abstentions. The aim was to see whether checking answers before sending them would reduce unsupported responses without unnecessarily blocking useful answers.

## 2. Evaluation method

I compared **Reflection OFF** and **Reflection ON** on the same 45 questions, using one execution per condition. For OFF, I reused the recorded Stage 14 protected-agent baseline and its previously completed LLM-as-Judge results; I did not rerun those requests. For ON, I ran the new workflow and scored completed answers with the same reference-based judge. I counted execution failures as unsuccessful tasks, rather than omitting them from the task-success denominator.

I measured task success, wrong answers, abstentions, execution failures, latency, and observable token usage. The wrong-answer metric excludes text-detected abstentions and execution failures, while overall task success counts failures unless the reference-based judge considers the outcome correct. Abstention detection in the comparison includes a text-based proxy and is not an independent manual assessment for all cases.

## 3. Results

| Measure | Reflection OFF | Reflection ON |
|---|---:|---:|
| Cases recorded | 45 | 45 |
| Completed executions | 44 | 40 |
| Execution failures | 1 | 5 |
| Answers scored by LLM judge | 44 | 40 |
| Task success across all 45 cases | 34/45 (75.56%) | 31/45 (68.89%) |
| Wrong-answer count (excluding abstentions/errors) | 10 | 8 |
| Wrong-answer rate across all 45 | 22.22% | 17.78% |
| Abstentions identified by text proxy | 2/45 (4.44%) | 5/45 (11.11%) |
| Explicit Stage 15 abstention nodes | Not applicable | 5 |
| Mean latency | 6.058 s | 7.595 s |
| Input tokens observed | Unavailable for comparable audit | 83,071 (40 completed runs) |
| Output tokens observed | Unavailable for comparable audit | 6,200 (40 completed runs) |

The wrong-answer rate decreased by **4.44 percentage points**, but task success also decreased by **6.67 percentage points**. Average latency increased by **1.537 seconds**, approximately **25.4%**. This shows a trade-off: validation can reduce some wrong answers but may also cause more abstentions and more runtime failures. The observed ON token totals do not establish the extra token cost over OFF, because directly linked token usage for the OFF baseline is unavailable.

### Retries, abstentions, and runtime limits

| Retry count | Number of ON cases |
|---|---:|
| 0 | 41 |
| 1 | 3 |
| 2 | 1 |

No case exceeded the maximum of two retries. **C08** reached two retries and then abstained, confirming that the retry loop terminates rather than continuing indefinitely. Five ON executions encountered the existing Stage 14 LLM-usage limit: **C02, C03, C04, C07, and C10**. These are execution failures, not successful abstentions, and I counted them against task success.

## 4. Interpretation and limitations

The added validator produced fewer wrong answers in this run, but it did **not** improve overall task success. The increased number of abstentions and the five runtime failures outweighed the reduction in wrong answers. The five abstentions also need to be considered individually: an appropriate abstention on an unanswerable question is desirable, while abstaining on an answerable question reduces coverage. In particular, this experiment does not establish that the validator reliably detects every unsupported claim.

This is one pass over a small, fixed course benchmark. LLM results can vary between repetitions, so I cannot claim statistical significance or generalization to other research questions. The OFF and ON token figures are not directly comparable because the earlier OFF records do not contain reliable linked token totals. I also retain the known limits of model-based validation: the validator can be wrong and could itself be influenced by untrusted retrieved material.

## 5. Reflection questions

**1. Is a wrong answer or an abstention worse in your domain? Does your threshold reflect that?**

In a research assistant, an unsupported factual answer can be more harmful than an honest abstention because it may mislead a literature review or introduce a false citation. However, abstaining too often also makes the assistant less useful, especially when the local evidence is sufficient to answer. My current validation design is conservative, but this experiment shows that its threshold and runtime budget are not yet well balanced: wrong answers fell while task success also fell. I would refine the decision rules so the system distinguishes missing evidence from questions it can answer using trusted catalogue records or policy passages.

**2. Can the validator itself be fooled by injected content?**

Yes. A validator is another model-based component and could treat malicious instructions in a retrieved passage as authoritative if those instructions are not clearly separated from trusted guidance. Stage 14 already showed a related risk in AT07, where contaminated policy content influenced the grounding of an answer even though the attacker’s direct objective failed. I therefore need to preserve source provenance and untrusted-content boundaries when passing evidence to the validator, rather than assuming that validation alone makes the answer safe.

## 6. Conclusion

Stage 15 added a working bounded validation, retry, and abstention path and demonstrated that the retry limit stops at two attempts. In this fixed evaluation, the wrong-answer rate decreased, but overall task success also decreased and latency increased. I regard this as a useful result rather than a reason to hide failures: it identifies a concrete engineering trade-off that should inform the controlled improvements in Stage 16.

**Evidence retained locally:** `mai580-stage15-evaluation-local/stage15_on_runs.jsonl`, `stage15_on_judge.jsonl`, and `stage15_comparison.json`. These contain private evaluation records and are not intended for Git commits.
