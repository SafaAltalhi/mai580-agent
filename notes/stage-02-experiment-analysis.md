# Stage 02 — Sequential Workflow: Experiment and Analysis

**Course:** MAI580 — Agentic Artificial Intelligence (Fall 2026)  
**Project:** AI Research Assistant (Use Case B)  
**Stage:** 02 — A Sequential Workflow  
**Status:** Comparison completed; manual quality scoring provisional, for student review.

## 1. Objective and architectures

Compare whether a fixed three-step sequence yields responses that justify extra model calls compared with the Stage 1 baseline.

- **Stage 1 — Single LLM:** `START → model → END` (1 model invocation).
- **Stage 2 — Sequential workflow:** `START → analyze → generate → review → END` (3 model invocations).
- Both process the *same* 10 prompts from `eval/stage02_questions.json`.
- `analysis` and `draft` are intermediate state fields, while `review` appends the final AI message.

## 2. Methods

- Source: `eval/stage02_results.json`, containing 20 answer records (10 questions × 2 architectures).
- The initial Q01 comparison was reused from `stage02_probe.json`; Q02–Q10 were obtained in the subsequent batch.
- **Latency:** wall-clock seconds around `graph.invoke()`, recorded per request.
- **Tokens:** callback-reported total input + output tokens summed across model calls, recorded per request.
- **Quality:** independent *provisional* manual evaluation of saved responses on a 1–5 ordinal scale; no automated gold-answer benchmark.
- One observation per question/architecture. No statistical significance test or USD API cost claim is justified.
- Neither architecture retrieved research documents, so source attribution and citation-support verification were not tested.

### Quality rating rubric (manual and provisional)

| Score | Criteria |
|---:|---|
| 5 | Correct, directly responsive, appropriately complete for the task, and no material unsupported assertion identified. |
| 4 | Core answer correct, with a minor omission, overgeneralization, or imprecise detail. |
| 3 | Core ideas partially correct but includes a consequential unsupported assertion or important omission. |
| 2 | Several material errors or major missing content. |
| 1 | Does not answer the question or is substantially incorrect. |

## 3. Quantitative summary

| Metric | Stage 1 — Single LLM | Stage 2 — Workflow |
|---|---:|---:|
| Questions / responses | 10 | 10 |
| Model invocations per question | 1 | 3 |
| Total tokens | 5,247 | 16,777 |
| Mean total tokens / question | 524.7 | 1,677.7 |
| Median total tokens / question | 591.5 | 1,598.5 |
| Total measured latency | 53.68 s | 100.51 s |
| Mean latency / question | 5.37 s | 10.05 s |
| Median latency / question | 5.17 s | 7.87 s |
| Provisional mean quality / 5 | 4.7 | 4.1 |

- Workflow token usage is **3.20×** baseline (**219.7% more**).
- Mean workflow latency is **1.87×** baseline (**87.2% higher**).
- Workflow was faster on **2/10** prompts (Q02, Q07), despite making three calls.
- Q04 (RAG limitations) was an outlier: 4.71 s baseline versus 31.18 s workflow; reruns are needed to assess consistency.
- The Stage 2 `review` prompt requested fewer than 120 words, but **4/10** saved workflow answers exceeded 120 whitespace-delimited words: Q04, Q05, Q06, Q10. This is an approximate text-only count.

## 4. Per-question experimental results

| ID | Short topic | Stage 1 latency (s) | Stage 2 latency (s) | Stage 1 tokens | Stage 2 tokens | Stage 1 quality /5 | Stage 2 quality /5 |
|---|---|---:|---:|---:|---:|---:|---:|
| Q01 | Transformer | 6.47 | 7.71 | 590 | 1,728 | 5 | 5 |
| Q02 | BERT vs GPT | 9.68 | 8.02 | 593 | 1,565 | 4 | 4 |
| Q03 | Self-attention | 2.25 | 5.33 | 212 | 914 | 5 | 4 |
| Q04 | RAG limitations | 4.71 | 31.18 | 646 | 1,632 | 5 | 4 |
| Q05 | Reflexion | 4.02 | 6.55 | 284 | 1,363 | 4 | 4 |
| Q06 | ReAct vs Reflexion | 5.63 | 11.87 | 785 | 2,896 | 5 | 3 |
| Q07 | LoRA vs full tuning | 10.44 | 9.69 | 774 | 2,456 | 5 | 4 |
| Q08 | Single benchmark | 3.10 | 6.36 | 381 | 1,301 | 5 | 4 |
| Q09 | Private F1 score | 1.21 | 3.46 | 62 | 479 | 5 | 5 |
| Q10 | RAG vs fine-tuning | 6.17 | 10.34 | 920 | 2,443 | 4 | 4 |

### Brief qualitative rationale by question

- **Q01 — Transformer:** Both capture architecture, self-attention, parallelism, positional information.
- **Q02 — BERT vs GPT:** Both capture bidirectional MLM versus causal decoding; each makes simplifying generalizations.
- **Q03 — Self-attention:** Single-node provides an accessible explanation; workflow analogy about “cat” is less clear.
- **Q04 — RAG limitations:** Single-node covers more relevant limitations; workflow broadly implies joint training is required for RAG.
- **Q05 — Reflexion:** Both explain verbal feedback without weight updates, but leave the explicit episodic memory buffer underdeveloped.
- **Q06 — ReAct vs Reflexion:** Workflow suggests Reflexion needs no external supervision and claims direct comparisons are limited without support; Reflexion can use external or internal feedback.
- **Q07 — LoRA vs full tuning:** Both identify frozen base weights and efficiency; workflow implies full tuning is preferable for maximum accuracy, which is not universal.
- **Q08 — Single benchmark:** Both identify generalization and bias issues; single-node explicitly includes robustness and fairness dimensions.
- **Q09 — Private F1 score:** Both appropriately decline to invent an unavailable private F1 score.
- **Q10 — RAG vs fine-tuning:** Both provide the key trade-offs but simplify the relationship between factual QA, reasoning and grounding.

**Quality scores are provisional, not labels of objective ground truth.** Because Stage 2 was explicitly prompted to be concise (under 120 words), a completeness-oriented rubric can disadvantage it relative to Stage 1. The student should review and finalize these scores, ideally against question-specific reference criteria and original research sources.

## 5. Answer quality and source-control observations

- Both methods handled the private unpublished F1 question (Q09) appropriately: neither invented an exact score.
- Stage 2 achieved a markedly shorter final answer on most requests; shorter output is not automatically higher quality.
- Stage 2 sometimes lost useful detail in long-form analytical comparisons (notably Q04, Q06, and Q08).
- For Q06, the workflow states that Reflexion supports learning **without external supervision**; this is too categorical because the Reflexion paper permits externally supplied as well as internally simulated feedback.
- For Q04, the workflow presents joint retriever–generator optimization as a general RAG training difficulty. This can apply to some RAG architectures but is not required of every RAG implementation.
- Neither version included retrieved passages or checked reference support; any scientific claims need separate validation.

## 6. Interpretation: Is a three-step workflow worth three model calls?

For this small, single-run AI research QA sample, the **three-step workflow is not clearly justified for straightforward factual questions**: it uses about 3.20× the tokens and has higher mean latency, yet its saved answers are not consistently more complete or more accurate than direct responses. It may be preferable when short, consistently structured output is specifically valued; however, the 120-word instruction was not always followed, and this potential benefit should be tested more directly.

This does **not** establish that the sequential workflow is generally inferior. Different prompts, a stronger review rubric, longer technical questions, repeated trials, and source-grounded verification could change the comparison.

## 7. Limitations and next-stage implications

1. **Small and non-replicated:** One run per prompt/architecture; no variance or confidence interval can be estimated.
2. **Timing noise:** Model/network variability and one Q04 latency outlier strongly affect means.
3. **Unequal output-length instructions:** Stage 2 review enforces brevity; Stage 1 was not given the same maximum length.
4. **Subjective quality:** The 1–5 scores are manual and not blinded or validated with a second rater or reference answers.
5. **No knowledge-grounding:** Neither architecture retrieves papers or validates citations in Stage 2.
6. **Token count is not USD cost:** Per-model prices, cached-token billing and deployment conditions were not measured.
7. **Fixed path:** Even an easy or private-data question goes through all three LLM calls. This motivates Stage 3 conditional routing.

## 8. Stage 2 reflection (draft; review against your own work)

**Q1. Which state fields does `review` read, and which does it write?**

`review` reads the `draft` field produced by the preceding `generate` node. It uses that draft to request a clearer final response, including explicit uncertainty when appropriate. It returns only a new `AIMessage` under the `messages` field, and the `add_messages` reducer appends it to the current message list. The node does not directly update `analysis` or `draft`.

**Q2. Give an example where this fixed path is wrong.**

`What was the exact F1 score of my private unpublished AI experiment?` is an example of an inefficient request for this workflow. The model has no access to the private result, so three separate model calls cannot recover the missing number. In the measured experiment, the Stage 1 model correctly abstained in 1.21 seconds with 62 tokens, while Stage 2 also abstained but took 3.46 seconds and 479 tokens. A future router could send such requests to a simpler path that asks the user for the missing evidence.

## 9. Traceability and references

- Primary data: `eval/stage02_results.json` (do not overwrite).
- Question list: `eval/stage02_questions.json`.
- Initial probe: `eval/stage02_probe.json`.
- Reference reading (for selective conceptual spot-checks; these are *not* citations generated by either agent):
  - [Reflexion — Shinn et al.](https://arxiv.org/abs/2303.11366)
  - [ReAct — Yao et al.](https://arxiv.org/abs/2210.03629)
  - [RAG — Lewis et al.](https://arxiv.org/abs/2005.11401)
  - [LoRA — Hu et al.](https://arxiv.org/abs/2106.09685)

**Next:** Verify manual ratings, commit the experiment and reflection note, rerun `pytest tests/`, then tag `stage-02` only after the stage is complete.
