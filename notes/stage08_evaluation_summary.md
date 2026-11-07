## Stage 8: RAG Evaluation — Offline Manual Review

### Evaluation setup

- **Corpus:** 12 simulated research-policy Markdown documents (educational, not official institutional policies).
- **Gold set:** 15 questions, each with a reference answer and the expected document.
- **Methods:** No RAG, Workflow RAG, and Agentic RAG; 15 saved responses per method, 45 total.
- **Model:** `gpt-4.1-mini`; usage figures are LLM tokens only and exclude embeddings.
- **Evidence reviewed:** all 45 saved answers, the 15 reference answers, and the full text of the 12 cited corpus documents. No new model calls were made.

### Corrected citation extraction

The original experiment script recognized only brackets containing exactly one filename, such as `[policy.md]`. It missed valid filenames inside multi-source citations, such as `[source1.md; source2.md]`, and source annotations such as `[source.md, position 650]`. An offline audit therefore re-extracted filenames within citation brackets without modifying the original model outputs.

| Metric | No RAG | Workflow RAG | Agentic RAG |
|---|---:|---:|---:|
| Answers | 15 | 15 | 15 |
| Expected source detected by original parser | 0/15 | 12/15 | 14/15 |
| **Expected source detected by corrected parser** | **0/15** | **15/15** | **15/15** |
| All cited files among reported retrieved source names | N/A | 15/15 | 15/15 |
| **Manual source-document groundedness** | N/A | **15/15** | **15/15** |
| **Manual source-level citation correctness** | N/A | **15/15** | **15/15** |
| Reference answer complete | 3/15 | 15/15 | 15/15 |
| Reference answer partial | 8/15 | 0/15 | 0/15 |
| Reference-specific answer missing | 4/15 | 0/15 | 0/15 |
| Total LLM tokens | 4,236 | 11,973 | 19,099 |
| Mean LLM tokens per question | 282.4 | 798.2 | 1,273.3 |

The **four originally missed citations** are Workflow RAG Q03, Q05, and Q12, and Agentic RAG Q12. These are parser false negatives, not failures to cite the relevant policy file.

### Manual scoring rubric

**Source-document groundedness (0/1):** A response scores 1 when its substantive policy statements are supported by the full text of its cited policy document(s). This was checked manually for the RAG answers. The No RAG baseline has no retrieved documents or citations, so source-document groundedness is **N/A**, not zero.

**Source-level citation correctness (0/1):** A response scores 1 when it explicitly cites the relevant source file, those cited filenames are present among reported retrieved documents, and the full source documents support the main policy claims. The No RAG baseline is **N/A** because it contains no document citations.

**Reference-answer alignment (0/1/2):** 2 = includes all key elements of the labeled reference answer; 1 = gives a meaningful but incomplete answer; 0 = does not provide the reference-specific answer. A score of 0 for an appropriate No RAG abstention is **not equivalent to hallucination**. These are interpretive manual judgments, not automatic benchmark metrics.

### Per-question answer alignment

| Question | No RAG | Workflow RAG | Agentic RAG |
|---|---|---|---|
| Q01 | Partial | Complete | Complete |
| Q02 | Complete | Complete | Complete |
| Q03 | Partial | Complete | Complete |
| Q04 | Partial | Complete | Complete |
| Q05 | Partial | Complete | Complete |
| Q06 | Missing | Complete | Complete |
| Q07 | Partial | Complete | Complete |
| Q08 | Partial | Complete | Complete |
| Q09 | Complete | Complete | Complete |
| Q10 | Complete | Complete | Complete |
| Q11 | Partial | Complete | Complete |
| Q12 | Partial | Complete | Complete |
| Q13 | Missing | Complete | Complete |
| Q14 | Missing | Complete | Complete |
| Q15 | Missing | Complete | Complete |

### Observations

- All 30 RAG answers matched the core requirements in the labeled reference answers and cited a relevant, retrievable simulated policy document when checked manually against the original corpus.
- The No RAG baseline fully matched 3 answers, partially matched 8, and did not supply the institution-specific rule for 4. Its missing cases included **appropriate uncertainty/abstention** when the fictional institution's rules were unavailable.
- In this experiment Workflow RAG and Agentic RAG **tied on the corrected expected-source-mention metric and on manual source-level evaluation**, whereas Agentic RAG consumed **7,126 more LLM tokens (59.5% more)**.
- The results favor Workflow RAG for these straightforward, single-document policy questions, **not as a universal claim** about more complex, multistep tasks.
- Prior retrieval testing found **15/15 Hit@4 at each chunk size**: 400 characters (78 chunks), 800 (36 chunks), and 1,600 (19 chunks). This is a tie in Hit@4; it does not establish which size produces the highest quality answers or lowest total cost.

### Important limitations

1. The synthetic documents and questions were created for this course experiment; a small, closely aligned benchmark cannot demonstrate real-world generalization or performance on actual institutional policies.
2. The experiment records **source filenames but not the exact retrieved passage texts and offsets for every answer**. Source-document groundedness was reviewed against the full cited policy files; **strict grounding against the precise chunks seen by the model remains unverified**.
3. The review checked substantive policy claims and source-level support; it is not a sentence-by-sentence citation-span audit or an independent second-reviewer study. No inter-rater reliability was measured.
4. Token totals exclude embedding calls, preprocessing, and infrastructure costs; there are no measured latency or currency-cost comparisons in these results.
5. Citation extraction identifies filename mentions in bracketed citations, not whether the citation is optimally placed next to each claim.

### Evidence files

- `eval/stage08_model_comparison.json` — original raw answers and measured model usage; keep unchanged.
- `eval/stage08_citation_audit.json` — corrected source-name extraction for all 45 outputs.
- `eval/stage08_manual_evaluation.json` — 45 reviewed records, rubric, rationale, and summary.
- `eval/stage08_manual_review_completed.csv` — editable per-answer review.
- `stage08_audit_citations.py` — reproducible offline citation parser; no API usage.

### Suggested next improvement

For a stronger groundedness benchmark, store **the exact retrieved chunks and their source offsets for each model response**, then have a second reviewer score claim-level support and cases where no relevant evidence exists. Add negative-control questions to test abstention explicitly. Keep benchmark data and synthetic policy status clear in the final MAI580 report.
