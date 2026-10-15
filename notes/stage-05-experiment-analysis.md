# Stage 05 — ReAct Agent Loop: Experimental Analysis


- **Course:** MAI 580 — Agentic Artificial Intelligence
- **Project:** AI Research Assistant
- **Evidence source:** `eval/stage05_comparison_results.json` (20 saved runs; 10 requests × 2 architectures).
- **Evaluation:** One observed execution per request and architecture; manual response review performed after the experiment.

## 1. Objective and method

Compare the Stage 4 single-tool-round architecture with the Stage 5 ReAct loop on ten predefined multi-step requests to evaluate whether the agent can invoke a second tool **after inspecting the first tool result**. Both used a local catalogue of 15 AI papers. The same requests were used, with `recursion_limit=12` for each graph.

Metrics recorded: execution status, required tool-call sequence, tool call and result counts, latency, total token usage, and final answer. Manual review separately evaluates whether the **whole requested task** was fulfilled. The saved JSON does not include the raw body of each `ToolMessage`, so those outputs cannot be independently re-audited from this file alone.

## 2. Quantitative results

| Metric                           | Stage 4 — Single round | Stage 5 — ReAct loop |
| -------------------------------- | ----------------------: | --------------------: |
| Requests without runtime errors  |                   10/10 |                 10/10 |
| Required tool sequences observed |                    0/10 |                 10/10 |
| Average latency (s)              |                    3.08 |                  2.98 |
| Median latency (s)               |                    2.78 |                  2.90 |
| Average tokens/request           |                   893.2 |               1,800.0 |
| Total tokens                     |                   8,932 |                18,000 |
| Average tool calls/request       |                     1.0 |                   2.1 |
| Total tool calls                 |                      10 |                    21 |
| Total tool-result messages       |                      10 |                    21 |
| Average tool-call rounds         |                     0.9 |                   2.0 |

Stage 5 consumed **101.5% more total tokens** (18,000 vs 8,932; **2.02×**) for this experiment. Its average observed latency was **3.2% lower** (2.98s vs 3.08s). Stage 5 was faster on **4/10 individual requests**; a single run per request is insufficient to infer a reliable speed advantage.

**Important comparability limitation:** Stage 4 starts with an intent classifier and can route some questions to direct-answer nodes, while Stage 5 starts with a tool-enabled agent. Thus the comparison reflects the **implemented architectures**, not an isolated causal estimate of the loop edge alone. R08 demonstrates this difference: Stage 4 made no tool calls, while Stage 5 used both requested tools.

## 3. Human-reviewed task fulfillment

A request is scored **Full** only if (a) its explicitly required tool sequence was actually executed and (b) its final answer contains all requested output information. **Partial** means some required operations or output fields were missing while relevant work was accomplished. **Fail** means essentially none of the requested work was delivered. This is a deliberately **strict, provisional manual rubric**. It is distinct from the automated `required_sequence_observed` flag and from the `status=completed` value, which only indicates no runtime exception.

| Rating  | Stage 4 | Stage 5 |
| ------- | ------: | ------: |
| Full    |    0/10 |    7/10 |
| Partial |    9/10 |    3/10 |
| Fail    |    1/10 |    0/10 |

**Strict full-task fulfillment:** Stage 4 **0% (0/10)**; Stage 5 **70% (7/10)**. Separately, Stage 5 satisfied the prescribed tool order in **100% (10/10)** of requests. Full-task scoring is intentionally strict about explicit presentation of complete catalogue fields; accepting IDs encoded in an arXiv URL as an explicit ID would increase the rating for some borderline cases.

### Per-request review

| Request | Stage 4 | Stage 5 | Evidence-based finding                                                                                       |
| ------- | ------- | ------- | ------------------------------------------------------------------------------------------------------------ |
| R01     | Partial | Full    | Stage 5 searched, then retrieved first vision paper; stated title, ID, year.                                 |
| R02     | Partial | Full    | Stage 5 retrieved BERT after search and stated author/year.                                                  |
| R03     | Partial | Full    | Stage 5 retrieved Reflexion after search and reported bibliographic details.                                 |
| R04     | Partial | Partial | Stage 5 called both tools but did not explicitly state the ID separately for a*complete* catalogue record. |
| R05     | Partial | Full    | Stage 5 searched and retrieved LoRA, then reported title/author/year.                                        |
| R06     | Partial | Partial | Stage 5 called both tools, but final description omitted the paper ID and 2020 year.                         |
| R07     | Partial | Full    | Stage 5 listed four 2023 papers and retrieved details of the first.                                          |
| R08     | Fail    | Full    | Stage 4 used no tools. Stage 5 selected 2022 from the 2022/2023 tie and listed four titles.                  |
| R09     | Partial | Partial | Stage 5 called both tools; full-record description lacked an explicit arXiv ID field (present in URL).       |
| R10     | Partial | Full    | Stage 5 made two searches in the same round, then calculated a five-year gap in the next round.              |

**Note on the R04/R09 ratings:** They could be rated full under a looser rubric if the URL itself counts as furnishing the arXiv ID. To make the scoring reproducible, the strict rubric expects an explicitly labeled ID when users ask for a **complete catalogue record**. R06 remains partial because both the ID and year are not explicitly stated.

## 4. Tool-use efficiency and unnecessary calls

No executed Stage 5 tool call visibly violated the tool sequence explicitly requested by its user. Accordingly, **0/21 calls are classified as unnecessary relative to the literal task instructions**. However, there is a separate, important efficiency issue: `search_papers` already returns substantial, often complete, bibliographic metadata. Therefore the second `get_paper` operation in **R01–R05 and R09 (6 cases)** adds little or no new information, even though the user explicitly requested it. These operations are **informationally redundant**, not instructionally unnecessary. In R06/R07, `list_papers_by_year` returns limited fields, so `get_paper` provides useful author/keyword metadata; R08/R10 require a genuinely dependent operation.

The saved data records `tool_call_count` and `tool_result_count`, but lacks raw tool results and model reasoning traces; the judgments above are limited to observable names, arguments, counts, and final responses.

## 5. Interpretation

The ReAct loop resolves the Stage 4 inability to make a new tool decision after observing a previous tool result. This was demonstrated across all ten deliberately multi-step requests. The improvement in **workflow compliance** is clear in this dataset. However, enforcing additional tool calls approximately doubled tokens, and final answer completeness was imperfect in three cases. The experiment does not establish improved performance for straightforward one-step or naturally tool-free questions.

The built-in LangChain `create_agent` and the manually constructed LangGraph loop were compared earlier at the graph-diagram level; **this results file does not contain a runtime comparison against `create_agent`**.

## 6. Limitations and recommendations

1. **Small, purposive set:** ten requests designed to demand multiple tool steps; no simple requests or fresh holdout set, making the evaluation favorable to Stage 5.
2. **Single trial:** one execution per architecture and question; observed latency and selection stability require repetition.
3. **Architecture confounding:** Stage 4 routes through intent classification; Stage 5 does not. A controlled loop-only ablation would isolate the contribution of cycling from `tools` back to `agent`.
4. **Output-completeness failures:** Improve the agent instruction to explicitly emit all requested metadata fields and verify the response against structured tool outputs.
5. **Redundant metadata retrieval:** Use tool schemas with distinct responsibilities or permit skipping `get_paper` when search results suffice, unless the user explicitly demands it.
6. **Source scope:** local catalogue metadata is not full-paper evidence; no citation-support evaluation was conducted.
7. **No factual ground-truth check of raw tool responses:** consider saving tool-result payloads or relevant provenance in future evaluation logs.

## 7. Conclusion for M1

Stage 5 successfully added the LangGraph `tools → agent` feedback edge. In ten multi-step benchmark requests, the required dependent tool sequence was observed in all ten Stage 5 runs versus none of the Stage 4 runs. The improvement costs about twice as many tokens, and a strict manual review finds seven fully completed final tasks and three partially completed tasks in Stage 5. This supports the value of an agent loop for dependent operations while highlighting the need for output validation, cost-aware tool use, and evaluation on broader requests.

**Evidence and review files:** `eval/stage05_comparison_results.json` (original, unchanged) and `eval/stage05_manual_review.csv` (manual annotations).
