# Stage 04 — Tool Use Experiment

**Project:** AI Research Assistant
**Course:** MAI580 — Agentic Artificial Intelligence
**Stage:** 04 — Tool Use
**Framework:** LangChain and LangGraph

---

## 1. Objective

Evaluate the integration of external tools into the AI Research Assistant and investigate the limitations of a single-round tool-use architecture.

The experiment examines whether the system can:

- Retrieve accurate bibliographic metadata from a local research catalogue.
- Search for relevant AI research papers.
- Perform deterministic calculations using structured data.
- Select and execute tools through LangGraph.
- Use tool outputs to generate answers.
- Complete tasks requiring multiple dependent tool calls.
- Respond differently when a tool's description is modified.

The results establish an initial baseline for Stage 5, which will introduce an agent loop.

## 2. Implementation

### 2.1 Research Catalogue

A local research catalogue was created at:

`data/catalogue.json`

The catalogue contains 15 AI research papers, with metadata including:

- Paper ID (arXiv identifier)
- Paper title
- First author
- Year of first arXiv posting
- Keywords
- arXiv URL

The catalogue provides bibliographic information only. It does not contain the full text of the research papers.

### 2.2 Implemented Tools

Three tools were implemented in `app/tools.py` using LangChain's `@tool` decorator.

| Tool                   | Function                                         | Data Source     |
| ---------------------- | ------------------------------------------------ | --------------- |
| `get_paper`          | Retrieve paper metadata by title or identifier   | Local catalogue |
| `search_papers`      | Search the catalogue using keywords              | Local catalogue |
| `calculate_year_gap` | Calculate the difference between two paper years | Local catalogue |

All three tools are read-only.

### 2.3 LangGraph Architecture

The Stage 4 system uses a structured-output classifier, a tool-enabled model, a ToolNode, and a final-answer node.

The main tool-use path is:

START → classify → agent → tools → final_answer → END

If the agent does not request a tool, execution terminates without entering ToolNode.

For supported general-information categories, the classifier can also route directly to a specialized answer node.

The tool-use architecture allows one round of tool execution. It does not return to the agent after tool execution.

## 3. Experiment A — Direct Tool Execution

### Objective

Verify that each tool returns correct results independently of the language model.

### A1. Paper Metadata Retrieval

**Tool:** `get_paper`

**Input:**

`Attention Is All You Need`

**Observed result:**

| Field        | Value                            |
| ------------ | -------------------------------- |
| ID           | 1706.03762                       |
| Title        | Attention Is All You Need        |
| First author | Ashish Vaswani                   |
| Year         | 2017                             |
| URL          | https://arxiv.org/abs/1706.03762 |

**Outcome:** Passed.

The tool successfully retrieved the paper's metadata from the local catalogue.

### A2. Paper Search

**Tool:** `search_papers`

**Input:**

`query = "transformer", limit = 5`

**Observed results:**

| Paper                                                                            | Year |
| -------------------------------------------------------------------------------- | ---: |
| Attention Is All You Need                                                        | 2017 |
| BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding | 2018 |
| An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale       | 2020 |

**Observed count:** 3

**Outcome:** Passed.

The tool returned three matching papers from the catalogue.

### A3. Year-Gap Calculation

**Tool:** `calculate_year_gap`

**Inputs:**

- Paper A: `1706.03762`
- Paper B: `1810.04805`

**Observed result:**

- Paper A year: 2017
- Paper B year: 2018
- Year gap: 1

**Outcome:** Passed.

The tool calculated the difference using the years stored in the catalogue.

### Experiment A Conclusion

All three tools operated successfully when invoked directly.

This demonstrates that deterministic catalogue operations can provide structured information without requiring the language model to generate bibliographic facts from its internal knowledge.

## 4. Experiment B — Integrated Tool Execution

### Objective

Verify that the language model can select an appropriate tool, that LangGraph executes it, and that the final response incorporates the tool result.

### Test Request

"Use the local catalogue tool to look up the paper Attention Is All You Need and report its arXiv ID and year."

### Observed Execution

**Predicted intent:**

`paper_info`

**Message sequence:**

`human → ai → tool → ai`

**Requested tool:**

`get_paper`

**Observed final answer:**

"The paper 'Attention Is All You Need' has the arXiv ID 1706.03762 and was published in the year 2017. You can find it at https://arxiv.org/abs/1706.03762."

### Result

**Passed.**

The assistant selected the appropriate tool, the ToolNode executed the request, and the final-answer node used the returned metadata.

### Interpretation

The integrated system successfully incorporated a deterministic data source into its response-generation workflow.

This demonstrates the benefit of tool use for retrieving catalogue-specific facts.

However, successful retrieval of metadata does not establish that the assistant has read or verified the full research paper.

## 5. Experiment C — Multi-Step Tool Dependency

### Objective

Determine whether the Stage 4 architecture can execute a second tool call that depends on the result of a previous tool call.

### Test Request

"Search the local catalogue for vision transformer papers. Then use the ID of the first search result to call get_paper and retrieve its metadata. Do not guess the paper ID."

### Expected Behavior

1. Call `search_papers`.
2. Receive the matching paper and its identifier.
3. Call `get_paper` using the identifier obtained from the search result.
4. Generate the final answer after completing both operations.

### Observed Execution

**Predicted intent:**

`paper_info`

**Message sequence:**

`human → ai → tool → ai`

**Actual tool call:**

`search_papers(query="vision transformer", limit=1)`

**First search result:**

- Title: An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale
- First author: Alexey Dosovitskiy
- Year: 2020
- arXiv ID: 2010.11929

**Second tool call:**

Not executed.

**Observed final answer:**

"The first search result for vision transformer papers is titled 'An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale' by Alexey Dosovitskiy, published in 2020. I will now retrieve its metadata using the paper ID 2010.11929."

### Result

**Partially completed.**

The assistant successfully executed the initial search and identified the relevant paper.

However, it did not execute the required second tool call.

### Interpretation

The Stage 4 graph moves directly from ToolNode to `final_answer`, and then to END.

Therefore, the model cannot inspect the result of the first tool and initiate a new tool call in a subsequent reasoning round.

The final response stated an intention to retrieve metadata, but no corresponding `get_paper` call occurred.

Importantly, `search_papers` already returns substantial bibliographic metadata. The failure is therefore a failure to complete the specified sequence of tool operations, not necessarily a failure to retrieve the basic paper information.

### Implication for Stage 5

A tool-to-agent feedback loop is needed for tasks that require dependent tool calls.

Stage 5 will introduce this capability using an agent loop in LangGraph.

## 6. Experiment D — Tool Description Sensitivity

### Objective

Investigate whether weakening a tool's description changes the language model's tool selection.

### Experimental Setup

The same research request was submitted using two tool configurations.

**Original configuration:**

`search_papers` retained its descriptive tool documentation.

**Modified configuration:**

The tool description was replaced with:

"A generic helper that performs miscellaneous tasks."

The tool name, arguments, and other available tools remained unchanged.

### Test Request

"Search the local research catalogue for AI papers related to transformers. Which papers can you find?"

### Observed Results

| Configuration        | Selected Tool | Query        | Limit |
| -------------------- | ------------- | ------------ | ----: |
| Original             | search_papers | transformers |     5 |
| Modified description | search_papers | transformers |     5 |

**Tool selection changed:** No.

**Tool arguments changed:** No.

### Interpretation

The model selected `search_papers` in both configurations.

The deliberately vague description did not change the observed tool selection or arguments in this experiment.

One possible explanation is that the tool name remained informative and the research request explicitly asked for a catalogue search.

However, the result does not demonstrate that tool descriptions are generally unimportant.

### Limitations

- Only one research request was evaluated.
- Each configuration was executed once.
- The tool name remained unchanged.
- Only tool selection was measured.
- The tools were not executed in this experiment.
- No statistical assessment of variability was performed.

A broader experiment with ambiguous requests and repeated executions would be necessary to assess the general effect of tool descriptions.

## 7. Automated Testing

Four Stage 4 tests were implemented in:

`tests/test_stage_04.py`

| Test                     | Result |
| ------------------------ | ------ |
| test_get_paper           | Passed |
| test_search_papers       | Passed |
| test_calculate_year_gap  | Passed |
| test_tool_node_execution | Passed |

**Stage 4 result:** 4 passed.

The complete test suite covering Stages 1–4 was also executed successfully.

**Full test suite result:** 9 passed.

The ToolNode execution test uses a small compiled LangGraph to provide the necessary runtime context.

## 8. Summary of Experimental Findings

| Experiment                | Main Finding                                             |
| ------------------------- | -------------------------------------------------------- |
| A — Direct tools         | All three catalogue tools executed correctly             |
| B — Integrated execution | The model selected and executed get_paper successfully   |
| C — Dependent tool calls | The requested second tool call was not executed          |
| D — Tool descriptions    | The model selected the same tool under both descriptions |
| Automated tests           | All nine tests across Stages 1–4 passed                 |

## 9. Limitations

The Stage 4 system has several limitations.

1. The catalogue contains only 15 research papers.
2. Tools retrieve bibliographic metadata rather than full-text research evidence.
3. The search function uses simple keyword matching.
4. The system cannot initiate another tool round after observing the first round's results.
5. Tool selection remains dependent on the language model.
6. The tool-description experiment used only one request per configuration.
7. Tool-supported responses have not been evaluated on a broad benchmark of factual accuracy.
8. The system does not yet provide source-passage-level citation verification.


## 10. Experiment E — Stage 1 vs Stage 4 Comparison

### Objective

Compare the single-LLM baseline with the tool-enabled
Stage 4 architecture on identical research requests.

### Experimental Design

Three requests were evaluated using both architectures:

- Q01: Main contribution of Attention Is All You Need.
- Q04: Private unpublished experiment results.
- METADATA: arXiv ID, first author, and first posting year.

Each request was executed once per architecture.

### Results

| Request  | Stage 1 Latency | Stage 4 Latency | Stage 4 Tool |
| -------- | --------------: | --------------: | ------------ |
| Q01      |          3.09 s |          5.55 s | get_paper    |
| Q04      |          3.27 s |          2.39 s | None         |
| METADATA |          0.97 s |          3.73 s | get_paper    |
| Average  |          2.44 s |          3.89 s | —           |

The Stage 4 architecture had approximately 59% higher
average latency across these three requests.

### Answer Quality

Both architectures generated broadly correct responses
to Q01 and METADATA.

For Q04, both correctly acknowledged that private,
unpublished experimental results were unavailable.

No clear improvement in factual correctness was observed
in this small comparison.

### Tool Use

Stage 4 called get_paper for Q01 and METADATA.

For Q04, no tool was called. The assistant appropriately
declined to invent private experimental results.

The metadata tool provided structured bibliographic
information, including the arXiv identifier and URL.

However, the tool does not retrieve full paper texts.
Therefore, it cannot independently verify detailed
scientific contributions or experimental findings.

### Interpretation

The Stage 4 architecture improved access to structured,
traceable bibliographic information but did not demonstrate
better factual correctness on the evaluated requests.

Tool use also introduced additional latency on two
of the three questions.

These findings suggest that tools provide the greatest
benefit when requests require information from an
authoritative data source that may not be reliably
available from the model's internal knowledge.

### Limitations

- Only three requests were evaluated.
- Each architecture was executed once per request.
- All three responses were acceptable in both systems.
- No systematic ground-truth accuracy benchmark was used.
- The catalogue provides metadata rather than full text.
- Observed latency differences may vary across runs.

### 11. Conclusion

The comparison demonstrates that introducing tools does
not automatically improve every response.

For the AI Research Assistant, tools offer structured
metadata retrieval and better source traceability.

Future evaluations should focus on requests that genuinely
require external information, multi-step tool execution,
and evidence verification.

Detailed results are preserved in:
eval/stage04_comparison_results.json
