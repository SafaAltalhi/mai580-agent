# M1 — Graph Foundations: Progress Note

**Project:** AI Research Assistant
**Course:** MAI580 — Agentic Artificial Intelligence
**Milestone:** M1, Stages 1–5

## Stage 1 — A Single LLM Node

### Reflection 1: Why does the node return `{"messages": [reply]}` and not the full message list?

The node returns only the newly generated response because LangGraph expects nodes to return updates to the shared state. The `add_messages` reducer automatically incorporates this response into the existing message history. Returning the full message list could unnecessarily resubmit existing messages and create duplication or unintended updates. This approach keeps state management consistent and efficient.

### Reflection 2: What would happen if `messages` had no reducer?

Without the `add_messages` reducer, each new update to the `messages` field would overwrite its previous value. Consequently, the user's message could be replaced by the model's response instead of both messages being retained. This would prevent the graph from maintaining the intended conversation history within its state. The reducer therefore enables the graph to preserve messages as new responses are generated.

### Reflection 3: Which of your five questions did the model get wrong, and why could it not know the answer?

None of the five responses was clearly incorrect in our preliminary manual assessment. The assistant answered four general AI research questions acceptably and appropriately declined to provide the F1 score and sample count from a private, unpublished experiment. It could not know those private results because they were not included in the input and the Stage 1 system has no access to external files or retrieval tools. Although no clear hallucination was observed, the experiment highlights the limitations of relying on the model's internal knowledge without source verification.

## Stage 1 — Preliminary Findings

The single-node LangGraph application was implemented and successfully executed. The instructor's automated test passed, and the five-question experiment produced four acceptable research answers and one appropriate abstention. A separate-run memory experiment demonstrated that the baseline could not recall information supplied in a previous run. These observations establish an initial baseline for comparison with later stages.
