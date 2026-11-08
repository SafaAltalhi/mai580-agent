# MAI580 — Milestone 2 Progress Note

## Stage 6: Short-Term Memory

### Objective

Extend the Stage 5 ReAct research assistant with short-term
conversation memory using LangGraph checkpointing and thread
management, while preserving the existing research tools and
earlier-stage functionality.

### Implementation

The Stage 6 implementation introduces `build_stage6_graph()`
with configurable checkpointing. `InMemorySaver` enables
conversation memory within a running process, while
`SqliteSaver` provides persistence across separate Python
executions.

A `thread_id` is supplied with every graph invocation.
The `/new` command starts a separate conversation thread.
The implementation also includes state inspection,
checkpoint history inspection, and configurable message
trimming before model invocation.

Message trimming uses `trim_messages()` with the "last"
strategy and a limit of 20 messages. The tutorial's
`token_counter=len` approach counts messages rather than
actual tokens. Actual input-token consumption was measured
separately using model usage metadata.

### Experiment A: Four-Turn Memory Comparison

The same four-turn conversation was evaluated under three
memory configurations. Two facts were introduced in the first
turn: the research project name "Cedar Nimbus" and the
dataset code word "Blue Lantern".

| Configuration                           | Facts Recalled | Recall Rate |
| --------------------------------------- | -------------: | ----------: |
| No checkpointer                         |            0/2 |          0% |
| Checkpointer with the same thread       |            2/2 |        100% |
| Checkpointer with a new thread per turn |            0/2 |          0% |

**Finding:** The assistant recalled both facts only when
checkpointing was enabled and the same thread identifier
was reused. A new thread did not inherit the information
from the original conversation.

Evidence: `eval/stage06_four_turn_results.json`.

### Experiment B: Input Token Usage Over 15 Turns

The same 15 prompts were executed with and without
message trimming. Both conditions used Stage 6 checkpointing,
but trimming was enabled in only one condition.

| Metric                  | Without Trimming | With Trimming |
| ----------------------- | ---------------: | ------------: |
| Total input tokens      |            9,330 |         8,820 |
| Input tokens at Turn 10 |              690 |           690 |
| Input tokens at Turn 15 |              860 |           690 |

**Total input-token reduction: 510 tokens (5.47%).**

Input-token usage was identical for both configurations
during Turns 1–10. Starting at Turn 11, trimming limited
the context sent to the model. By Turn 15, the trimmed
configuration remained at 690 input tokens, while the
untrimmed configuration reached 860.

The experiment demonstrates that trimming can control
context growth and reduce token consumption over longer
conversations. The observed savings depend on the length
and structure of the conversation.

Evidence: `eval/stage06_token_results.json`.

### Persistent Memory Verification

SQLite persistence was verified using two separate Python
executions. The first execution saved the research code
word "Blue Lantern". The second execution reopened the
SQLite database using the same thread ID and successfully
recalled that code word.

The saved message count increased from 2 to 4, and the
checkpoint count increased from 3 to 6.

### Testing

Stage 6 includes automated tests covering message trimming,
conversation continuity, thread isolation, and tool-call
integrity. Eleven additional parameterized cases tested
tool-call/result consistency across trimming boundaries.

The earlier Stages 1–5 tests remained compatible after
updating the default graph entry point.

### Reflection 1: What exactly does a checkpoint contain?

A checkpoint contains a saved snapshot of the graph's state
at a particular execution step. This includes state values,
such as conversation messages, together with information
needed to track the graph's execution and continuation.
Checkpoint metadata and configuration also allow saved
states to be associated with a particular thread and
inspected through state-history APIs. This makes checkpoints
useful for conversation continuity, debugging, and
recovering earlier execution states.

### Reflection 2: Why is a thread the wrong place to store

a student's completed courses?

A thread represents an individual conversation rather than
a student's persistent profile. Information saved only in
one thread may not be available when the student starts a
different conversation. Conversation histories can also
grow, be trimmed for model context, or be deleted, making
them unsuitable as the authoritative record of completed
courses. Such information should instead be maintained in
a durable, user-scoped long-term store or database that can
be accessed across multiple threads.

### Stage 6 Conclusion

Stage 6 successfully introduced conversation-level memory,
thread isolation, persistent SQLite checkpointing, and
message trimming into the research assistant. The memory
comparison confirmed that recall depends on reusing the
correct thread identifier. The token experiment demonstrated
a 5.47% reduction in total input tokens over 15 turns.
These results establish the foundation for Stage 7,
which will introduce long-term memory across conversations.

---

## Stage 7: Long-Term Memory

### Objective

Extend the AI Research Assistant with long-term user memory
that can be accessed across separate conversation threads,
while maintaining isolation between different users.

### Implementation

Stage 7 introduces a structured user profile with three
fields: `programme`, `completed`, and `preferences`.

A `Context` dataclass supplies the `user_id` at runtime,
rather than allowing the language model to determine
which user's memory to access.

The implementation uses `InMemoryStore` with a user-specific
namespace, `("students", user_id)`, to separate profiles.

The graph follows this workflow:

`START -> load_profile -> agent <-> tools -> remember -> END`

The `load_profile` node retrieves existing user information
before the agent responds. The `agent_stage7` node makes
this information available to the research assistant.
The `remember` node uses structured extraction to update
the stored profile with newly stated or corrected facts.

The command-line interface also supports `/new` to start
a new conversation and `/forget` to delete the current
user's stored profile.

### Experiment: Cross-Thread Memory and User Isolation

The experiment used two simulated users, with two
conversation threads per user.

User A initially stated that their programme was
Artificial Intelligence and that they had completed
SE 301.

User B stated that their programme was Cybersecurity
and that they had completed CY 410.

Both users subsequently started new conversation
threads and asked the assistant to recall their
programme and completed course.

| Evaluation                     | Observed Result                 | Status |
| ------------------------------ | ------------------------------- | ------ |
| User A: cross-thread recall    | Artificial Intelligence, SE 301 | PASS   |
| User B: cross-thread recall    | Cybersecurity, CY 410           | PASS   |
| User A: correction             | SE 301 replaced by SE 302       | PASS   |
| User B: profile unchanged      | Cybersecurity, CY 410           | PASS   |
| Cross-user information leakage | None observed                   | PASS   |

The stored profile for User A was updated from:

`{"programme": "Artificial Intelligence", "completed": ["SE 301"], "preferences": []}`

to:

`{"programme": "Artificial Intelligence", "completed": ["SE 302"], "preferences": []}`

User B's profile remained unchanged throughout
the correction experiment.

These observations demonstrate successful cross-thread
recall, user-specific memory isolation, and correction
of previously stored information in the tested scenarios.

Evidence: `eval/stage07_user_memory_results.json`.

### Memory Deletion Verification

The `/forget` command was tested separately using the
interactive research assistant.

After deleting the user profile and starting a new thread,
the assistant no longer recalled the previously stored
completed courses.

This verifies deletion from the long-term profile store
in the tested session. It does not establish deletion
of earlier conversation checkpoints.

### Automated Testing

Three Stage 7 automated tests were added:

1. Profile retrieval across different conversation threads.
2. Isolation of profiles belonging to different users.
3. Correction and deletion of stored profile information.

The tests used mocked model responses and deterministic
profile extraction to avoid external API dependencies.

The complete project test suite passed:

**29 tests passed, 0 failures.**

All earlier tests from Stages 1–6 remained passing.

### Reflection 1: Which facts belong in the checkpointer

and which in the store?

The checkpointer should contain conversation-specific
state, including messages, tool interactions, and graph
execution information associated with a particular thread.
The long-term store should contain reusable user facts,
such as academic programmes, completed courses, and
research preferences. These facts should remain accessible
when the same user starts a different conversation.
Separating these responsibilities prevents the assistant
from depending on conversation history as the authoritative
source of persistent user information.

### Reflection 2: What is the risk of writing to memory

on every turn?

Updating memory after every turn increases model calls,
latency, and computational cost. It also creates a risk
of storing irrelevant, incorrect, or temporary information
as permanent user facts. Repeated extraction may overwrite
previously correct information or introduce inconsistencies
when user statements are ambiguous. A more robust system
should validate important updates, distinguish explicit
facts from inferred information, and avoid unnecessary
writes.

### Reflection 3: Why must user_id come from context

and not from the conversation?

A user identifier determines which long-term profile
the application is permitted to access. If the identifier
were taken from conversation text, a user or malicious
instruction could attempt to access another person's
stored information. The application must therefore supply
the user identity through trusted runtime context rather
than allowing the model to select it. In a production
system, this context should be established through an
authenticated session and verified access controls.

### Limitations and Future Improvements

The current `InMemoryStore` supports memory across threads
within the same Python process, but it does not persist
user profiles after the process terminates.

The manually entered user ID is suitable for a controlled
course demonstration, but it is not an authentication
mechanism.

The `/forget` command deletes the long-term profile,
but earlier thread checkpoints may still contain
conversation data. Complete deletion would require
additional checkpoint and data-lifecycle controls.

Profile extraction currently runs after each response,
which can increase cost and may introduce unnecessary
memory updates.

### Stage 7 Conclusion

Stage 7 successfully extended the research assistant
from thread-level conversation memory to user-specific
long-term memory. The experiment demonstrated that
profiles were accessible across threads, remained isolated
between the two tested users, and could be corrected
and deleted. All 29 automated tests passed, preserving
the functionality developed in Stages 1–6.

---

## Stage 8: Retrieval-Augmented Generation (RAG)

### Objective

Extend the AI Research Assistant with document-grounded
question answering, source citations, and two retrieval
architectures: Workflow RAG and Agentic RAG.

### Implementation

Stage 8 introduces a corpus of 12 synthetic research-policy
documents in Markdown format. These documents are educational
simulations, not official university regulations.

The documents are divided into overlapping chunks and indexed
using OpenAIEmbeddings and InMemoryVectorStore.

Two RAG architectures were implemented:

- Workflow RAG: retrieve relevant passages before generating
  an evidence-based answer.
- Agentic RAG: allow the agent to decide when to invoke
  the search_policies retrieval tool.

The integrated graph routes policy-related questions through
Workflow RAG while preserving the existing research agent,
research tools, and long-term user memory.

The search_policies tool was also added to the main TOOLS
collection, bringing the total to six research tools.

### Experiment A: Retrieval Hit@4 and Chunk Size

A labeled evaluation set of 15 policy questions was created.
Each question included an expected source document and a
reference answer.

Retrieval was evaluated using three character-based chunk
sizes, with an overlap of 150 characters and top_k=4.

| Chunk Size | Total Chunks |  Hits | Hit@4 |
| ---------- | -----------: | ----: | ----: |
| 400        |           78 | 15/15 |  100% |
| 800        |           36 | 15/15 |  100% |
| 1600       |           19 | 15/15 |  100% |

All three configurations achieved the same retrieval hit
rate. Therefore, the experiment did not establish a superior
chunk size in terms of Hit@4.

The 800-character configuration was retained as a practical
middle option for subsequent experiments.

Evidence: eval/stage08_retrieval_results.json.

### Experiment B: No RAG vs Workflow RAG vs Agentic RAG

The same 15 questions were evaluated under three approaches,
resulting in 45 model responses.

| Metric                            | No RAG | Workflow RAG | Agentic RAG |
| --------------------------------- | -----: | -----------: | ----------: |
| Questions                         |     15 |           15 |          15 |
| Input tokens                      |  1,068 |       10,542 |      17,149 |
| Output tokens                     |  3,168 |        1,431 |       1,950 |
| Total LLM tokens                  |  4,236 |       11,973 |      19,099 |
| Expected source cited (corrected) |   0/15 |        15/15 |       15/15 |
| Reference answers complete        |   3/15 |        15/15 |       15/15 |

Both RAG approaches achieved complete reference-answer
alignment across the 15 questions in the manual review.

Workflow RAG required 11,973 LLM tokens, whereas Agentic
RAG required 19,099 tokens. Agentic RAG therefore consumed
7,126 additional tokens, approximately 59.5% more than
Workflow RAG.

These token totals exclude embedding usage.

Evidence: eval/stage08_model_comparison.json.

### Groundedness and Citation Evaluation

A manual evaluation examined the 45 saved responses against
the reference answers and the original policy documents.

Both RAG approaches achieved 15/15 in manual source-document
groundedness and source-level citation correctness.

The original citation parser detected the expected source
in only 12 Workflow RAG answers and 14 Agentic RAG answers.
An offline audit identified four false negatives caused by
multi-source citations and source-position annotations.

After correcting citation extraction, both RAG approaches
mentioned the expected source in all 15 responses.

These findings concern source-level support. The evaluation
did not verify every individual claim against the exact
retrieved chunk shown to the model.

The No RAG baseline produced three complete, eight partial,
and four missing reference-specific answers. Some missing
answers were appropriate abstentions because the simulated
institutional policy was unavailable without retrieval.

Evidence:

- eval/stage08_citation_audit.json
- eval/stage08_manual_evaluation.json
- notes/stage08_evaluation_summary.md

### Automated Testing

Five Stage 8 automated tests verified policy routing,
evidence delivery, abstention when retrieval is empty,
and availability of the search_policies tool.

The complete regression test suite passed:

**34 tests passed, 0 failures.**

All previous stages remained compatible.

### Reflection 1: When is Workflow RAG better than Agentic RAG?

Workflow RAG is preferable when the task is predictable and
a single retrieval step is sufficient to answer the question.
Its fixed retrieve-then-answer sequence reduces unnecessary
decision-making and model calls. In our 15-question evaluation,
Workflow RAG achieved the same reference-answer alignment
and source-level evaluation results as Agentic RAG while
using 59.5% fewer LLM tokens. Agentic RAG may be more useful
for complex tasks requiring adaptive or repeated retrieval,
which this experiment did not directly evaluate.

### Reflection 2: How did chunk size change the hit rate?

Changing the chunk size from 400 to 800 and 1600 characters
did not change the retrieval Hit@4 in our experiment.
All three configurations correctly retrieved the expected
document for every evaluation question. However, smaller
chunks produced more indexed passages: 78 chunks at size
400 compared with 19 at size 1600. Additional experiments
with more difficult questions are needed to determine how
chunk size affects answer quality and total retrieval cost.

### Reflection 3: What should the agent do when retrieval

returns nothing relevant?

The agent should explicitly state that the available
documents do not provide sufficient evidence to answer
the question. It must not invent institutional rules,
supporting claims, or source citations. When appropriate,
the system may reformulate the retrieval query or request
clarification, but it should still abstain if reliable
supporting evidence cannot be found. This behavior is
important for maintaining trustworthy research assistance.

### Limitations

The corpus consists of only 12 synthetic policy documents,
so the results do not establish real-world generalization.

The evaluation questions are closely aligned with those
documents, and all chunk sizes achieved perfect retrieval
on this relatively small dataset.

The evaluation measured LLM token usage but did not include
embedding costs, latency, or infrastructure costs.

The manual groundedness review used the complete cited
policy documents rather than the exact retrieved passages,
which were not saved for every response.

Future evaluation should include more challenging questions,
negative controls, exact retrieved passage logging, and
claim-level citation verification.

### Stage 8 Conclusion

Stage 8 successfully integrated document retrieval, grounded
answer generation, and agent-controlled retrieval into the
AI Research Assistant.

The experiments demonstrated 100% Hit@4 across three chunk
sizes and complete reference-answer alignment for both
RAG approaches on the synthetic evaluation set.

Workflow RAG was more token-efficient for these direct
policy questions. The complete project suite passed all
34 automated tests, preserving Stages 1–7.

---

## Stage 9: Planning (Plan–Execute–Replan)

### Objective and implementation

Stage 9 extends the AI Research Assistant with a structured Planner, an Executor that uses the Stage 5 ReAct graph, and a Replanner that decides whether to execute additional steps or deliver a final answer. The planning state tracks the remaining `plan`, accumulated `past_steps`, and `executed_tools`. The Executor receives previous step results as context. To mitigate repeated execution, the Replanner filters the most recently attempted identical step and enforces a maximum of eight executions.

The first planning trace repeatedly attempted to summarize a paper whose full content was not available through the catalogue, eventually reaching `GraphRecursionError`. After adding prior-result context and retry limits, a metadata-based planning task completed successfully. This is evidence of a **tested fix for the specific failure mode**, not a general guarantee of termination under every possible state or prompt.

### Experiment: Stage 5 ReAct vs Stage 9 Planning

Eight multi-part requests were executed with each architecture (16 saved runs). All 16 graph invocations finished without an exception, but task completeness was assessed separately by manually examining the final answers.

| Metric                                 |      ReAct |  Planning |
| -------------------------------------- | ---------: | --------: |
| Requests executed                      |          8 |         8 |
| Complete final answers (strict review) | 8/8 (100%) | 6/8 (75%) |
| Tool calls                             |         27 |        19 |
| Total LLM tokens                       |     16,031 |    37,666 |
| Total latency                          |    31.11 s |   73.28 s |
| Average latency per request            |     3.89 s |    9.16 s |

Planning reduced tool calls by **29.6%** but used **135.0% more LLM tokens** and **135.6% more total latency**. This demonstrates that fewer external tool calls do not automatically mean better end-to-end efficiency.

**Observed quality failures:** In L03, Planning reported three papers in 2022 among the three named works, whereas the catalogue-wide total was four. This question is ambiguous; treating the count as limited to the named three papers would increase Planning completion to **7/8 (87.5%)**. In L08, Planning omitted the fourth 2022 catalogue paper, *FlashAttention*, from its final answer despite retrieving it in an intermediate step. L08 is incomplete under either interpretation.

**Case where Planning performed worse:** L08 required **1 tool call** with Planning versus **4** with ReAct, but Planning's final answer was incomplete and consumed more tokens (**2,527 vs 1,788**) and time (**5.73 vs 3.16 s**).

### Interpretation and limitations

For these bounded catalogue-metadata questions, direct ReAct was more reliable and efficient than the added planning workflow. Planning may prove more advantageous for genuinely dependent, lengthy or branching research tasks; this experiment does not establish that advantage. The 16 answers are single trials rather than replicated runs. Completion ratings are manual judgments from final answers, and L03 is reported with a sensitivity interpretation. Latency measurements depend on execution conditions, and token totals count LLM usage rather than all infrastructure costs.

The results motivate a complexity-aware architecture for Stage 10: use a direct agent for straightforward metadata tasks and reserve planning for tasks that genuinely require decomposition, execution, and revision.

### Evaluation artifacts

- `eval/stage09_comparison_results.json` — original raw experiment
- `eval/stage09_comparison_results_scored.json` — manual completion flags added non-destructively
- `eval/stage09_manual_review.csv` — per-answer evidence and reasons
- `eval/stage09_manual_review_summary.json` — summary and rubric
- `notes/stage09_evaluation_summary.md` — detailed analysis

Stage 9-specific safety tests previously passed (three tests). **A complete regression run across Stages 1–9 should be performed before creating the `stage-09` Git tag.**


---

## Stage 10: Hybrid Architecture

### Objective and implementation

Build a request-complexity router with structured output, choosing between Direct LLM, predictable compiled workflows (policy RAG or catalogue retrieval), and the Stage 9 planning subgraph. The parent graph retains user-specific long-term memory and shares a compatible state with its workflow/planner subgraphs. Four comparable system configurations were evaluated: Direct LLM, Workflow Only, Agent Only (Stage 5 ReAct), and Hybrid.

### Experiment and success evaluation

The fixed benchmark contained 30 requests, evenly distributed across simple, predictable and complex tasks. Each of the four architectures answered the same 30 requests, giving **120 executions**, with no runtime errors. A manual audit checked every saved answer against all explicitly requested fields, comparisons, calculations, and source citations. Importantly, runtime completion was **not** counted as task success unless the answer satisfied the requirements.

| Metric                          |    Direct LLM | Workflow Only |    Agent Only |        Hybrid |
| ------------------------------- | ------------: | ------------: | ------------: | ------------: |
| Task success                    | 10/30 (33.3%) | 10/30 (33.3%) | 25/30 (83.3%) | 27/30 (90.0%) |
| Simple successes                |         10/10 |          0/10 |         10/10 |         10/10 |
| Predictable successes           |          0/10 |         10/10 |          5/10 |         10/10 |
| Complex successes               |          0/10 |          0/10 |         10/10 |          7/10 |
| Total LLM tokens                |         7,949 |         4,088 |        39,381 |        65,560 |
| Total latency                   |       49.05 s |        8.03 s |       63.29 s |      165.08 s |
| Estimated LLM cost (total)      |     $0.009172 |     $0.002178 |     $0.021344 |     $0.035237 |
| LLM cost per successful request |     $0.000917 |     $0.000218 |     $0.000854 |     $0.001305 |

![Reliability versus estimated LLM cost](stage10_reliability_vs_cost.png)

The Hybrid achieved the highest observed success rate (**90.0%**, 27/30). Agent Only succeeded on **83.3%** (25/30) at a lower total estimated LLM cost (**$0.021344** versus **$0.035237**) and a lower cost per success (**$0.000854** versus **$0.001305**). Workflow Only was cheaper but covered only 10/30 tasks; many unsupported responses consumed zero LLM tokens without completing the request. All cost figures exclude embeddings and infrastructure.

### Reflection 1 — Where did the hybrid lose to a single architecture, and why?

The Hybrid lost to the ReAct Agent on several complex catalogue tasks. In C03 the planner spent 41.754 seconds without enumerating all four papers from 2022, whereas the ReAct Agent completed the answer in 3.779 seconds. In C08 it retrieved the right set of papers but gave the wrong first author for ReAct, and in C09 it misrouted an ordering task to a metadata-only workflow. These failures show that extra planning and routing stages can introduce synthesis or selection errors instead of improving reliability.

### Reflection 2 — What does a misroute cost in each direction?

Routing an overly complex request to a simple architecture can produce a quick but incomplete or inaccurate answer, such as C09's unsorted catalogue records or the ungrounded Direct LLM answers to policy-specific requests. Routing a simple or predictable request to a heavier architecture can preserve correctness but adds avoidable latency, LLM tokens, and monetary cost. The Hybrid's classifier also imposes overhead even when it eventually selects a zero-LLM deterministic catalogue lookup. Misrouting therefore carries either a quality cost (underpowered path) or an efficiency cost (overpowered path), and occasionally both.

### Conclusion and limitations

On this limited 30-question educational benchmark, Hybrid has the highest observed task success, but Agent Only offers the better cost/coverage trade-off among the broadly capable systems. A more efficient selector should reserve planning for tasks that actually require adaptive decomposition, and choose direct, deterministic workflow or ReAct as appropriate. These observations are based on a single run per prompt, an in-memory synthetic research corpus and estimated LLM-only costs; they do not establish broad statistical generalization.

Evidence: `eval/stage10_model_comparison.json`, `eval/stage10_model_comparison_scored.json`, `eval/stage10_manual_review_completed.csv`, `eval/stage10_review_summary.json`, and `notes/stage10_evaluation_summary.md`.
