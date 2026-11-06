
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
