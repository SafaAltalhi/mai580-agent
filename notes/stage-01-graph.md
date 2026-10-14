
# Stage 01 — LangGraph Architecture

## Graph Diagram

Generated using `build_graph().get_graph().draw_mermaid()`.

```mermaid
graph TD
    __start__([START]) --> model[model]
    model --> __end__([END])
```

## Architecture Explanation

- **START:** Entry point of the application.
- **model:** Calls the language model through `call_model()`.
- **END:** Terminates the graph after the model responds.
- **State:** Stores the user message and model response.
- **Reducer:** `add_messages` incorporates the new response into the message list.

## Current Limitations

This Stage 1 graph contains one LLM node. It has no tools, retrieval, conditional routing, or persistent memory. These capabilities will be introduced progressively in subsequent stages.
