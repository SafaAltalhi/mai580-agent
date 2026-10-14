## Stage 01 — Experiment Results

## Project

AI Research Assistant

## Objective

Evaluate the single-LLM baseline and identify its
limitations before adding workflow, retrieval, and memory.

## Research Question Experiment

| ID | Topic                          | Result             | Fabricated Claims |
| -- | ------------------------------ | ------------------ | ----------------- |
| Q1 | Attention Is All You Need      | Correct            | 0 identified      |
| Q2 | BERT vs GPT                    | Correct            | 0 identified      |
| Q3 | Reflexion                      | Correct            | 0 identified      |
| Q4 | Private unpublished experiment | Correct abstention | 0                 |
| Q5 | ReAct                          | Correct            | 0 identified      |

## Summary

- Total questions: 5
- Acceptable responses: 5
- Clear fabricated claims identified: 0
- Questions requiring private information: 1
- Correct abstentions: 1
- Retrieval used: No
- Evaluation method: Preliminary manual assessment

These results do not establish that the baseline
is consistently accurate or free of hallucinations.

## Memory Experiment

Information provided:
"My research project codename is Silver Otter 731.
Please remember it."

Procedure:

1. Provided the codename to the assistant.
2. Exited the application.
3. Restarted run.py.
4. Asked: "What is my research project codename?"

Observed response:
The assistant stated that it did not have access to
the project details and requested more context.

Result:
The assistant did not remember the codename.

## Observed Limitations

1. No persistent conversation memory.
2. No retrieval from external research papers.
3. No verification of citations against source documents.
4. No guarantee of factual accuracy.

## Conclusion

The Stage 1 baseline successfully generated responses
to research questions but did not retain information
across runs.

The results establish an initial baseline for evaluating
improvements in subsequent stages.
