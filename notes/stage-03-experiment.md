# Stage 03 — Conditional Routing Experiment

## Project

AI Research Assistant

## Objective

Evaluate whether a structured-output classifier correctly
routes research questions to their intended categories.

## Classification Categories

- paper_info
- paper_comparison
- ai_concept
- research_methods
- other

## Experimental Design

Twenty manually labeled requests were prepared, with four
questions assigned to each category.

Two classifier configurations were evaluated using the same
20 requests:

- Baseline: Original category descriptions
- V2: Refined descriptions and disambiguation guidance

Routing accuracy and confusion matrices were recorded.

## Results

| Metric                    | Baseline | Revised V2 |
| ------------------------- | -------: | ---------: |
| Total requests            |       20 |         20 |
| Correct classifications   |       20 |         20 |
| Incorrect classifications |        0 |          0 |
| Routing accuracy          |     100% |       100% |

Both classifiers produced identical confusion matrices,
with four correct predictions for each category and zero
off-diagonal errors.

## Interpretation

Both classifier configurations correctly classified all
20 requests. Refining the category descriptions maintained
accuracy but did not produce a measurable improvement.

The dataset contained relatively clear examples of each
intent. Therefore, the results do not establish how well
the classifier handles ambiguous or multi-intent requests.

## Reflection 1

### Why is a structured-output classifier safer than asking the model to write the label?

Structured output requires the model's response to follow
a predefined schema with a fixed set of valid labels.
This reduces the risk of the routing function receiving
unexpected free-form text or an invalid category.
The resulting label can be mapped directly to an existing
LangGraph node.
However, schema validation does not guarantee that the
selected category is semantically correct.

## Reflection 2

### Which requests belong to two intents? What should the router do with them?

Some research questions naturally overlap categories.
For example, "Compare the evaluation methodologies used
in the BERT and GPT papers" involves both paper_comparison
and research_methods.
The current router should identify the user's primary
objective and choose the most appropriate single category.
If the request contains multiple distinct tasks, a future
system could separate them or ask for clarification.

## Limitations

- Only 20 manually labeled questions were evaluated.
- The dataset contained mostly unambiguous questions.
- Each classifier was evaluated once per question.
- No independent challenging test set was evaluated.
- Classification accuracy does not measure answer accuracy.

## Conclusion

Stage 3 successfully introduced structured-output intent
classification and conditional routing.

Both the baseline and revised classifiers achieved 100%
routing accuracy on the selected dataset, with no measured
improvement following the description changes.

Further evaluation using ambiguous and multi-intent requests
is recommended before drawing broader conclusions.
