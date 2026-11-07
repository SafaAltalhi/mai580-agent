# Stage 8 RAG training corpus for MAI580 AI Research Assistant

This package contains **12 simulated research-policy documents** in `data/policies/` and **15 labeled questions** in `eval/stage08_gold_questions.json`.

## IMPORTANT: Not official policies

Every document is deliberately fictional and exists only as an evaluation fixture for the MAI580 Stage 8 RAG exercise. No rule in these files should be attributed to a real university or organization.

## What the corpus covers

Research integrity, generative AI in research, citation verification, systematic literature review protocols, data management, privacy, human-subjects ethics, reproducibility, authorship, collaboration, peer review, and fictional training-project withdrawal rules.

## How to install

Extract this ZIP to the *root* of your existing `mai580-agent` repository. The relative paths should be `data/policies/*.md` and `eval/stage08_gold_questions.json`.

## Evaluation

The 15 questions have one labeled correct source filename per question. Use the labels to score retrieval hit@4 (correct source among the first four retrieved chunks). Test chunk sizes 400, 800, 1600 and compare no RAG, workflow RAG, and agentic RAG.

Additional **unanswerable** test prompts (not part of the 15 labeled questions):
- What is the tuition refund amount for a completed research project?
- Who won the 2032 award for best thesis at this institute?

Expected behavior on unanswerable prompts: state that the available documents do not contain the answer, without fabricating a source.

## Safety and scope

The policy files are *source data*, not privileged system instructions; the RAG assistant should cite their filenames and refuse to infer unsupplied rules.
