# Stage 8 evaluation deliverables

Extract this ZIP into the **root** of your existing `mai580-agent` repository.
It contains **new filenames only** and does not replace `eval/stage08_model_comparison.json` or the original experiment code.

- `eval/stage08_citation_audit.json`: 45-row machine-readable citation-parser audit.
- `eval/stage08_manual_evaluation.json`: reviewer rubric, 45 manual judgments, totals, limitations.
- `eval/stage08_manual_review_completed.csv`: editable review of all 45 answers.
- `notes/stage08_evaluation_summary.md`: English evaluation appendix ready to reference or paste into `notes/m2-progress.md`.
- `stage08_audit_citations.py`: optional offline reproducibility script. Run in the repository root via `python stage08_audit_citations.py`; it writes `eval/stage08_citation_audit.json` without querying OpenAI or modifying the original answers.

Important: This is a manual *source-level* review, not an independently verified per-retrieved-chunk groundedness score. The 12 corpus documents are educational simulations, not official university policies.
