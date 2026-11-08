# Stage 10 evaluation package — use with `mai580-agent`

This package contains a reviewed 120-answer scoring audit and an English Stage 10 progress section. It **does not** contain any revised model runs or API requests.

Copy package `eval/` files into your repository `eval/` folder and package `notes/` files into your `notes/` folder. Preserve your existing `eval/stage10_model_comparison.json` as the unmodified original. Open `notes/stage10_m2_progress_section.md` and **append** its content to the end of `notes/m2-progress.md`; do not replace existing Stage 6–9 content.

Review the CSV or JSON before committing, especially the notes on strict source citation for simulated policies and the three Hybrid failures C03, C08 and C09. Task success is a manual content judgment, not inferred from `FINISHED`.

Run `python -m pytest tests/ -q` after incorporating files. Audit your `git status` and do not stage ZIPs, `.env`, or `.vscode/`.
