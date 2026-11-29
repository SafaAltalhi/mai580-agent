"""Create a clean Stage-10 fix experiment without changing frozen baselines.

Run from the MAI580 main repository: python stage13_prepare_fix.py
No API calls. Refuses to overwrite existing worktrees or dirty files.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TREE = ROOT.parent / "mai580-stage10-fix"
SOURCE = TREE / "app" / "catalogue_workflow.py"
FORMATTER_SOURCE = ROOT / "eval" / "stage13_catalogue_answer.py"
FORMATTER_DEST = TREE / "app" / "stage13_catalogue_answer.py"
MAIN_EVAL = ROOT / "eval" / "run_eval.py"
FIX_EVAL = ROOT / "eval" / "run_eval_stage10_fix.py"


def command(*args: str, cwd: Path = ROOT) -> str:
    proc = subprocess.run(args, cwd=cwd, text=True, capture_output=True, check=True)
    return proc.stdout.strip()


def modify_once(source: str, old: str, new: str, name: str) -> str:
    actual = source.count(old)
    if actual != 1:
        raise RuntimeError(f"{name}: expected exactly one insertion anchor, found {actual}. No file overwritten.")
    return source.replace(old, new, 1)


def render_catalogue_patch(code: str) -> str:
    # Only replace the final successful-results join; error/no-identifier paths stay untouched.
    old = '"\\n\\n".join(results)'
    code = modify_once(
        code,
        old,
        'format_catalogue_answer(question, results)',
        'catalogue_lookup final-result format',
    )
    # Insert just after the standard imports (idempotent across a pristine worktree).
    if "from app.stage13_catalogue_answer import format_catalogue_answer" in code:
        raise RuntimeError("Formatter already imported: refusing to patch twice")
    lines = code.splitlines(keepends=True)
    last_import = None
    for i, line in enumerate(lines):
        if line.startswith('from app.') or line.startswith('import json'):
            last_import = i
    if last_import is None:
        raise RuntimeError("Can't locate insertion point for formatter import")
    lines.insert(last_import + 1, "from app.stage13_catalogue_answer import format_catalogue_answer\n")
    return "".join(lines)


def render_eval_runner(code: str) -> str:
    code = modify_once(
        code,
        'VERSIONS = ("stage-03", "stage-05", "stage-10")',
        'VERSIONS = ("stage-03", "stage-05", "stage-10", "stage-10-fix")',
        'eval version tuple',
    )
    code = modify_once(
        code,
        '"stage-10": ROOT.parent / "mai580-stage10",',
        '"stage-10": ROOT.parent / "mai580-stage10",\n    "stage-10-fix": ROOT.parent / "mai580-stage10-fix",',
        'eval worktree mapping',
    )
    code = modify_once(
        code,
        '"stage-10": ROOT.parent / "mai580-eval-10-env",',
        '"stage-10": ROOT.parent / "mai580-eval-10-env",\n    "stage-10-fix": ROOT.parent / "mai580-eval-10-env",',
        'eval venv mapping',
    )
    code = modify_once(
        code,
        'route = observed_stage10_route(result) if version == "stage-10" else None',
        'route = observed_stage10_route(result) if version in {"stage-10", "stage-10-fix"} else None',
        'eval trajectory route',
    )
    code = modify_once(
        code,
        'expected = case.get("expected_route_stage10") if version == "stage-10" else None',
        'expected = case.get("expected_route_stage10") if version in {"stage-10", "stage-10-fix"} else None',
        'eval expected route',
    )
    code = modify_once(
        code,
        'elif version == "stage-10":',
        'elif version in {"stage-10", "stage-10-fix"}:',
        'eval graph builder',
    )
    code = modify_once(
        code,
        'if version == "stage-10":',
        'if version in {"stage-10", "stage-10-fix"}:',
        'eval graph context',
    )
    return code


def main() -> None:
    if not (ROOT / '.git').exists():
        raise SystemExit('Run this script from the original MAI580 repository root.')
    if not FORMATTER_SOURCE.is_file() or not MAIN_EVAL.is_file():
        raise SystemExit('Missing eval/stage13_catalogue_answer.py or eval/run_eval.py')
    base = command('git', 'rev-parse', 'stage-10^{}')
    if TREE.exists():
        if not (TREE / '.git').is_file():
            raise SystemExit(f'Target folder already exists and is not a Git worktree: {TREE}')
        head = command('git', 'rev-parse', 'HEAD', cwd=TREE)
        dirty = command('git', 'status', '--porcelain', cwd=TREE)
        if dirty or head != base:
            raise SystemExit('Existing fix worktree is modified or at an unexpected commit; refusing to overwrite it.')
    else:
        print('Creating isolated Stage-10 fix worktree (original stage-10 unchanged).')
        command('git', 'worktree', 'add', '--detach', str(TREE), 'stage-10')
    base_source = SOURCE.read_text(encoding='utf-8')
    eval_source = MAIN_EVAL.read_text(encoding='utf-8')
    patched = render_catalogue_patch(base_source)
    patched_runner = render_eval_runner(eval_source)
    if FIX_EVAL.exists() and FIX_EVAL.read_text(encoding='utf-8') != patched_runner:
        raise SystemExit(f'{FIX_EVAL} differs from the reviewed runner. Refusing to overwrite.')
    SOURCE.write_text(patched, encoding='utf-8')
    FORMATTER_DEST.write_bytes(FORMATTER_SOURCE.read_bytes())
    if not FIX_EVAL.exists():
        FIX_EVAL.write_text(patched_runner, encoding='utf-8')
    print('Prepared isolated fix experiment:')
    print('  Worktree:', TREE)
    print('  New formatter:', FORMATTER_DEST)
    print('  Evaluation runner:', FIX_EVAL)
    print('  Historical baseline tree:', ROOT.parent / 'mai580-stage10', '(untouched)')
    print('  Current main app files: untouched')


if __name__ == '__main__':
    main()
