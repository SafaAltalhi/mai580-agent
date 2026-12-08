"""No model calls: check that the final CLI requires explicit execution."""
from pathlib import Path
import ast
import subprocess
import sys


def test_final_cli_has_explicit_execution_gate():
    source = Path(__file__).resolve().parents[1] / "run_final.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    assert any(isinstance(x, ast.FunctionDef) and x.name == "preflight" for x in tree.body)
    assert "--execute" in source.read_text(encoding="utf-8")


def test_final_cli_help_exits_without_running_agent():
    root = Path(__file__).resolve().parents[1]
    p = subprocess.run([sys.executable, str(root / "run_final.py"), "--help"],
                       cwd=root, capture_output=True, text=True)
    assert p.returncode == 0
    assert "--execute" in p.stdout
    assert "--check" in p.stdout
