"""Smoke test for the verification path: --method e2e --logits.

Runs the MNIST e2e CLG temporal-op variant on 3 sequences and asserts that
all 3 are certified at eps=0.001 (well within the certified range on
NeSyA-MNIST).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _run_cli(*extra: str) -> dict:
    cmd = [
        sys.executable, str(ROOT / "nesyveri.py"),
        "--config", str(ROOT / "examples/MNIST/system.yaml"),
        "--epsilon", "0.001",
        "--method", "e2e", "--logits", "--clg",
        "--num-sequences", "3", "--batch-size", "3",
        "--experiment-json",
        *extra,
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=ROOT)
    json_lines = [ln for ln in out.stdout.splitlines() if ln.startswith("{")]
    assert json_lines, f"no JSON output:\n{out.stdout}\n---\n{out.stderr}"
    return json.loads(json_lines[-1])


def test_mnist_e2e_clg_temporal():
    res = _run_cli("--temporal")
    assert res["total"] == 3
    assert res["verified"] == 3, f"expected all 3 certified, got {res}"


def test_mnist_e2e_clg_recursive():
    res = _run_cli()
    assert res["total"] == 3
    assert res["verified"] == 3, f"expected all 3 certified, got {res}"
