"""
Fixed-length MNIST system YAML generation.

When experiments need a fixed sequence length T, we write a small YAML derived from
``examples/MNIST/system.yaml`` with ``data.args.fixed_sequence_length: T``.
The general ``nesyveri.py`` CLI does not expose this; only the experiment scripts use these files.
"""

from __future__ import annotations

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MNIST_SYSTEM_BASE = PROJECT_ROOT / "examples" / "MNIST" / "system.yaml"
GENERATED_DIR = Path(__file__).resolve().parent / "generated"


def mnist_config_with_fixed_sequence_length(fixed_sequence_length: int) -> Path:
    """Return path to a generated YAML; same base as ``system.yaml`` plus fixed sequence length."""
    if fixed_sequence_length < 3:
        raise ValueError("fixed_sequence_length must be >= 3")

    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    with open(MNIST_SYSTEM_BASE, encoding="utf-8") as f:
        data = yaml.safe_load(f)

    data.setdefault("data", {}).setdefault("args", {})
    data["data"]["args"]["fixed_sequence_length"] = int(fixed_sequence_length)

    out = GENERATED_DIR / f"mnist_system_fixed_T_{fixed_sequence_length}.yaml"
    with open(out, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, default_flow_style=False, allow_unicode=True)
    return out
