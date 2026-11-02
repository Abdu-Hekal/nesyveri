#!/usr/bin/env python3
"""
Run the main experiment scripts (MNIST ε, MNIST extended).
Long MNIST $T$-scaling is separate: ``run_mnist_T_scaling_long.py`` (heavy).

Simplex-ablation outputs are generated separately (see ``run_simplex_assets.sh`` / ``generate_simplex_tables.py``).

Use --dry-run to generate placeholder LaTeX/CSV without invoking nesyveri.
Use --stream-output to print live nesyveri output while child scripts run.
Use --verbose to pass --verbose to nesyveri via child scripts.

Example:
  python experiments/run_all.py
  python experiments/run_all.py --dry-run
  python experiments/run_all.py --skip-mnist-ext
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = [
    ("run_mnist_main_eps.py", []),
    ("run_mnist_ext_main_eps.py", []),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the main experiment scripts (MNIST ε + MNIST-ext)")
    parser.add_argument("--dry-run", action="store_true", help="Pass --dry-run to each script")
    parser.add_argument(
        "--stream-output",
        action="store_true",
        help="Pass --stream-output to each script so nesyveri logs stream live",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Pass --verbose to each script so nesyveri runs with verbose logging",
    )
    parser.add_argument("--skip-mnist-eps", action="store_true")
    parser.add_argument("--skip-mnist-ext", action="store_true")
    args = parser.parse_args()

    skip = {
        "run_mnist_main_eps.py": args.skip_mnist_eps,
        "run_mnist_ext_main_eps.py": args.skip_mnist_ext,
    }

    for name, extra in SCRIPTS:
        if skip.get(name):
            print(f"Skipping {name}", flush=True)
            continue
        path = ROOT / "experiments" / name
        cmd = [sys.executable, str(path)]
        if args.dry_run:
            cmd.append("--dry-run")
        if args.stream_output:
            cmd.append("--stream-output")
        if args.verbose:
            cmd.append("--verbose")
        cmd.extend(extra)
        print(f"\n=== Running {name} ===", flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True)

    print("\nDone. Outputs under results/tables and results/figures.", flush=True)


if __name__ == "__main__":
    main()
