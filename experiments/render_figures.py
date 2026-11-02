#!/usr/bin/env python3
"""
Regenerate figure PDFs and LaTeX wrappers from saved data under results/figures/data/
without re-running verification.

Usage:
  python experiments/render_figures.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments._common import FIG_DATA_DIR
from experiments.fig_mnist_t_scaling import render_mnist_t_scaling_long_from_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Render figures from saved JSON/CSV data")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Override results/figures/data (default: project results/figures/data)",
    )
    args = parser.parse_args()

    long_json = (args.data_dir / "mnist_T_scaling_long.json") if args.data_dir is not None else None
    path_check = long_json if long_json is not None else FIG_DATA_DIR / "mnist_T_scaling_long.json"
    if path_check.is_file():
        has_pdf = render_mnist_t_scaling_long_from_file(long_json)
        print(f"mnist_T_scaling_long: PDF={'yes' if has_pdf else 'no (install matplotlib)'}")
        print(
            "Updated: results/figures/gen/mnist_T_scaling_long.pdf (two panels + shared legend), "
            "results/figures/mnist_T_scaling_long.tex"
        )
    else:
        print(
            "mnist_T_scaling_long: skipped (no mnist_T_scaling_long.json; run experiments/run_mnist_T_scaling_long.py)",
            flush=True,
        )

    print("Done.")


if __name__ == "__main__":
    main()
