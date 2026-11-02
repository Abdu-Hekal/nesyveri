#!/usr/bin/env python3
r"""
Main table: MNIST, four variants × several ε (default random $T \in [3,10]$; optional
``--fixed-sequence-length`` via a generated YAML; see ``experiments/mnist_fixed_length_config.py``).

Outputs:
  results/tables/mnist_main_eps.csv
  results/tables/mnist_main_eps.tex
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running as script without package install
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments._common import (
    EPS_TABLE_FIELDS,
    MNIST_CONFIG,
    TABLES_DIR,
    build_eps_table_latex,
    empty_eps_row,
    ensure_out_dirs,
    main_variants,
    run_nesyveri,
    write_csv,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="MNIST main ε table")
    parser.add_argument("--epsilons", type=str, default="0.001,0.002,0.005,0.01")
    parser.add_argument("--num-sequences", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument(
        "--fixed-sequence-length",
        type=int,
        default=None,
        help="If set, fixes MNIST sequence length for all runs.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Write placeholder CSV/LaTeX without running nesyveri")
    parser.add_argument(
        "--stream-output",
        action="store_true",
        help="Stream nesyveri stdout/stderr live while each run executes",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Pass --verbose through to nesyveri",
    )
    args = parser.parse_args()

    ensure_out_dirs()
    epsilons = [float(x.strip()) for x in args.epsilons.split(",")]
    variants = main_variants()
    variant_names = [v.latex_name for v in variants]

    rows: list[dict] = []
    if args.dry_run:
        for v in variants:
            for e in epsilons:
                rows.append(empty_eps_row(v.latex_name, e, args.num_sequences))
    else:
        n = 0
        total = len(variants) * len(epsilons)
        for v in variants:
            for e in epsilons:
                n += 1
                print(f"[{n}/{total}] {v.latex_name} ε={e} ...", flush=True)
                r = run_nesyveri(
                    v,
                    config_path=MNIST_CONFIG,
                    epsilon=e,
                    num_sequences=args.num_sequences,
                    batch_size=args.batch_size,
                    fixed_sequence_length=args.fixed_sequence_length,
                    stream_output=args.stream_output,
                    verbose=args.verbose,
                )
                r["epsilon"] = e
                r["latex_name"] = v.latex_name
                rows.append(r)
                print(
                    f"    -> {r.get('verified_pct', 0):.1f}% in {r.get('time_sec', 0):.1f}s",
                    flush=True,
                )

    csv_path = TABLES_DIR / "mnist_main_eps.csv"
    tex_path = TABLES_DIR / "mnist_main_eps.tex"
    write_csv(csv_path, rows, EPS_TABLE_FIELDS)

    caption = (
        r"NeSyA-MNIST: certified fraction by variant and $\varepsilon$, stratified by label "
        r"(cells: $y{=}0$ \% / $y{=}1$ \% with wall time in parentheses) "
        f"($N{{=}}{args.num_sequences}$ sequences"
        + (f", fixed $T={args.fixed_sequence_length}$" if args.fixed_sequence_length else "")
        + ")."
    )
    tex = build_eps_table_latex(
        rows,
        epsilons,
        variant_names,
        caption,
        "tab:mnist-main-eps",
    )
    tex_path.write_text(tex, encoding="utf-8")
    print(f"Wrote {csv_path}\nWrote {tex_path}\n\\input{{tables/mnist_main_eps.tex}}")


if __name__ == "__main__":
    main()
