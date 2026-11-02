#!/usr/bin/env python3
"""
Main table: MNIST extended (dim-3 latent / triplet symbols): baseline, CLG recursive,
CLG temporal-op × several ε (path-unroll omitted; memory on this slice).

Uses ``examples/MNIST_EXT/len_30_dim_3_10_states_3variate/system.yaml`` by default
(horizon $T{=}30$, ten-state automaton, triplet symbols). The ``only_test`` split has **600** sequences;
defaults are ``--num-sequences 100`` and ``--batch-size 4`` (use ``--num-sequences 600`` for the full split).
When ``num_sequences`` is below the split size, the loader draws a **label-balanced** random subset
(50/50 for $N{=}100$) with RNG seeded from ``data.args.seed`` / ``--seed``.

Outputs:
  results/tables/mnist_ext_main_eps.csv
  results/tables/mnist_ext_main_eps.tex
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments._common import (
    EPS_TABLE_FIELDS,
    MNIST_EXT_DIM3_CONFIG,
    TABLES_DIR,
    build_eps_table_latex,
    empty_eps_row,
    ensure_out_dirs,
    mnist_ext_variants,
    run_nesyveri,
    write_csv,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="MNIST extended (dim-3) main ε table")
    parser.add_argument(
        "--config",
        type=Path,
        default=MNIST_EXT_DIM3_CONFIG,
        help="NeSyA system.yaml (default: len_30_dim_3_10_states_3variate).",
    )
    parser.add_argument("--epsilons", type=str, default="0.0001,0.0002,0.0005,0.001")
    parser.add_argument(
        "--num-sequences",
        type=int,
        default=100,
        help="Sequences to verify (default 100; use 600 for full test split on the default config).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Batch size passed to nesyveri (default 4).",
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
    variants = mnist_ext_variants()
    variant_names = [v.latex_name for v in variants]
    config_path = args.config.resolve()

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
                    config_path=config_path,
                    epsilon=e,
                    num_sequences=args.num_sequences,
                    batch_size=args.batch_size,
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

    csv_path = TABLES_DIR / "mnist_ext_main_eps.csv"
    tex_path = TABLES_DIR / "mnist_ext_main_eps.tex"
    write_csv(csv_path, rows, EPS_TABLE_FIELDS)

    caption = (
        r"NeSyA-MNIST extended (triplet symbols per digit; $T{=}30$, ten-state automaton): "
        r"certified fraction by variant and $\varepsilon$, stratified by label "
        r"(cells: $y{=}0$ \% / $y{=}1$ \% with wall time in parentheses). "
        f"$N{{=}}{args.num_sequences}$ test sequences with class-balanced subsampling when $N$ is below the 600-sequence test split; batch size~$4$."
    )
    tex = build_eps_table_latex(
        rows,
        epsilons,
        variant_names,
        caption,
        "tab:mnist-ext-main-eps",
    )
    tex_path.write_text(tex, encoding="utf-8")
    print(f"Wrote {csv_path}\nWrote {tex_path}\n\\input{{tables/mnist_ext_main_eps.tex}}")


if __name__ == "__main__":
    main()
