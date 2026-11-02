#!/usr/bin/env python3
r"""
Main table: CAVIAR, three variants × four ε.

CAVIAR uses per-sequence target accepting state (the silver state at the
final downsampled frame).  Auto_LiRPA's monolithic CROWN captures the
accepting mask as a constant in the BoundedModule trace, so verification
runs ``--batch-size 1`` and rebuilds the BoundedModule per sequence
(handled in ``src/verification/engine.py``).  ``--crown-batch-size``
chunks the spec-dim CROWN backward to keep peak memory below 16 GB on
the longest sequence (T_ds = 43 at stride 25).

Path-unroll is dropped. At T_ds = 43 the path enumeration blows up.

Outputs:
  results/tables/caviar_main_eps.csv
  results/tables/caviar_main_eps.tex
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments._common import (
    CAVIAR_CONFIG,
    EPS_TABLE_FIELDS,
    TABLES_DIR,
    build_eps_table_latex_unstratified,
    caviar_variants,
    empty_eps_row,
    ensure_out_dirs,
    run_nesyveri,
    write_csv,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="CAVIAR main ε table")
    parser.add_argument("--epsilons", type=str, default="2e-5,5e-5,1e-4,2e-4")
    parser.add_argument(
        "--num-sequences",
        type=int,
        default=17,
        help="Total CAVIAR clips loaded.  All clips passing the model's "
             "argmax-matches-target filter are verified; remainder are "
             "dropped pre-verification.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="CAVIAR uses per-sequence accepting masks; auto_LiRPA monolithic "
             "rebuilds the BoundedModule per sequence, so batch size must "
             "be 1.",
    )
    parser.add_argument(
        "--crown-batch-size",
        type=int,
        default=32,
        help="Spec-dim chunking for CROWN backward.  Identical bounds, "
             "lower peak memory.  Required to fit T_ds=43 on a 16 GB GPU; "
             "default 32 has been verified to fit.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write placeholder CSV/LaTeX without running nesyveri",
    )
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

    if args.batch_size != 1:
        raise ValueError(
            "CAVIAR requires --batch-size 1 (per-sequence accepting masks)."
        )

    ensure_out_dirs()
    epsilons = [float(x.strip()) for x in args.epsilons.split(",")]
    variants = caviar_variants()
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
                    config_path=CAVIAR_CONFIG,
                    epsilon=e,
                    num_sequences=args.num_sequences,
                    batch_size=args.batch_size,
                    crown_batch_size=args.crown_batch_size,
                    stream_output=args.stream_output,
                    verbose=args.verbose,
                )
                r["epsilon"] = e
                r["latex_name"] = v.latex_name
                rows.append(r)
                v_n = int(r.get("verified", 0))
                t_n = int(r.get("total", 0))
                pct = float(r.get("verified_pct", 0.0))
                print(
                    f"    -> {v_n}/{t_n} ({pct:.1f}%) in {r.get('time_sec', 0):.1f}s",
                    flush=True,
                )

    csv_path = TABLES_DIR / "caviar_main_eps.csv"
    tex_path = TABLES_DIR / "caviar_main_eps.tex"
    write_csv(csv_path, rows, EPS_TABLE_FIELDS)

    caption = (
        r"CAVIAR (stride 25): certified count by variant and $\varepsilon$.  "
        r"Each sequence's claim is $P(\mathrm{state}[T_{\mathrm{ds}}]\!=\!c^\star_i) \!>\! 0.5$ "
        r"under $L_\infty$ perturbation, with $c^\star_i$ the symbolic ground-truth "
        r"final state.  Cells: ``verified/total ($\%$, wall time)'' "
        r"on the sequences passing the clean prediction filter "
        r"$P(\mathrm{state}[T_{\mathrm{ds}}]\!=\!c^\star_i) \!>\! 0.5$."
    )
    tex = build_eps_table_latex_unstratified(
        rows,
        epsilons,
        variant_names,
        caption,
        "tab:caviar-main-eps",
    )
    tex_path.write_text(tex, encoding="utf-8")
    print(f"Wrote {csv_path}\nWrote {tex_path}\n\\input{{tables/caviar_main_eps.tex}}")


if __name__ == "__main__":
    main()
