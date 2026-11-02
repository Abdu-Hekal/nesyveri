#!/usr/bin/env python3
"""
MNIST scaling in sequence length T: four variants at fixed ε, at discrete T values (default step 2).

Default grid: T ∈ {4,6,8,10,12,14,16,18,20} (nine points × four variants).

Writes:
  results/figures/data/mnist_T_scaling_long.json
  results/figures/gen/mnist_T_scaling_long.pdf
  results/figures/mnist_T_scaling_long.tex

Not included in run_all.py by default (many verification runs).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments._common import (
    FIG_DATA_DIR,
    FIG_GEN_DIR,
    FIGURES_DIR,
    MNIST_CONFIG,
    ensure_out_dirs,
    main_variants,
    run_nesyveri,
)
from experiments.fig_mnist_t_scaling import (
    ARTIFACT_LONG,
    pack_payload,
    render_mnist_t_scaling,
)

DEFAULT_T_VALUES = "4,6,8,10,12,14,16,18,20"


def _parse_t_values(s: str) -> list[int]:
    out: list[int] = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        t = int(part)
        if t < 3:
            print(f"Warning: T={t} is below minimum 3 for generate_mnist_sequences; skipping.", file=sys.stderr)
            continue
        out.append(t)
    return sorted(set(out))


def main() -> None:
    parser = argparse.ArgumentParser(description="MNIST T scaling figure (discrete T grid, default step 2 up to 20)")
    parser.add_argument("--epsilon", type=float, default=0.005)
    parser.add_argument(
        "--t-values",
        type=str,
        default=DEFAULT_T_VALUES,
        help=f"Comma-separated sequence lengths (default: {DEFAULT_T_VALUES})",
    )
    parser.add_argument("--num-sequences", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--dry-run", action="store_true")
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

    t_values = _parse_t_values(args.t_values)
    if not t_values:
        print("No valid T values after parsing --t-values", file=sys.stderr)
        sys.exit(1)

    ensure_out_dirs()
    variants = main_variants()

    rows: list[dict] = []
    if args.dry_run:
        for v in variants:
            for t in t_values:
                rows.append(
                    {
                        "latex_name": v.latex_name,
                        "T": t,
                        "epsilon": args.epsilon,
                        "verified_pct": 0.0,
                        "time_sec": 0.0,
                        "success": True,
                        "error": "",
                    }
                )
    else:
        n = 0
        total = len(variants) * len(t_values)
        for v in variants:
            for t in t_values:
                n += 1
                print(f"[{n}/{total}] {v.latex_name} T={t} ε={args.epsilon} ...", flush=True)
                r = run_nesyveri(
                    v,
                    config_path=MNIST_CONFIG,
                    epsilon=args.epsilon,
                    num_sequences=args.num_sequences,
                    batch_size=args.batch_size,
                    fixed_sequence_length=t,
                    stream_output=args.stream_output,
                    verbose=args.verbose,
                )
                rows.append(
                    {
                        "latex_name": v.latex_name,
                        "T": t,
                        "epsilon": args.epsilon,
                        "verified_pct": r.get("verified_pct", 0.0),
                        "time_sec": r.get("time_sec", 0.0),
                        "verified": r.get("verified", 0),
                        "total": r.get("total", args.num_sequences),
                        "success": r.get("success", False),
                        "error": r.get("error", ""),
                    }
                )
                print(f"    -> {rows[-1]['verified_pct']:.1f}%", flush=True)

    payload = pack_payload(
        args.epsilon,
        args.num_sequences,
        rows,
        t_min=min(t_values),
        t_max=max(t_values),
        t_values=t_values,
        artifact=ARTIFACT_LONG,
    )
    json_path = FIG_DATA_DIR / "mnist_T_scaling_long.json"
    has_pdf = render_mnist_t_scaling(
        payload,
        json_path=json_path,
        write_data_files=True,
        artifact=ARTIFACT_LONG,
    )

    print(f"Wrote {json_path}")
    print(f"Wrote {FIG_DATA_DIR / 'mnist_T_scaling_long.csv'}")
    print(f"Wrote {FIGURES_DIR / 'mnist_T_scaling_long.tex'}")
    if has_pdf:
        print(f"Wrote {FIG_GEN_DIR / 'mnist_T_scaling_long.pdf'}")
    print(r"\input{figures/mnist_T_scaling_long.tex}")
    print("\nTip: replot only: python experiments/render_figures.py --only mnist_T_scaling_long")


if __name__ == "__main__":
    main()
