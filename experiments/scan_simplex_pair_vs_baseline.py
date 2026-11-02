#!/usr/bin/env python3
"""
Paired baseline vs treatment run for the ECDF / ladder plots.

Writes CSV columns ``simp_lb``, ``simp_ub``, ``delta_*``, etc., for
``render_simplex_ecdf_grid.py``.

Example::

  PYTHONPATH=. python experiments/scan_simplex_pair_vs_baseline.py \\
    --variant trans --epsilon 0.01 --num-sequences 2000 --batch-size 100 \\
    --csv experiments/logs/simplex_pair_trans_eps0.01.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

_SCR = Path(__file__).resolve().parent
if str(_SCR) not in sys.path:
    sys.path.insert(0, str(_SCR))

from compare_simplex_verbose import parse_verbose_bounds, run_once  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent

LOG_HALF = math.log(0.5)


def verified_log(label: int, lb: float, ub: float) -> bool:
    if label == 1:
        return lb > LOG_HALF
    return ub < LOG_HALF


def benefit_score(label: int, delta_lb: float, delta_ub: float) -> float:
    if label == 0:
        return -delta_ub
    return delta_lb


# treatment flags appended after --verbose (baseline has none)
VARIANT_EXTRA: dict[str, list[str]] = {
    "trans": ["--trans-simplex"],
    "state": ["--state-simplex"],
    "state_trans": ["--state-simplex", "--trans-simplex"],
    "state_trans_bidir": [
        "--state-simplex",
        "--trans-simplex",
        "--trans-simplex-bidir",
    ],
}


def main() -> None:
    p = argparse.ArgumentParser(description="Baseline vs simplex variant: paired CSV for the ECDF plots")
    p.add_argument(
        "--variant",
        type=str,
        required=True,
        choices=sorted(VARIANT_EXTRA.keys()),
    )
    p.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "examples" / "MNIST" / "system.yaml"),
    )
    p.add_argument("--num-sequences", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=100)
    p.add_argument("--epsilon", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--csv", type=str, required=True, help="Output CSV path")
    p.add_argument(
        "--no-stream",
        action="store_true",
        help="Do not stream nesyveri stdout (buffer until complete)",
    )
    args = p.parse_args()
    config = Path(args.config).resolve()
    extra = VARIANT_EXTRA[args.variant]
    stream = not args.no_stream

    print(
        f"[scan_pair] variant={args.variant} baseline vs treatment | "
        f"N={args.num_sequences} batch={args.batch_size} ε={args.epsilon} seed={args.seed}",
        flush=True,
    )
    print(f"[scan_pair] treatment flags: {extra}", flush=True)

    print("[scan_pair] baseline ...", flush=True)
    out0, code0, t0 = run_once(
        config=config,
        epsilon=args.epsilon,
        num_sequences=args.num_sequences,
        batch_size=args.batch_size,
        seed=args.seed,
        simplex=False,
        simplex_iter=1,
        stream_output=stream,
        extra_flags=None,
    )
    base_rows, e0 = parse_verbose_bounds(out0)
    for e in e0:
        print(f"[scan_pair] warn baseline: {e}", file=sys.stderr)

    print("[scan_pair] treatment ...", flush=True)
    out1, code1, t1 = run_once(
        config=config,
        epsilon=args.epsilon,
        num_sequences=args.num_sequences,
        batch_size=args.batch_size,
        seed=args.seed,
        simplex=False,
        simplex_iter=1,
        stream_output=stream,
        extra_flags=extra,
    )
    simp_rows, e1 = parse_verbose_bounds(out1)
    for e in e1:
        print(f"[scan_pair] warn treatment: {e}", file=sys.stderr)

    by0 = {r["seq"]: r for r in base_rows}
    by1 = {r["seq"]: r for r in simp_rows}
    rows_out: list[dict] = []

    for s in sorted(set(by0.keys()) & set(by1.keys())):
        a, b = by0[s], by1[s]
        if a["label"] != b["label"]:
            continue
        lbl = a["label"]
        dlb = b["lb"] - a["lb"]
        dub = b["ub"] - a["ub"]
        vb = verified_log(lbl, a["lb"], a["ub"])
        vs = verified_log(lbl, b["lb"], b["ub"])
        sc = benefit_score(lbl, dlb, dub)
        rows_out.append(
            {
                "seq": s,
                "label": lbl,
                "base_lb": a["lb"],
                "base_ub": a["ub"],
                "simp_lb": b["lb"],
                "simp_ub": b["ub"],
                "delta_lb": dlb,
                "delta_ub": dub,
                "verified_baseline": vb,
                "verified_simplex": vs,
                "cert_flip": vb != vs,
                "benefit_score": sc,
            }
        )

    rows_out.sort(key=lambda r: (-r["benefit_score"], -abs(r["delta_ub"]), -abs(r["delta_lb"])))

    cp = Path(args.csv)
    cp.parent.mkdir(parents=True, exist_ok=True)
    if rows_out:
        keys = list(rows_out[0].keys())
        with open(cp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for row in rows_out:
                w.writerow(row)
    else:
        cp.write_text("", encoding="utf-8")

    print(
        f"[scan_pair] Wrote {cp} ({len(rows_out)} rows) | "
        f"baseline {t0:.1f}s exit={code0} | treatment {t1:.1f}s exit={code1}",
        flush=True,
    )


if __name__ == "__main__":
    main()
