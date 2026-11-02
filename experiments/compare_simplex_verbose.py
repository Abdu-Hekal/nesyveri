#!/usr/bin/env python3
"""
Compare **verbose** log-space bounds with **transition simplex** **off** vs **on**
on the same stack: contrastive gap + **fused temporal DP** (`--logits --temporal`).

This matches the simplex-ablation stack (CLG temporal-op; same flags as ``scan_simplex_pair_vs_baseline.py``):
baseline vs ``--trans-simplex`` (optional ``--trans-simplex-iter``; default matches ``nesyveri.py``).

**When simplex can matter:** BoundTemporalDP applies `tighten_simplex_bounds` inside the
fused op when `--trans-simplex` is enabled. If you use recursive mode without `--temporal`,
behavior differs; this script targets the **temporal-op** path by default.

Example (default MNIST):

  PYTHONPATH=. python -u experiments/compare_simplex_verbose.py \\
    --num-sequences 15 --batch-size 1 --epsilon 0.01

MNIST extended (dim-3, longer T) if default shows no |Δ|:

  PYTHONPATH=. python -u experiments/compare_simplex_verbose.py \\
    --config examples/MNIST_EXT/len_30_dim_3_10_states_3variate/system.yaml \\
    --num-sequences 6 --batch-size 1 --epsilon 0.01
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NESYVERI = PROJECT_ROOT / "nesyveri.py"

# VerboseLogger prints (possibly with Rich markup); strip ANSI escapes for parsing.
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

SEQ_RE = re.compile(
    r"Sequence\s+(\d+)/(\d+)\s+\|\s+Time:[^|]*\|\s+Label:\s*(\d+)",
    re.IGNORECASE,
)
BOUNDS_RE = re.compile(
    r"Bounds:\s*lb\s*=\s*([-\deE+.]+)\s*,\s*ub\s*=\s*([-\deE+.]+)",
    re.IGNORECASE,
)


def strip_ansi(s: str) -> str:
    return ANSI_RE.sub("", s)


def parse_verbose_bounds(text: str) -> tuple[list[dict], list[str]]:
    """
    Pair each Sequence header with the next Bounds line (in order).
    Returns (rows, errors).
    """
    lines = strip_ansi(text).splitlines()
    rows: list[dict] = []
    errors: list[str] = []
    pending: dict | None = None

    for raw in lines:
        line = raw.strip()
        m_seq = SEQ_RE.search(line)
        if m_seq:
            if pending is not None:
                errors.append(f"Sequence {pending['seq']} without following Bounds line")
            cur = int(m_seq.group(1))
            total = int(m_seq.group(2))
            label = int(m_seq.group(3))
            pending = {"seq": cur, "total": total, "label": label}
            continue
        m_b = BOUNDS_RE.search(line)
        if m_b and pending is not None:
            lb = float(m_b.group(1))
            ub = float(m_b.group(2))
            rows.append(
                {
                    "seq": pending["seq"],
                    "total": pending["total"],
                    "label": pending["label"],
                    "lb": lb,
                    "ub": ub,
                }
            )
            pending = None

    if pending is not None:
        errors.append(f"Trailing Sequence {pending['seq']} without Bounds line")

    return rows, errors


def finite_or_nan(x: float) -> float:
    return x if math.isfinite(x) else float("nan")


def run_once(
    *,
    config: Path,
    epsilon: float,
    num_sequences: int,
    batch_size: int,
    seed: int,
    simplex: bool,
    simplex_iter: int,
    simplex_bidir: bool = False,
    stream_output: bool = False,
    extra_flags: list[str] | None = None,
) -> tuple[str, int, float]:
    """
    Invoke ``nesyveri.py`` once. If ``stream_output`` is True, copy child stdout+stderr
    to this process's stdout line-by-line while collecting the full string for parsing.

    If ``extra_flags`` is non-empty, it replaces automatic ``--trans-simplex`` handling:
    those tokens are appended after ``--verbose`` (e.g. ``["--state-simplex", "--trans-simplex"]``).
    """
    cmd = [
        sys.executable,
        str(NESYVERI),
        "--config",
        str(config),
        "--epsilon",
        str(epsilon),
        "--method",
        "e2e",
        "--num-sequences",
        str(num_sequences),
        "--batch-size",
        str(batch_size),
        "--seed",
        str(seed),
        "--logits",
        "--temporal",
        "--verbose",
    ]
    if extra_flags:
        cmd.extend(extra_flags)
    elif simplex:
        cmd.append("--trans-simplex")
        cmd.extend(["--trans-simplex-iter", str(simplex_iter)])
        if simplex_bidir:
            cmd.append("--trans-simplex-bidir")

    env = {**os.environ, "NO_COLOR": "1", "PYTHONUNBUFFERED": "1", "PYTHONPATH": str(PROJECT_ROOT)}
    t0 = time.perf_counter()
    if stream_output:
        proc = subprocess.Popen(
            cmd,
            cwd=PROJECT_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        parts: list[str] = []
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            parts.append(line)
        code = int(proc.wait())
        elapsed = time.perf_counter() - t0
        out = "".join(parts)
        return out, code, elapsed

    proc = subprocess.run(
        cmd,
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    elapsed = time.perf_counter() - t0
    out = (proc.stdout or "") + (proc.stderr or "")
    return out, proc.returncode, elapsed


def pair_simplex_vs_baseline(
    base_rows: list[dict], simp_rows: list[dict]
) -> tuple[list[dict], dict]:
    """
    Align by sequence index. Returns (csv_rows, stats dict).
    stats: n_paired, mean_delta_lb, mean_delta_ub, mean_delta_ub_label0,
           n_delta_ub_near_zero (|Δub|≤1e-5), n_delta_lb_near_zero.
    """
    by0 = {r["seq"]: r for r in base_rows}
    by1 = {r["seq"]: r for r in simp_rows}
    common = sorted(set(by0.keys()) & set(by1.keys()))
    csv_rows: list[dict] = []
    dlb_list: list[float] = []
    dub_list: list[float] = []
    dub_l0: list[float] = []

    eps = 1e-5
    for s in common:
        a, b = by0[s], by1[s]
        if a["label"] != b["label"]:
            continue
        dlb = b["lb"] - a["lb"]
        dub = b["ub"] - a["ub"]
        if math.isfinite(dlb):
            dlb_list.append(dlb)
        if math.isfinite(dub):
            dub_list.append(dub)
        if a["label"] == 0 and math.isfinite(dub):
            dub_l0.append(dub)
        csv_rows.append(
            {
                "seq": s,
                "label": a["label"],
                "base_lb": a["lb"],
                "base_ub": a["ub"],
                "simplex_lb": b["lb"],
                "simplex_ub": b["ub"],
                "delta_lb": dlb,
                "delta_ub": dub,
            }
        )

    def mean(xs: list[float]) -> float:
        return sum(xs) / len(xs) if xs else float("nan")

    stats = {
        "n_paired": len(csv_rows),
        "mean_delta_lb": mean(dlb_list),
        "mean_delta_ub": mean(dub_list),
        "mean_delta_ub_label0": mean(dub_l0),
        "n_delta_lb_near_zero": sum(1 for x in dlb_list if abs(x) <= eps),
        "n_delta_ub_near_zero": sum(1 for x in dub_list if abs(x) <= eps),
        "n_label0": len(dub_l0),
    }
    return csv_rows, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Verbose bounds: baseline vs --trans-simplex (CLG temporal-op)")
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "examples" / "MNIST" / "system.yaml"),
        help="System YAML (default: examples/MNIST/system.yaml)",
    )
    parser.add_argument("--num-sequences", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--epsilon", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument(
        "--trans-simplex-iter",
        type=int,
        default=1,
        dest="simplex_iter",
        help="Forward to --trans-simplex-iter for the trans-simplex-on run (default: 1)",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default="",
        help="Optional path to write paired rows as CSV",
    )
    args = parser.parse_args()
    config = Path(args.config).resolve()
    n = args.num_sequences
    k = args.simplex_iter

    print(
        f"[compare_simplex] CLG + temporal-op | baseline vs --trans-simplex (iter={k})\n"
        f"[compare_simplex] config={config} N={n} batch={args.batch_size} ε={args.epsilon} seed={args.seed}",
        flush=True,
    )

    print("[compare_simplex] Running baseline (no trans/state simplex) ...", flush=True)
    out0, code0, t0 = run_once(
        config=config,
        epsilon=args.epsilon,
        num_sequences=n,
        batch_size=args.batch_size,
        seed=args.seed,
        simplex=False,
        simplex_iter=k,
    )
    base_rows, err0 = parse_verbose_bounds(out0)
    print(f"[compare_simplex] Done baseline: {len(base_rows)}/{n} seq in {t0:.1f}s exit={code0}", flush=True)
    if err0:
        for e in err0:
            print(f"[compare_simplex] warn(baseline): {e}", file=sys.stderr)

    print("[compare_simplex] Running --trans-simplex ...", flush=True)
    out1, code1, t1 = run_once(
        config=config,
        epsilon=args.epsilon,
        num_sequences=n,
        batch_size=args.batch_size,
        seed=args.seed,
        simplex=True,
        simplex_iter=k,
    )
    simp_rows, err1 = parse_verbose_bounds(out1)
    print(f"[compare_simplex] Done trans-simplex: {len(simp_rows)}/{n} seq in {t1:.1f}s exit={code1}", flush=True)
    if err1:
        for e in err1:
            print(f"[compare_simplex] warn(trans-simplex): {e}", file=sys.stderr)

    csv_rows, st = pair_simplex_vs_baseline(base_rows, simp_rows)

    w = 90
    print("\n" + "=" * w)
    print("Per-sequence: baseline vs trans-simplex (iter={}): lb, ub, Δlb, Δub".format(k))
    print("=" * w)
    hdr = (
        f"{'seq':>4} {'lbl':>3} | "
        f"{'base lb':>14} {'base ub':>14} | "
        f"{'smp lb':>14} {'smp ub':>14} | "
        f"{'Δlb':>12} {'Δub':>12}"
    )
    print(hdr)
    print("-" * w)

    by_seq0 = {r["seq"]: r for r in base_rows}
    by_seq1 = {r["seq"]: r for r in simp_rows}
    for row in csv_rows:
        s = row["seq"]
        a, b = by_seq0[s], by_seq1[s]
        print(
            f"{s:4d} {row['label']:3d} | "
            f"{a['lb']:14.6f} {a['ub']:14.6f} | "
            f"{b['lb']:14.6f} {b['ub']:14.6f} | "
            f"{row['delta_lb']:12.6f} {row['delta_ub']:12.6f}"
        )

    print("\n" + "=" * w)
    print("Summary (paired sequences only)")
    print("=" * w)
    m = st["n_paired"]
    print(f"Paired sequences: {m}  |  baseline time {t0:.1f}s  |  trans-simplex time {t1:.1f}s  ({(t1/t0):.1f}×)" if t0 > 0 else f"Paired: {m}")

    eps_tight = 1e-5
    dlb_list = [r["delta_lb"] for r in csv_rows]
    dub_list = [r["delta_ub"] for r in csv_rows]
    n_dlb0 = st["n_delta_lb_near_zero"]
    n_dub0 = st["n_delta_ub_near_zero"]
    if dlb_list:
        print(f"Δlb ≈ 0 (|Δ|≤{eps_tight:g}): {n_dlb0}/{len(dlb_list)}  |  mean Δlb: {st['mean_delta_lb']:.8f}")
    if dub_list:
        print(f"Δub ≈ 0 (|Δ|≤{eps_tight:g}): {n_dub0}/{len(dub_list)}  |  mean Δub: {st['mean_delta_ub']:.8f}")

    print(
        "\nInterpretation (log P_acc bounds):\n"
        "  • Label 1: higher lb is better for cert (log P_acc > log 0.5); positive Δlb ⇒ trans-simplex helped on lb.\n"
        "  • Label 0: lower ub is better; negative Δub ⇒ trans-simplex tightened ub.\n"
        "  • If all |Δ|≈0, try MNIST_EXT (longer T, larger automaton) or raise --trans-simplex-iter in nesyveri.",
        flush=True,
    )

    if args.csv:
        p = Path(args.csv)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", newline="", encoding="utf-8") as f:
            fieldnames = [
                "seq",
                "label",
                "base_lb",
                "base_ub",
                "simplex_lb",
                "simplex_ub",
                "delta_lb",
                "delta_ub",
            ]
            wcsv = csv.DictWriter(f, fieldnames=fieldnames)
            wcsv.writeheader()
            for row in csv_rows:
                wcsv.writerow(row)
        print(f"Wrote {p}", flush=True)


if __name__ == "__main__":
    main()
