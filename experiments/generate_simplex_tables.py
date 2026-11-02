#!/usr/bin/env python3
"""
Generate LaTeX tables for the simplex ablation on default NeSyA-MNIST (CLG + temporal-operator).

Writes ``results/tables/simplex_eps_grid_main.tex``, a right-aligned ``wraptable`` for the
simplex ablation at $\\varepsilon=0.01$. Adjust ``EPS_GRID`` in this file to add columns.

Also writes ``results/figures/data/simplex_grid_results.jsonl`` (one JSON object per run) for provenance.

Example::

  PYTHONPATH=. python experiments/generate_simplex_tables.py \\
    --num-sequences 2000 --batch-size 100

Regenerate TeX from existing JSONL (no nesyveri)::

  python experiments/generate_simplex_tables.py --tex-only
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NESYVERI = ROOT / "nesyveri.py"
CONFIG = ROOT / "examples" / "MNIST" / "system.yaml"
RESULTS = ROOT / "results"
TABLE_MAIN = RESULTS / "tables" / "simplex_eps_grid_main.tex"
JSONL = RESULTS / "figures" / "data" / "simplex_grid_results.jsonl"

EPS_GRID = [0.01]


@dataclass(frozen=True)
class Strategy:
    key: str
    latex_row: str
    extra: tuple[str, ...]


STRATEGIES: list[Strategy] = [
    Strategy("none", r"No simplex", ()),
    Strategy("state", r"+ state simplex", ("--state-simplex",)),
    Strategy("trans", r"+ trans simplex", ("--trans-simplex",)),
    Strategy(
        "state_trans",
        r"+ state + trans",
        ("--state-simplex", "--trans-simplex"),
    ),
    Strategy(
        "state_trans_bidir",
        r"+ state + trans bidir",
        (
            "--state-simplex",
            "--trans-simplex",
            "--trans-simplex-bidir",
        ),
    ),
]


def run_nesyveri(
    *,
    epsilon: float,
    num_sequences: int,
    batch_size: int,
    seed: int,
    extra: tuple[str, ...],
) -> dict:
    cmd = [
        sys.executable,
        str(NESYVERI),
        "--config",
        str(CONFIG),
        "--method",
        "e2e",
        "--logits",
        "--temporal",
        "--epsilon",
        str(epsilon),
        "--num-sequences",
        str(num_sequences),
        "--batch-size",
        str(batch_size),
        "--seed",
        str(seed),
        "--experiment-json",
        *extra,
    ]
    env = {**os.environ, "PYTHONPATH": str(ROOT), "NO_COLOR": "1"}
    r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    data = None
    for line in reversed((r.stdout + r.stderr).strip().split("\n")):
        line = line.strip()
        if line.startswith("{"):
            try:
                data = json.loads(line)
                break
            except json.JSONDecodeError:
                continue
    if data is None:
        raise RuntimeError(
            f"nesyveri failed to emit experiment-json (code={r.returncode}). "
            f"Tail stderr:\n{r.stderr[-1500:]!s}"
        )
    data["_returncode"] = r.returncode
    return data


def fmt_pct(x: float | None) -> str:
    if x is None:
        return "---"
    return f"{x:.2f}\\%"


def load_grid_from_jsonl(path: Path) -> dict[tuple[str, float], dict]:
    grid: dict[tuple[str, float], dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        key = (str(rec["strategy"]), float(rec["epsilon"]))
        grid[key] = {"verified_pct": rec.get("verified_pct")}
    return grid


def write_main_wrap_table(grid: dict[tuple[str, float], dict]) -> None:
    wrap_w = "0.38\\textwidth" if len(EPS_GRID) == 1 else "0.58\\textwidth"
    col_spec = "@{}l" + "c" * len(EPS_GRID) + "@{}"
    header = (
        r"\textbf{Cert.\ (\%)}"
        if len(EPS_GRID) == 1
        else " & ".join(f"$\\varepsilon={eps:g}$" for eps in EPS_GRID)
    )
    if len(EPS_GRID) == 1:
        cap = (
            r"\caption{NeSyA-MNIST (default slice), CLG + temporal-operator at $\varepsilon=0.01$: certified fraction (\%) vs.\ "
            r"simplex refinement (rows). Same sample size $N$ and evaluation slice as Table~\ref{tab:mnist-main-eps}.}"
        )
    else:
        cap = (
            r"\caption{NeSyA-MNIST (default slice), CLG + temporal-operator: certified fraction (\%) vs.\ simplex refinement (rows) "
            r"and $L_\infty$ radius~$\varepsilon$ (columns). Same sample size $N$ and evaluation slice as Table~\ref{tab:mnist-main-eps}.}"
        )
    lines = [
        rf"\begin{{wraptable}}{{r}}{{{wrap_w}}}",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{3pt}",
        r"\vspace{-15pt}",
        cap,
        r"\label{tab:simplex-eps-grid}",
        rf"\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        r"\textbf{Variant} & " + header + r" \\",
        r"\midrule",
    ]
    for st in STRATEGIES:
        cells = []
        for eps in EPS_GRID:
            d = grid.get((st.key, eps), {})
            cells.append(fmt_pct(d.get("verified_pct")))
        lines.append(f"{st.latex_row} & " + " & ".join(cells) + r" \\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\vspace{-10pt}",
            r"\end{wraptable}",
            "",
        ]
    )
    TABLE_MAIN.parent.mkdir(parents=True, exist_ok=True)
    TABLE_MAIN.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {TABLE_MAIN}", flush=True)


def write_all_tables(grid: dict[tuple[str, float], dict]) -> None:
    write_main_wrap_table(grid)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--num-sequences", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=100)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Write placeholder LaTeX + empty jsonl without invoking nesyveri (for LaTeX smoke tests).",
    )
    p.add_argument(
        "--tex-only",
        action="store_true",
        help="Read existing simplex_grid_results.jsonl and rewrite simplex_eps_grid_main.tex (no nesyveri).",
    )
    args = p.parse_args()

    JSONL.parent.mkdir(parents=True, exist_ok=True)

    if args.tex_only:
        if not JSONL.is_file():
            raise SystemExit(f"--tex-only requires {JSONL}")
        grid = load_grid_from_jsonl(JSONL)
        write_all_tables(grid)
        return

    grid: dict[tuple[str, float], dict] = {}

    if args.dry_run:
        nan = {"verified_pct": None, "verified_pct_label_0": None, "verified_pct_label_1": None, "time_sec": 0.0}
        for st in STRATEGIES:
            for eps in EPS_GRID:
                grid[(st.key, eps)] = dict(nan)
        write_all_tables(grid)
        JSONL.write_text("", encoding="utf-8")
        print(f"Wrote placeholder tables, empty {JSONL}", flush=True)
        return

    with open(JSONL, "w", encoding="utf-8") as jf:
        for st in STRATEGIES:
            for eps in EPS_GRID:
                print(f"[grid] {st.key} ε={eps} ...", flush=True)
                d = run_nesyveri(
                    epsilon=eps,
                    num_sequences=args.num_sequences,
                    batch_size=args.batch_size,
                    seed=args.seed,
                    extra=st.extra,
                )
                rec = {
                    "strategy": st.key,
                    "epsilon": eps,
                    "num_sequences_requested": args.num_sequences,
                    "seed": args.seed,
                    "verified_pct": d.get("verified_pct"),
                    "verified_pct_label_0": d.get("verified_pct_label_0"),
                    "verified_pct_label_1": d.get("verified_pct_label_1"),
                    "total": d.get("total"),
                    "time_sec": d.get("time_sec"),
                    "returncode": d.get("_returncode"),
                }
                jf.write(json.dumps(rec) + "\n")
                jf.flush()
                grid[(st.key, eps)] = {
                    "verified_pct": d.get("verified_pct"),
                    "verified_pct_label_0": d.get("verified_pct_label_0"),
                    "verified_pct_label_1": d.get("verified_pct_label_1"),
                    "time_sec": d.get("time_sec"),
                }

    write_all_tables(grid)
    print(f"Wrote {JSONL}", flush=True)


if __name__ == "__main__":
    main()
