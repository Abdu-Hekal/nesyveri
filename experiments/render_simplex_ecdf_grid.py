#!/usr/bin/env python3
r"""
Multi-panel figure: paired baseline vs.\ simplex.

**Default ``--layout stratified``:** two rows per column. Top: ECDF of $\Delta u$ for $y{=}0$
only; bottom: ECDF of $\Delta\ell$ for $y{=}1$ only. Reference line at $0$ on both.
Typical use: two columns, \texttt{trans} and \texttt{state} only (no combined variants).

``--layout pooled`` / ``unified``: one row per column, ECDF of label-aware ``benefit_score``
(all labels pooled in that panel).

``--layout bounds``: two rows per column with overlaid ECDFs of baseline vs.\ simplex certified
$u$ ($y{=}0$) and $\ell$ ($y{=}1$), dashed line at $-\log 2$.

Example (paired scans at $\varepsilon=0.01$, trans + state only)::

  PYTHONPATH=. python experiments/render_simplex_ecdf_grid.py \\
    --panel trans:experiments/logs/simplex_pair_trans_eps0.01.csv \\
    --panel state:experiments/logs/simplex_pair_state_eps0.01.csv

Writes ``results/figures/gen/simplex_ecdf_grid.pdf`` and ``results/figures/simplex_ecdf_grid_appendix.tex``.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

_SCR = Path(__file__).resolve().parent
if str(_SCR) not in sys.path:
    sys.path.insert(0, str(_SCR))

from simplex_pair_csv import load_simplex_pair_csv  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
FIG_GEN = RESULTS_DIR / "figures" / "gen"

LOG_HALF = math.log(0.5)  # log 1/2 = -log 2, robustness threshold in log-space certs
C_BASE = "#0072B2"
C_SMP = "#D55E00"


def _parse_panels(pairs: list[str]) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    for p in pairs:
        if ":" not in p:
            raise SystemExit(f"Expected NAME:path for --panel, got {p!r}")
        name, path = p.split(":", 1)
        out.append((name.strip(), Path(path.strip()).resolve()))
    return out


def _panel_display_name(name: str) -> str:
    key = name.strip().lower().replace("-", "_")
    aliases = {"trans": "transition simplex", "state": "state simplex"}
    return aliases.get(key, name.replace("_", " "))


def _plot_style() -> None:
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 8.5,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8.5,
            "legend.fontsize": 7.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "figure.dpi": 150,
        }
    )


def _ecdf_step(
    ax,
    values: list[float],
    *,
    color: str,
    label: str | None = None,
) -> bool:
    """Plot one ECDF step curve. Returns False if no finite data."""
    import numpy as np

    xs = [x for x in values if isinstance(x, (int, float)) and math.isfinite(x)]
    d = np.sort(np.array(xs, dtype=float))
    if len(d) == 0:
        return False
    y = np.arange(1, len(d) + 1) / len(d)
    ax.step(d, y, where="post", color=color, lw=1.25, zorder=2, label=label)
    return True


def _ecdf(ax, values: list[float], *, color: str) -> None:
    """ECDF of deltas with reference line at 0."""
    if not _ecdf_step(ax, values, color=color):
        ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes, fontsize=9)
    ax.axvline(0.0, color="#888888", ls="--", lw=1.0, zorder=1)
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, axis="both", linestyle="-", linewidth=0.4, alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _style_bounds_panel(ax) -> None:
    ax.set_ylim(0.0, 1.02)
    ax.axvline(LOG_HALF, color="#888888", ls="--", lw=1.0, zorder=1, alpha=0.9)
    ax.grid(True, axis="both", linestyle="-", linewidth=0.4, alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def main() -> None:
    ap = argparse.ArgumentParser(description="Render multi-variant simplex ECDF grid")
    ap.add_argument(
        "--panel",
        action="append",
        dest="panels",
        metavar="NAME:CSV",
        required=True,
        help="Column label and CSV path (repeat per variant).",
    )
    ap.add_argument("--epsilon", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--num-sequences", type=int, default=2000, help="Caption metadata only")
    ap.add_argument("--batch-size", type=int, default=100, help="Caption metadata only")
    ap.add_argument(
        "--out-pdf",
        type=str,
        default=str(FIG_GEN / "simplex_ecdf_grid.pdf"),
    )
    ap.add_argument(
        "--out-tex",
        type=str,
        default=str(RESULTS_DIR / "figures" / "simplex_ecdf_grid_appendix.tex"),
    )
    ap.add_argument(
        "--layout",
        choices=("pooled", "unified", "bounds", "stratified"),
        default="stratified",
        help="stratified (default): two rows, Δu (y=0) / Δℓ (y=1) per column. "
        "pooled / unified: one row, label-aware score s, all labels per panel. "
        "bounds: two rows, overlaid u/ℓ CDFs vs -log 2.",
    )
    args = ap.parse_args()
    spec = _parse_panels(args.panels)

    try:
        _plot_style()
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib required for ECDF grid", file=sys.stderr)
        sys.exit(1)

    n = len(spec)
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]

    if args.layout in ("pooled", "unified"):
        fig, axes = plt.subplots(1, n, figsize=(2.45 * n + 0.8, 2.85), constrained_layout=True)
        if n == 1:
            axes = [axes]
        for j, (title, csv_path) in enumerate(spec):
            if not csv_path.exists():
                print(f"Missing {csv_path}", file=sys.stderr)
                sys.exit(1)
            rows = load_simplex_pair_csv(csv_path)
            scores = [r["benefit_score"] for r in rows]
            c = colors[j % len(colors)]
            ax = axes[j]
            _ecdf(ax, scores, color=c)
            ax.set_title(title.replace("_", r"\_"), fontsize=8.5)
            if j == 0:
                ax.set_ylabel("ECDF")
            ax.set_xlabel(
                r"$s$ ($y{=}0$: $-\Delta u$; $y{=}1$: $\Delta\ell$)",
                fontsize=7.8,
            )
        fig.suptitle(
            rf"Pooled label-aware tightening vs.\ baseline (NeSyA-MNIST default slice, CLG temporal-op, $\varepsilon={args.epsilon:g}$, "
            rf"$N={args.num_sequences}$, batch ${args.batch_size}$, seed ${args.seed}$)",
            fontsize=9,
        )
    elif args.layout == "bounds":
        fig, axes = plt.subplots(2, n, figsize=(2.45 * n + 0.8, 4.85), constrained_layout=True)
        if n == 1:
            ax_top, ax_bot = axes[0], axes[1]
            row0, row1 = [ax_top], [ax_bot]
        else:
            row0 = list(axes[0])
            row1 = list(axes[1])
        for j, (title, csv_path) in enumerate(spec):
            if not csv_path.exists():
                print(f"Missing {csv_path}", file=sys.stderr)
                sys.exit(1)
            rows = load_simplex_pair_csv(csv_path)
            y0 = [r for r in rows if r["label"] == 0]
            y1 = [r for r in rows if r["label"] == 1]
            base_ub = [r["base_ub"] for r in y0]
            smp_ub = [r["simp_ub"] for r in y0]
            base_lb = [r["base_lb"] for r in y1]
            smp_lb = [r["simp_lb"] for r in y1]
            ax0 = row0[j]
            ax1 = row1[j]
            lb0 = "Baseline" if j == 0 else None
            lb1 = "Simplex" if j == 0 else None
            ok0a = _ecdf_step(ax0, base_ub, color=C_BASE, label=lb0)
            ok0b = _ecdf_step(ax0, smp_ub, color=C_SMP, label=lb1)
            if not ok0a and not ok0b:
                ax0.text(0.5, 0.5, "no $y{=}0$", ha="center", va="center", transform=ax0.transAxes, fontsize=8)
            _style_bounds_panel(ax0)
            ok1a = _ecdf_step(ax1, base_lb, color=C_BASE, label=None)
            ok1b = _ecdf_step(ax1, smp_lb, color=C_SMP, label=None)
            if not ok1a and not ok1b:
                ax1.text(0.5, 0.5, "no $y{=}1$", ha="center", va="center", transform=ax1.transAxes, fontsize=8)
            _style_bounds_panel(ax1)
            ax0.set_title(title.replace("_", r"\_"), fontsize=8.5)
            if j == 0:
                ax0.set_ylabel("ECDF")
                ax1.set_ylabel("ECDF")
                ax0.legend(loc="lower right", fontsize=7, framealpha=0.92)
            ax0.set_xlabel(r"Cert.\ $u$ on $\log\mathbb{P}_{\mathrm{acc}}$ ($y{=}0$)", fontsize=7.8)
            ax1.set_xlabel(r"Cert.\ $\ell$ on $\log\mathbb{P}_{\mathrm{acc}}$ ($y{=}1$)", fontsize=7.8)
        fig.suptitle(
            rf"Baseline vs.\ simplex certified bounds (NeSyA-MNIST default slice, CLG temporal-op, $\varepsilon={args.epsilon:g}$, "
            rf"$N={args.num_sequences}$, batch ${args.batch_size}$, seed ${args.seed}$). Dashed: $-\log 2$.",
            fontsize=8.8,
        )
    else:
        fig, axes = plt.subplots(2, n, figsize=(2.45 * n + 0.8, 4.6), constrained_layout=True)
        if n == 1:
            ax_top, ax_bot = axes[0], axes[1]
            row0 = [ax_top]
            row1 = [ax_bot]
        else:
            row0 = list(axes[0])
            row1 = list(axes[1])
        for j, (title, csv_path) in enumerate(spec):
            if not csv_path.exists():
                print(f"Missing {csv_path}", file=sys.stderr)
                sys.exit(1)
            rows = load_simplex_pair_csv(csv_path)
            du = [r["delta_ub"] for r in rows if r["label"] == 0]
            dl = [r["delta_lb"] for r in rows if r["label"] == 1]
            c = colors[j % len(colors)]
            ax0 = row0[j]
            ax1 = row1[j]
            _ecdf(ax0, du, color=c)
            _ecdf(ax1, dl, color=c)
            ax0.set_title(title.replace("_", r"\_"), fontsize=8.5)
            if j == 0:
                ax0.set_ylabel("ECDF")
                ax1.set_ylabel("ECDF")
            ax0.set_xlabel(r"$\Delta u$ ($y{=}0$)")
            ax1.set_xlabel(r"$\Delta \ell$ ($y{=}1$)")
        fig.suptitle(
            rf"Paired deltas vs.\ baseline (NeSyA-MNIST default slice, CLG temporal-op, $\varepsilon={args.epsilon:g}$, "
            rf"$N={args.num_sequences}$, batch ${args.batch_size}$, seed ${args.seed}$)",
            fontsize=9,
        )

    out_pdf = Path(args.out_pdf).resolve()
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Wrote {out_pdf}", flush=True)

    panels_display = ", ".join(_panel_display_name(t) for t, _ in spec)
    if args.layout in ("pooled", "unified"):
        cap = (
            r"\caption{Appendix: empirical CDFs of a \emph{label-aware} paired score $s$ (treatment $-$ baseline), "
            r"with \emph{all} sequences in each panel pooled into one curve: for $y{=}0$, $s=-\Delta u$; for $y{=}1$, $s=\Delta \ell$ "
            r"(Remark~\ref{rem:crown-ub-mix}). Columns (left to right): "
            + panels_display
            + ". "
            + rf"NeSyA-MNIST (default slice), CLG temporal-operator, $\varepsilon={args.epsilon:g}$. "
            + r"See Table~\ref{tab:simplex-eps-grid} for certified fractions (\%).}"
        )
    elif args.layout == "bounds":
        cap = (
            r"\caption{Appendix: \emph{Overlaid} empirical CDFs of certified bounds before (blue) and after (orange) enabling simplex, "
            r"for $y{=}0$ rejects (upper bound $u$) and $y{=}1$ accepts (lower bound $\ell$) on $\log\mathbb{P}_{\mathrm{acc}}$. "
            r"The dashed vertical line is $-\log 2$ (decision threshold in log-space certification). "
            + rf"NeSyA-MNIST (default slice), CLG temporal-operator, $\varepsilon={args.epsilon:g}$; columns (left to right): {panels_display}. "
            + r"See Table~\ref{tab:simplex-eps-grid} for verified fractions.}"
        )
    else:
        cap = (
            r"\caption{Appendix: empirical CDFs of paired deltas, \emph{stratified by label} "
            r"(Remark~\ref{rem:crown-ub-mix}): top row $\Delta u$ for $y{=}0$, bottom row $\Delta \ell$ for $y{=}1$. "
            r"Columns (left to right): "
            + panels_display
            + ". "
            + rf"NeSyA-MNIST (default slice), CLG temporal-operator, $\varepsilon={args.epsilon:g}$. "
            + r"See Table~\ref{tab:simplex-eps-grid} for certified fractions (\%).}"
        )
    lines = [
        r"% Auto-generated by experiments/render_simplex_ecdf_grid.py",
        r"\begin{figure}[t]",
        r"\centering",
        rf"\includegraphics[width=\linewidth]{{figures/gen/{out_pdf.name}}}",
        cap,
        r"\label{fig:appendix-simplex-ecdf-grid}",
        r"\end{figure}",
        "",
    ]
    out_tex = Path(args.out_tex).resolve()
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_tex}", flush=True)


if __name__ == "__main__":
    main()
