#!/usr/bin/env python3
r"""
Two presentations of the per-transition bound-width data, both computed
from results/figures/data/clg_bound_widths_{tag}.csv.

  clg_widths_stratified_{tag}.pdf
      Stratified histograms of log10(w_clg / w_baseline) by transition
      regime (confidently satisfied, ambiguous, confidently unsatisfied),
      where the regime is read off the midpoint of the CLG bound as a
      proxy for the clean-image log-probability.  Main figure: a direct
      check of where CLG tightens the transition-score bound.

  clg_widths_scatter_{tag}.pdf
      Per-pair scatter of (w_baseline, w_clg) on log-log axes, one panel
      per epsilon, color-coded by regime.  Supplementary visualisation.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments._common import FIG_DATA_DIR, FIG_GEN_DIR, ensure_out_dirs


FLOOR = 1e-12

# Publication style, matching experiments/_common.py for the T-scaling figure.
PUB_RC = {
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 9.5,
    "axes.labelsize": 9.5,
    "axes.titlesize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8,
    "axes.linewidth": 0.9,
    "grid.linewidth": 0.55,
    "lines.linewidth": 1.5,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}

# Sequential gradient for ordinal ε axis.  Custom 4-shade blue→teal palette,
# in the same colorblind-friendly family as the Okabe-Ito accents used elsewhere.
EPS_PALETTE = ["#0b3d91", "#1f78b4", "#33a3a3", "#84d6c1"]


def _style_axes(ax: plt.Axes) -> None:
    """Apply the shared spine/grid conventions to one Axes."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.grid(True, axis="y", linestyle="-", linewidth=0.55, alpha=0.32, zorder=0)
    ax.set_axisbelow(True)


def _read_rows(csv_path: Path) -> list[dict]:
    with open(csv_path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _by_eps(rows):
    """Group rows by ε, returning per-pair widths, log-ratio, and the CLG
    bound midpoint as a proxy for clean log P(transition) (used to bin
    pairs into the SAT/ambiguous/UNSAT regimes of the CLG slack bound)."""
    out: dict[float, dict] = {}
    for r in rows:
        eps = float(r["epsilon"])
        bw = float(r["baseline_width"])
        cw = float(r["clg_width"])
        clb = float(r["clg_lb"])
        cub = float(r["clg_ub"])
        if not (math.isfinite(bw) and math.isfinite(cw)) or bw < 0 or cw < 0:
            continue
        d = out.setdefault(eps, {"bw": [], "cw": [], "ratio": [], "mid": []})
        d["bw"].append(bw)
        d["cw"].append(cw)
        d["ratio"].append(math.log10(max(cw, FLOOR) / max(bw, FLOOR)))
        d["mid"].append(0.5 * (clb + cub))
    return {
        eps: {k: np.asarray(v) for k, v in d.items()}
        for eps, d in sorted(out.items())
    }


# -------------------------------------------------------------------------
# Option A: scatter
# -------------------------------------------------------------------------

def figure_scatter(buckets, out_pdf):
    """Scatter of (w_baseline, w_clg) per pair on log-log axes, one panel per
    epsilon, color-coded by transition regime (SAT / ambiguous / UNSAT).
    The diagonal y=x marks 'no improvement'; points below = CLG tighter."""
    epsilons = sorted(buckets.keys())
    n = len(epsilons)
    # Okabe-Ito accents matching the other figures.
    regime_colors = {"sat": "#0072B2", "amb": "#999999", "unsat": "#CC79A7"}
    regime_labels = {"sat": "SAT", "amb": "ambig.", "unsat": "UNSAT"}
    with mpl.rc_context(PUB_RC):
        fig, axes = plt.subplots(1, n, figsize=(2.0 * n + 0.4, 2.4),
                                 sharex=True, sharey=True,
                                 constrained_layout=True)
        if n == 1:
            axes = [axes]
        for k, (ax, eps) in enumerate(zip(axes, epsilons)):
            d = buckets[eps]
            bw = np.maximum(d["bw"], FLOOR)
            cw = np.maximum(d["cw"], FLOOR)
            sat, amb, unsat = _regime(d["mid"])
            for nm, mask in [("sat", sat), ("amb", amb), ("unsat", unsat)]:
                if not mask.any():
                    continue
                ax.loglog(bw[mask], cw[mask], ".", markersize=2.0,
                          alpha=0.30, color=regime_colors[nm], zorder=3,
                          label=regime_labels[nm] if k == 0 else None)
            lo = min(bw.min(), cw.min())
            hi = max(bw.max(), cw.max())
            ax.plot([lo, hi], [lo, hi], "-", lw=0.7, color="0.30",
                    alpha=0.7, zorder=2)
            ax.set_xlabel(r"$w_{\mathrm{baseline}}$")
            ax.set_title(f"$\\varepsilon={eps:g}$", pad=4)
            _style_axes(ax)
            ax.grid(True, which="both", linestyle="-",
                    linewidth=0.45, alpha=0.25, zorder=0)
        axes[0].set_ylabel(r"$w_{\mathrm{CLG}}$")
        axes[0].legend(loc="lower right", frameon=True, fancybox=False,
                       edgecolor="0.85", facecolor="0.98", framealpha=1.0,
                       handletextpad=0.2, markerscale=4,
                       borderpad=0.4, labelspacing=0.3)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


# -------------------------------------------------------------------------
# Option B: stratified by regime
# -------------------------------------------------------------------------

def _regime(mid):
    """Classify transitions by clean-log-prob proxy (midpoint of CLG bound).

    p_S > 0.99   <=>  log p_S > -0.01    -> confidently satisfied
    p_S < 0.01   <=>  log p_S < -log(100) ≈ -4.605 -> confidently unsatisfied
    else                                 -> ambiguous
    """
    log99 = math.log(0.99)        # ~ -0.01005
    log01 = math.log(0.01)        # ~ -4.6052
    sat = mid > log99
    unsat = mid < log01
    amb = ~(sat | unsat)
    return sat, amb, unsat


def figure_stratified(buckets, out_pdf):
    """One row of 3 panels: SAT, ambiguous, UNSAT.  Each panel overlays
    density histograms for all epsilons.  Density normalisation keeps the
    regimes visually comparable despite very different counts."""
    epsilons = sorted(buckets.keys())
    n_eps = len(epsilons)
    titles = [r"confidently SAT ($p_S>0.99$)",
              r"ambiguous ($0.01<p_S<0.99$)",
              r"confidently UNSAT ($p_S<0.01$)"]
    regime_names = ["sat", "amb", "unsat"]
    cmap = plt.get_cmap("viridis")
    with mpl.rc_context(PUB_RC):
        fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.4),
                                 sharex=False, sharey=False,
                                 constrained_layout=True)
        for j, regime_name in enumerate(regime_names):
            rs = []
            for eps in epsilons:
                d = buckets[eps]
                sat, amb, unsat = _regime(d["mid"])
                mask = {"sat": sat, "amb": amb, "unsat": unsat}[regime_name]
                rs.append(d["ratio"][mask])
            all_r = (np.concatenate(rs) if rs and any(len(x) for x in rs)
                     else np.array([0.0]))
            x_lo = float(np.quantile(all_r, 0.005)) if len(all_r) > 1 else -1
            x_hi = float(np.quantile(all_r, 0.995)) if len(all_r) > 1 else 1
            if x_hi - x_lo < 0.5:
                mid = 0.5 * (x_lo + x_hi)
                x_lo, x_hi = mid - 1.0, mid + 1.0
            bins = np.linspace(x_lo, x_hi, 40)
            ax = axes[j]
            for i, (eps, r) in enumerate(zip(epsilons, rs)):
                if len(r) == 0:
                    continue
                c = cmap(0.15 + 0.7 * (i / max(n_eps - 1, 1)))
                lbl = "$\\varepsilon=" + f"{eps:g}" + "$ ($n=" + f"{len(r)}" + "$)"
                ax.hist(r, bins=bins, density=True, histtype="step",
                        color=c, lw=1.5, zorder=3,
                        label=lbl)
            ax.axvline(0.0, color="0.30", lw=0.8, ls="--", alpha=0.8, zorder=2)
            ax.set_title(titles[j], pad=4)
            ax.set_xlabel(r"$\log_{10}(w_{\mathrm{CLG}}/w_{\mathrm{baseline}})$")
            ax.margins(x=0.02)
            _style_axes(ax)
            ax.legend(loc="best", frameon=True, fancybox=False,
                      edgecolor="0.85", facecolor="0.98", framealpha=1.0,
                      handlelength=1.6, handletextpad=0.5,
                      borderpad=0.4, labelspacing=0.3)
        axes[0].set_ylabel("density")
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)




# -------------------------------------------------------------------------
# Main
# -------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description="Per-transition bound-width figures")
    p.add_argument("--tag", default="mnist",
                   help="reads clg_bound_widths_{tag}.csv from results/figures/data/")
    args = p.parse_args()

    ensure_out_dirs()
    csv_path = FIG_DATA_DIR / f"clg_bound_widths_{args.tag}.csv"
    if not csv_path.is_file():
        raise SystemExit(f"missing {csv_path}; run run_clg_bound_widths.py first")
    rows = _read_rows(csv_path)
    buckets = _by_eps(rows)
    if not buckets:
        raise SystemExit("no usable rows in CSV")

    figure_stratified(buckets, FIG_GEN_DIR / f"clg_widths_stratified_{args.tag}.pdf")
    figure_scatter(buckets, FIG_GEN_DIR / f"clg_widths_scatter_{args.tag}.pdf")
    for opt in ("stratified", "scatter"):
        print(f"Wrote {FIG_GEN_DIR}/clg_widths_{opt}_{args.tag}.pdf")


if __name__ == "__main__":
    main()
