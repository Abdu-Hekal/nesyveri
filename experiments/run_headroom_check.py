#!/usr/bin/env python3
r"""Empirical headroom test: clean $\log\mathbb{P}_{\mathrm{acc}}$ per sequence
on NeSyA-MNIST, stratified by ground-truth label.

Predicts: y=1 sequences sit near 0 (small headroom against $-\log 2 \approx -0.69$);
y=0 sequences sit far below 0 (large headroom).

Writes:
  results/figures/data/headroom.csv
  results/figures/gen/headroom.pdf
  results/figures/headroom.tex
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from experiments._common import FIG_DATA_DIR, FIG_GEN_DIR, FIGURES_DIR, ensure_out_dirs
from src.log_semiring_automaton import LogSemiringTemporalSystem
from src.verification.config import load_system_spec
from src.verification.system import build_system

NEG_LOG_2 = -math.log(2.0)


def compute_clean_log_p_acc(num_sequences: int = 2000, seed: int = 123):
    spec = load_system_spec(str(PROJECT_ROOT / "examples" / "MNIST" / "system.yaml"))
    args = argparse.Namespace(num_sequences=num_sequences, seed=seed, custom_data=None, batch_size=1)
    sysc = build_system(spec, apply_logic_constraints=True, args=args)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logits_model = sysc.model_factory.build_logits().to(device).eval()
    log_system = LogSemiringTemporalSystem(
        cnn_model=logits_model,
        automaton=sysc.automaton,
        symbol_map=sysc.symbol_map,
        symbol_config=sysc.symbol_config,
        use_path_unroll=False,
        max_path_unroll_length=50,
        input_shape=sysc.data.sequences.shape[2:],
        use_contrastive_gap=False,
        use_temporal_op=False,
        aux_dummy_for_trace=None,
    ).to(device).eval()

    sequences = sysc.data.sequences.to(device)
    mask = sysc.data.mask.to(device)
    labels = sysc.data.labels.cpu().numpy()
    N = sequences.shape[0]

    log_p_acc = np.zeros(N)
    with torch.no_grad():
        bs = 64
        for i in range(0, N, bs):
            j = min(i + bs, N)
            out = log_system(sequences[i:j], mask[i:j])  # (B, 1) log P_acc
            log_p_acc[i:j] = out.squeeze(-1).cpu().numpy()
    return labels, log_p_acc


def write_csv(labels, log_p_acc) -> Path:
    ensure_out_dirs()
    out = FIG_DATA_DIR / "headroom.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seq_idx", "label", "log_p_acc"])
        for i, (y, lp) in enumerate(zip(labels, log_p_acc)):
            w.writerow([i, int(y), float(lp)])
    return out


def render_pdf(labels, log_p_acc, out_pdf: Path) -> bool:
    try:
        import matplotlib as mpl

        mpl.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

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

    color_y0 = "#CC79A7"
    color_y1 = "#0072B2"

    log_p_y0 = log_p_acc[labels == 0]
    log_p_y1 = log_p_acc[labels == 1]

    # Clip to a sensible range for visualization
    lo, hi = -25.0, 0.5
    bins = np.linspace(lo, hi, 50)

    with mpl.rc_context(PUB_RC):
        fig, ax = plt.subplots(figsize=(3.4, 2.0), constrained_layout=False)
        ax.hist(np.clip(log_p_y0, lo, hi), bins=bins, color=color_y0, alpha=0.65, label="$y{=}0$", edgecolor="white", linewidth=0.4)
        ax.hist(np.clip(log_p_y1, lo, hi), bins=bins, color=color_y1, alpha=0.65, label="$y{=}1$", edgecolor="white", linewidth=0.4)
        ax.axvline(NEG_LOG_2, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
        # Annotate threshold
        ax.text(NEG_LOG_2 - 0.5, ax.get_ylim()[1] * 0.92, r"$-\log 2$", ha="right", va="top", fontsize=8.5)
        ax.set_xlabel(r"Clean $\log\mathbb{P}_{\mathrm{acc}}$")
        ax.set_ylabel("Count")
        ax.set_xlim(lo, hi)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="upper left", frameon=False)
        fig.subplots_adjust(left=0.16, right=0.98, top=0.95, bottom=0.22)
        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_pdf, bbox_inches="tight")
        plt.close(fig)
    return True


FIG_TEX = r"""% Auto-generated --- experiments/run_headroom_check.py
\begin{figure}[!htbp]
  \centering
  \includegraphics[width=0.55\linewidth]{figures/gen/headroom.pdf}
  \caption{Headroom on NeSyA-MNIST: clean $\log\mathbb{P}_{\mathrm{acc}}$ per test sequence, stratified by ground-truth label.  Dashed line marks the certification threshold $-\log 2 \approx -0.69$.  Sequences with $y{=}1$ concentrate just above the threshold; sequences with $y{=}0$ sit several units below it.}
  \label{fig:headroom}
\end{figure}
"""


def main() -> None:
    print("Computing clean log P_acc on NeSyA-MNIST test set...")
    labels, log_p_acc = compute_clean_log_p_acc()

    out_csv = write_csv(labels, log_p_acc)
    print(f"Wrote {out_csv}")

    out_pdf = FIG_GEN_DIR / "headroom.pdf"
    if render_pdf(labels, log_p_acc, out_pdf):
        print(f"Wrote {out_pdf}")

    out_tex = FIGURES_DIR / "headroom.tex"
    out_tex.write_text(FIG_TEX, encoding="utf-8")
    print(f"Wrote {out_tex}")

    # Summary stats
    print("\n=== Headroom summary ===")
    for y in [0, 1]:
        mask = labels == y
        lp = log_p_acc[mask]
        print(
            f"y={y} ({mask.sum()} sequences): "
            f"median log P_acc = {np.median(lp):.3f} "
            f"(headroom from -log 2 = {abs(np.median(lp) - NEG_LOG_2):.3f}); "
            f"mean = {np.mean(lp):.3f}; "
            f"5th-95th pct = [{np.percentile(lp, 5):.3f}, {np.percentile(lp, 95):.3f}]"
        )

    # Check directionality of headroom
    y0 = log_p_acc[labels == 0]
    y1 = log_p_acc[labels == 1]
    print(f"\nFraction of y=1 with log P_acc > -log 2 (headroom positive): "
          f"{(y1 > NEG_LOG_2).mean()*100:.1f}%")
    print(f"Fraction of y=0 with log P_acc < -log 2 (headroom positive): "
          f"{(y0 < NEG_LOG_2).mean()*100:.1f}%")


if __name__ == "__main__":
    main()
