#!/usr/bin/env python3
r"""
Empirical test: SAT-accepting-path regime distribution per sequence label.

For each sequence in the standard NeSyA-MNIST test slice, compute clean
$p_{\mathcal{S}_m}^{(t)}$ for every (frame $t$, transition $m$) pair, find the
SAT-accepting path via Viterbi over accepting trajectories, and classify
each transition on the path by regime (A: $p\!\geq\!0.99$; B: $p\!\leq\!0.01$;
ambiguous otherwise).  Aggregate by sequence label.

Writes:
  results/figures/data/regime_routing.csv
  results/figures/data/regime_routing_per_seq_b_count.csv
  results/figures/gen/regime_routing.pdf
  results/figures/regime_routing.tex
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from experiments._common import FIG_DATA_DIR, FIG_GEN_DIR, FIGURES_DIR, ensure_out_dirs
from src.log_semiring_automaton import LogSemiringTemporalSystem
from src.verification.config import load_system_spec
from src.verification.system import build_system

REGIME_A = 0.99
REGIME_B = 0.01
LOG_ZERO_NEG = -1e9


def regime_of(p: float) -> str:
    if p >= REGIME_A:
        return "A"
    if p <= REGIME_B:
        return "B"
    return "AMB"


def compute_data(num_sequences: int = 2000, seed: int = 123) -> tuple[dict, list]:
    """Run inference + Viterbi.  Returns (counts, per_seq_b_count)."""
    spec = load_system_spec(str(PROJECT_ROOT / "examples" / "MNIST" / "system.yaml"))
    args = argparse.Namespace(
        num_sequences=num_sequences, seed=seed, custom_data=None, batch_size=1
    )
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
        use_contrastive_gap=True,
        use_temporal_op=False,
        aux_dummy_for_trace=None,
    ).to(device).eval()

    sequences = sysc.data.sequences.to(device)
    labels = sysc.data.labels.cpu().numpy()
    mask = sysc.data.mask.cpu().numpy().astype(bool)
    N, T_max = sequences.shape[:2]

    transitions_list = log_system._transitions_list
    num_states = log_system.num_states
    accepting = log_system._accepting_mask.cpu().numpy().astype(bool)
    M = len(transitions_list)
    src_idx = np.array([s for s, d, _, _ in transitions_list])
    dst_idx = np.array([d for s, d, _, _ in transitions_list])

    print(
        f"Loaded {N} sequences (T_max={T_max}); {num_states} states, "
        f"{M} transitions; accepting={[i for i, a in enumerate(accepting) if a]}"
    )

    # Per-frame log p_S_m via TransitionBoundsModule (joint logit + dc_gap)
    trans_module = log_system.build_transition_bounds_module().to(device).eval()
    with torch.no_grad():
        flat = sequences.reshape(N * T_max, *sequences.shape[2:])
        chunks = []
        for i in range(0, flat.shape[0], 1024):
            chunks.append(trans_module(flat[i : i + 1024]))
        log_p_flat = torch.cat(chunks, dim=0)
        log_p = log_p_flat.reshape(N, T_max, M)
    p_S_m = log_p.exp().clamp(0, 1).cpu().numpy()  # (N, T_max, M)

    init = np.full(num_states, LOG_ZERO_NEG)
    initial_log_state = log_system.initial_log_state.detach().cpu().numpy()
    init[int(np.argmax(initial_log_state))] = 0.0

    counts: dict[tuple[int, str, str], int] = defaultdict(int)
    per_seq_b: list[tuple[int, int, int]] = []

    for n in range(N):
        T_n = int(mask[n].sum())
        if T_n == 0:
            continue
        log_p_n = np.log(np.clip(p_S_m[n, :T_n], 1e-30, 1.0))

        # Per-frame regime distribution: every (frame, transition) pair
        for t in range(T_n):
            for m in range(M):
                r = regime_of(float(p_S_m[n, t, m]))
                counts[(int(labels[n]), "per_frame", r)] += 1

        # Viterbi over accepting trajectories
        log_alpha = np.full((T_n + 1, num_states), LOG_ZERO_NEG)
        log_alpha[0] = init
        parent = np.full((T_n + 1, num_states, 2), -1, dtype=np.int64)
        for t in range(T_n):
            for m in range(M):
                s, d = src_idx[m], dst_idx[m]
                score = log_alpha[t, s] + log_p_n[t, m]
                if score > log_alpha[t + 1, d]:
                    log_alpha[t + 1, d] = score
                    parent[t + 1, d] = (s, m)

        final = np.full(num_states, LOG_ZERO_NEG)
        for q in range(num_states):
            if accepting[q]:
                final[q] = log_alpha[T_n, q]
        if final.max() <= LOG_ZERO_NEG / 2:
            continue
        q = int(np.argmax(final))

        sat_path = []
        for t in range(T_n, 0, -1):
            s, m = parent[t, q]
            sat_path.append((t - 1, int(m)))
            q = int(s)
        sat_path.reverse()

        n_b = 0
        for t, m in sat_path:
            r = regime_of(float(p_S_m[n, t, m]))
            counts[(int(labels[n]), "sat_accepting", r)] += 1
            if r == "B":
                n_b += 1
        per_seq_b.append((int(labels[n]), n_b, T_n))

    return counts, per_seq_b


def write_csvs(counts: dict, per_seq_b: list) -> tuple[Path, Path]:
    ensure_out_dirs()
    csv_main = FIG_DATA_DIR / "regime_routing.csv"
    csv_seq = FIG_DATA_DIR / "regime_routing_per_seq_b_count.csv"
    with open(csv_main, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "path_kind", "regime", "count"])
        for y in [0, 1]:
            for pk in ["per_frame", "sat_accepting"]:
                for r in ["A", "AMB", "B"]:
                    w.writerow([y, pk, r, counts[(y, pk, r)]])
    with open(csv_seq, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "n_regime_b_on_sat_path", "T"])
        for y, n_b, T in per_seq_b:
            w.writerow([y, n_b, T])
    return csv_main, csv_seq


def render_pdf(counts: dict, out_pdf: Path) -> bool:
    """Two-panel stacked horizontal bars: per-frame distribution (left) and
    SAT-accepting-path distribution (right), both stratified by sequence label."""
    try:
        import matplotlib as mpl

        mpl.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib unavailable; skipping PDF render.")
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

    # Okabe--Ito accents matching plot_clg_widths_alts.py
    color_A = "#0072B2"
    color_AMB = "#999999"
    color_B = "#CC79A7"

    def _fractions(path_kind: str) -> list[tuple[int, list[float]]]:
        out = []
        for y in [1, 0]:  # y=1 on top, y=0 bottom
            total = sum(counts[(y, path_kind, r)] for r in ["A", "AMB", "B"])
            if total == 0:
                out.append((y, [0.0, 0.0, 0.0]))
            else:
                out.append((y, [counts[(y, path_kind, r)] / total for r in ["A", "AMB", "B"]]))
        return out

    panels = [
        ("Per frame (all transitions)", _fractions("per_frame")),
        ("SAT-accepting path", _fractions("sat_accepting")),
    ]

    with mpl.rc_context(PUB_RC):
        fig, axes = plt.subplots(1, 2, figsize=(6.6, 1.6), constrained_layout=False, sharey=True)
        for ax, (title, fractions) in zip(axes, panels):
            y_pos = list(range(len(fractions)))
            ylabels = [f"$y{{=}}{y}$" for y, _ in fractions]
            a = [f[0] for _, f in fractions]
            amb = [f[1] for _, f in fractions]
            b = [f[2] for _, f in fractions]
            ax.barh(y_pos, a, color=color_A, label="A", height=0.7)
            ax.barh(y_pos, amb, left=a, color=color_AMB, label="ambig.", height=0.7)
            ax.barh(y_pos, b, left=[ai + ambi for ai, ambi in zip(a, amb)], color=color_B, label="B", height=0.7)

            for i, (ai, ambi, bi) in enumerate(zip(a, amb, b)):
                if ai >= 0.08:
                    ax.text(ai / 2, i, f"{ai*100:.0f}%", va="center", ha="center", fontsize=8.5, color="white")
                if bi >= 0.06:
                    ax.text(ai + ambi + bi / 2, i, f"{bi*100:.0f}%", va="center", ha="center", fontsize=8.5, color="white")
                elif bi > 0.001:
                    ax.text(0.99, i, f"{bi*100:.1f}%", va="center", ha="right", fontsize=7.5, color="black")

            ax.set_yticks(y_pos)
            ax.set_yticklabels(ylabels)
            ax.set_xlim(0, 1.0)
            ax.set_xlabel("Fraction of (frame, transition) pairs")
            ax.set_title(title, pad=4)
            ax.invert_yaxis()
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.tick_params(axis="x", which="both", length=3)

        # Shared legend at top
        handles, lab = axes[0].get_legend_handles_labels()
        fig.legend(
            handles, lab,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.04),
            ncol=3,
            frameon=False,
            handlelength=1.2,
            handletextpad=0.5,
            columnspacing=1.4,
        )
        fig.subplots_adjust(left=0.085, right=0.985, top=0.78, bottom=0.30, wspace=0.18)
        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_pdf, bbox_inches="tight")
        plt.close(fig)
    return True


FIG_TEX = r"""% Auto-generated --- experiments/run_regime_routing.py
\begin{figure}[!htbp]
  \centering
  \includegraphics[width=\linewidth]{figures/gen/regime_routing.pdf}
  \caption{Regime distribution on NeSyA-MNIST, stratified by sequence label.  \emph{Left:} every (frame, transition) pair across the test set.  \emph{Right:} only transitions on the SAT-accepting path (Viterbi over accepting trajectories).  Regime A: $p_{\mathcal{S}_m}\!\geq\!0.99$; ambiguous: $0.01\!<\!p_{\mathcal{S}_m}\!<\!0.99$; regime B: $p_{\mathcal{S}_m}\!\leq\!0.01$.}
  \label{fig:regime-routing}
\end{figure}
"""


def main() -> None:
    counts, per_seq_b = compute_data()
    csv_main, csv_seq = write_csvs(counts, per_seq_b)
    print(f"Wrote {csv_main}")
    print(f"Wrote {csv_seq}")

    out_pdf = FIG_GEN_DIR / "regime_routing.pdf"
    if render_pdf(counts, out_pdf):
        print(f"Wrote {out_pdf}")

    out_tex = FIGURES_DIR / "regime_routing.tex"
    out_tex.write_text(FIG_TEX, encoding="utf-8")
    print(f"Wrote {out_tex}")

    for path_kind, label in [("per_frame", "Per-frame (all transitions)"), ("sat_accepting", "SAT-accepting path")]:
        print(f"\n=== {label} regime distribution ===")
        for y in [0, 1]:
            total = sum(counts[(y, path_kind, r)] for r in ["A", "AMB", "B"])
            print(f"y={y} ({total} transitions):")
            for r in ["A", "AMB", "B"]:
                n = counts[(y, path_kind, r)]
                pct = (n / total * 100) if total > 0 else 0
                print(f"  {r}: {n}/{total} = {pct:.2f}%")

    print("\n=== Sequences with ≥1 regime-B transition on SAT-accepting path ===")
    for y in [0, 1]:
        seqs_y = [c for label, c, T in per_seq_b if label == y]
        any_b = sum(1 for c in seqs_y if c >= 1)
        print(f"y={y}: {any_b}/{len(seqs_y)} ({any_b/len(seqs_y)*100:.2f}%)")


if __name__ == "__main__":
    main()
