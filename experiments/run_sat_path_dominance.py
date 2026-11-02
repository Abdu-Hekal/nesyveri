#!/usr/bin/env python3
r"""SAT-path-dominance check: compare actual end-to-end CROWN bound on
$\log\mathbb{P}_{\mathrm{acc}}$ against the predicted bound obtained by summing
per-step CROWN bounds along the SAT-accepting path identified via Viterbi
over clean $p_{\mathcal{S}_m}^{(t)}$.

If the LSE-DP recurrence is dominated by its max-path term (i.e., LSE $\approx$
max in the trained-model regime), the predicted and actual bounds should
agree closely.

Outputs:
  results/figures/data/sat_path_dominance.csv   per-sequence (label, predicted/actual LB/UB)
  results/figures/gen/sat_path_dominance.pdf    scatter: predicted vs actual width
  results/figures/sat_path_dominance.tex
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from experiments._common import FIG_DATA_DIR, FIG_GEN_DIR, FIGURES_DIR, ensure_out_dirs
from src.log_semiring_automaton import LogSemiringTemporalSystem
from src.verification.config import load_system_spec
from src.verification.system import build_system

LOG_ZERO_NEG = -1e9


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-sequences", type=int, default=2000)
    parser.add_argument("--epsilon", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    from auto_LiRPA import BoundedModule, BoundedTensor, PerturbationLpNorm
    from src.log_semiring_automaton import register_dc_gap_op, register_logsumexp_op
    register_logsumexp_op()
    register_dc_gap_op()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = load_system_spec(str(PROJECT_ROOT / "examples" / "MNIST" / "system.yaml"))
    a = argparse.Namespace(num_sequences=args.num_sequences, seed=args.seed,
                           custom_data=None, batch_size=1)
    sysc = build_system(spec, apply_logic_constraints=True, args=a)
    logits_model = sysc.model_factory.build_logits().to(device).eval()
    log_system = LogSemiringTemporalSystem(
        cnn_model=logits_model,
        automaton=sysc.automaton,
        symbol_map=sysc.symbol_map,
        symbol_config=sysc.symbol_config,
        use_path_unroll=False,
        max_path_unroll_length=50,
        input_shape=sysc.data.sequences.shape[2:],
        use_contrastive_gap=True,   # CLG transition scores
        use_temporal_op=False,
        aux_dummy_for_trace=None,
    ).to(device).eval()

    sequences = sysc.data.sequences.to(device)
    mask = sysc.data.mask.to(device)
    labels = sysc.data.labels.cpu().numpy()
    N, T_max = sequences.shape[:2]

    transitions_list = log_system._transitions_list
    num_states = log_system.num_states
    accepting = log_system._accepting_mask.cpu().numpy().astype(bool)
    M = len(transitions_list)
    src_idx = np.array([s for s, d, _, _ in transitions_list])
    dst_idx = np.array([d for s, d, _, _ in transitions_list])

    bound_opts = {
        "conv_mode": "conv",
        "sparse_intermediate_bounds": True,
        "sparse_conv_intermediate_bounds": True,
        "minimum_sparsity": 0.9,
        "crown_batch_size": 256,
        "max_crown_size": 2000,
        "batched_crown_max_vram_ratio": 0.6,
    }

    # ---- Per-step CROWN: BoundedModule on the CLG transition head ----
    trans_module = log_system.build_transition_bounds_module().to(device).eval()
    dummy_img = sequences[0:1, 0]
    trans_bm = BoundedModule(trans_module, (dummy_img,), bound_opts=bound_opts)
    trans_bm.eval()

    # ---- End-to-end CROWN: BoundedModule on the full log_system ----
    dummy_seq = sequences[0:1]                  # (1, T_max, C, H, W)
    dummy_mask = mask[0:1].to(device)           # (1, T_max)
    dummy_target = torch.zeros((1, 1, T_max), dtype=torch.long, device=device)
    dummy_pmask = torch.ones((1, 1), dtype=torch.float, device=device)
    full_bm = BoundedModule(
        log_system,
        (dummy_seq, dummy_mask, dummy_target, dummy_pmask),
        bound_opts=bound_opts,
    )
    full_bm.eval()

    ptb = PerturbationLpNorm(norm=np.inf, eps=args.epsilon)

    # Balance labels: take min(num_per_label) of each
    target_per_label = args.num_sequences // 2
    indices = []
    for y in [0, 1]:
        idxs = np.where(labels == y)[0]
        indices.extend(idxs[:target_per_label].tolist())

    # ---- Compute clean p_S_m for SAT-path Viterbi ----
    print(f"Computing clean p_S_m on {len(indices)} sequences ...")
    with torch.no_grad():
        flat = sequences.reshape(N * T_max, *sequences.shape[2:])
        chunks = []
        for i in range(0, flat.shape[0], 1024):
            chunks.append(trans_module(flat[i:i+1024]))
        log_p_clean_all = torch.cat(chunks).reshape(N, T_max, M).cpu().numpy()
    p_clean = np.exp(np.clip(log_p_clean_all, -50, 0))

    rows = []
    init_log_state = np.full(num_states, LOG_ZERO_NEG)
    init_log_state[int(np.argmax(log_system.initial_log_state.detach().cpu().numpy()))] = 0.0

    print(f"Running per-step + end-to-end CROWN at epsilon={args.epsilon} ...")
    t0 = time.time()
    for k, n in enumerate(indices):
        T_n = int(mask[n].cpu().numpy().sum())
        if T_n == 0:
            continue

        # SAT-accepting path via Viterbi over clean p_S_m
        log_p_n = np.log(np.clip(p_clean[n, :T_n], 1e-30, 1.0))
        log_alpha = np.full((T_n + 1, num_states), LOG_ZERO_NEG)
        log_alpha[0] = init_log_state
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
        sat_path_m = []
        for t in range(T_n, 0, -1):
            s, m = parent[t, q]
            sat_path_m.append(int(m))
            q = int(s)
        sat_path_m.reverse()  # m_t for t=0..T_n-1

        # Per-step CROWN on each frame
        seq_imgs = sequences[n, :T_n].to(device)  # (T_n, C, H, W)
        with torch.no_grad():
            b_in = BoundedTensor(seq_imgs, ptb)
            per_lb, per_ub = trans_bm.compute_bounds(x=(b_in,), method="CROWN")
        per_lb = per_lb.cpu().numpy()  # (T_n, M)
        per_ub = per_ub.cpu().numpy()
        # Sum along SAT path
        pred_lb = sum(per_lb[t, sat_path_m[t]] for t in range(T_n))
        pred_ub = sum(per_ub[t, sat_path_m[t]] for t in range(T_n))

        # End-to-end CROWN on this sequence
        seq_in = sequences[n:n+1].to(device)
        seq_mask = mask[n:n+1].to(device)
        target = torch.zeros((1, 1, T_max), dtype=torch.long, device=device)
        pmask = torch.ones((1, 1), dtype=torch.float, device=device)
        with torch.no_grad():
            b_seq = BoundedTensor(seq_in, ptb)
            actual_lb, actual_ub = full_bm.compute_bounds(
                x=(b_seq, seq_mask, target, pmask), method="CROWN",
            )
        actual_lb = float(actual_lb.flatten()[0].item())
        actual_ub = float(actual_ub.flatten()[0].item())

        rows.append({
            "seq_idx": n,
            "label": int(labels[n]),
            "T": T_n,
            "n_regime_b_on_sat_path": sum(1 for t in range(T_n)
                                         if p_clean[n, t, sat_path_m[t]] <= 0.01),
            "predicted_lb": float(pred_lb),
            "predicted_ub": float(pred_ub),
            "actual_lb": actual_lb,
            "actual_ub": actual_ub,
        })

        if (k + 1) % 25 == 0:
            elapsed = time.time() - t0
            print(f"  {k+1}/{len(indices)} ({elapsed:.1f}s elapsed)")

    # Save CSV
    ensure_out_dirs()
    out_csv = FIG_DATA_DIR / "sat_path_dominance.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {out_csv}")

    # Summary stats
    actual_lb = np.array([r["actual_lb"] for r in rows])
    actual_ub = np.array([r["actual_ub"] for r in rows])
    pred_lb = np.array([r["predicted_lb"] for r in rows])
    pred_ub = np.array([r["predicted_ub"] for r in rows])
    labels_arr = np.array([r["label"] for r in rows])

    print("\n=== Predicted vs Actual bounds (CLG, recursive) ===")
    for y in [0, 1]:
        mask_y = labels_arr == y
        if mask_y.sum() == 0:
            continue
        lb_diff = (actual_lb - pred_lb)[mask_y]
        ub_diff = (pred_ub - actual_ub)[mask_y]
        print(f"y={y} ({mask_y.sum()} sequences):")
        print(f"  LB:  predicted={pred_lb[mask_y].mean():.3f}  actual={actual_lb[mask_y].mean():.3f}  "
              f"actual-pred mean={lb_diff.mean():.3f}  median={np.median(lb_diff):.3f}")
        print(f"  UB:  predicted={pred_ub[mask_y].mean():.3f}  actual={actual_ub[mask_y].mean():.3f}  "
              f"pred-actual mean={ub_diff.mean():.3f}  median={np.median(ub_diff):.3f}")

    # Render figure
    render_pdf(rows, FIG_GEN_DIR / "sat_path_dominance.pdf")
    out_tex = FIGURES_DIR / "sat_path_dominance.tex"
    out_tex.write_text(FIG_TEX, encoding="utf-8")
    print(f"Wrote {out_tex}")


def render_pdf(rows, out_pdf: Path) -> bool:
    try:
        import matplotlib as mpl
        mpl.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    PUB_RC = {
        "figure.dpi": 150, "savefig.dpi": 300,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "dejavuserif", "font.size": 9.5,
        "axes.labelsize": 9.5, "axes.titlesize": 9.5,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "legend.fontsize": 8, "axes.linewidth": 0.9,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    }

    color_y0 = "#CC79A7"
    color_y1 = "#0072B2"

    actual_lb = np.array([r["actual_lb"] for r in rows])
    pred_lb = np.array([r["predicted_lb"] for r in rows])
    actual_ub = np.array([r["actual_ub"] for r in rows])
    pred_ub = np.array([r["predicted_ub"] for r in rows])
    labels_arr = np.array([r["label"] for r in rows])

    with mpl.rc_context(PUB_RC):
        fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), constrained_layout=False)

        for ax, (pred, actual, name) in zip(axes,
            [(pred_lb, actual_lb, "Lower bound"),
             (pred_ub, actual_ub, "Upper bound")]):
            for y, color, label in [(0, color_y0, "$y{=}0$"), (1, color_y1, "$y{=}1$")]:
                m = labels_arr == y
                ax.scatter(pred[m], actual[m], s=10, c=color, alpha=0.55,
                           label=label, edgecolors="none")
            lo = min(pred.min(), actual.min())
            hi = max(pred.max(), actual.max())
            pad = 0.05 * (hi - lo)
            ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad],
                    color="gray", linestyle="--", linewidth=0.8, alpha=0.7, label=r"$y{=}x$")
            ax.set_xlim(lo - pad, hi + pad)
            ax.set_ylim(lo - pad, hi + pad)
            ax.set_xlabel(f"Predicted (sum along SAT path) [{name}]")
            ax.set_ylabel(f"Actual (end-to-end CROWN) [{name}]")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.set_aspect("equal")

        axes[0].legend(loc="upper left", frameon=False)
        fig.subplots_adjust(left=0.08, right=0.98, top=0.93, bottom=0.18, wspace=0.30)
        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_pdf, bbox_inches="tight")
        plt.close(fig)
    print(f"Wrote {out_pdf}")
    return True


FIG_TEX = r"""% Auto-generated --- experiments/run_sat_path_dominance.py
\begin{figure}[!htbp]
  \centering
  \includegraphics[width=\linewidth]{figures/gen/sat_path_dominance.pdf}
  \caption{SAT-path-dominance check.  Each point is one test sequence at $\varepsilon{=}0.005$ on NeSyA-MNIST: $x$-axis is the predicted bound obtained by summing per-step CROWN bounds along the SAT-accepting path; $y$-axis is the actual end-to-end CROWN bound on $\log\mathbb{P}_{\mathrm{acc}}$.  Tight clustering on the $y{=}x$ diagonal indicates that the LSE-DP recurrence is operationally dominated by the SAT-accepting path's transitions.}
  \label{fig:sat-path-dominance}
\end{figure}
"""


if __name__ == "__main__":
    main()
