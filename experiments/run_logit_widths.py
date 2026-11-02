#!/usr/bin/env python3
r"""CROWN interval width at the CNN logit layer.

The clg_bound_widths study measures width at the transition score s_m, i.e.
*downstream* of the CNN, so the CNN's own relaxation is nested inside it and
cannot be subtracted out. This script measures the CNN-side input instead: the
raw width of the 5 event logits under CROWN, before any LSE/score map (one pass,
no epsilon sweep by default).

Output: results/figures/data/logit_widths.csv  (image_idx, epsilon, logit_idx, lb, ub, width)
Prints median logit-layer width per epsilon.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from statistics import median

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments._common import FIG_DATA_DIR, MNIST_CONFIG, ensure_out_dirs  # noqa: E402


def run(args):
    from auto_LiRPA import BoundedModule, BoundedTensor, PerturbationLpNorm
    from src.log_semiring_automaton import LogSemiringTemporalSystem
    from src.verification.config import load_system_spec
    from src.verification.system import build_system

    spec = load_system_spec(Path(args.config))

    class _A:
        pass

    a = _A()
    a.seed = args.seed
    a.batch_size = args.batch_size
    a.num_sequences = max(args.num_images, 1)
    a.config = str(args.config)
    system = build_system(spec, apply_logic_constraints=False, args=a)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logits_model = system.model_factory.build_logits().to(device).eval()
    log_system = LogSemiringTemporalSystem(
        cnn_model=logits_model,
        automaton=system.automaton,
        symbol_map=system.symbol_map,
        symbol_config=system.symbol_config,
        use_path_unroll=False,
        input_shape=tuple(system.data.sequences.shape[2:]),
        use_contrastive_gap=True,
        use_temporal_op=False,
    ).to(device).eval()

    # The base CNN maps (B, C, H, W) -> (B, num_classes) event logits.
    base_cnn = log_system.cnn.td_cnn.base.to(device).eval()

    seqs = system.data.sequences.to(device)
    n = min(args.num_images, seqs.shape[0])
    pool = seqs[:n, 0]  # one frame per sequence; CNN is time-distributed

    bound_opts = {"conv_mode": "conv", "sparse_intermediate_bounds": True}
    bm = BoundedModule(base_cnn, (pool[0:1],), bound_opts=bound_opts)
    bm.eval()

    epsilons = [float(x) for x in args.epsilons.split(",")]
    rows = []
    per_eps_widths: dict[float, list[float]] = {e: [] for e in epsilons}
    for eps in epsilons:
        ptb = PerturbationLpNorm(norm=np.inf, eps=eps)
        for start in range(0, n, args.batch_size):
            end = min(start + args.batch_size, n)
            b_in = BoundedTensor(pool[start:end], ptb)
            lb, ub = bm.compute_bounds(x=(b_in,), method=args.lirpa_method)
            lb = lb.detach()
            ub = ub.detach()
            for i in range(end - start):
                for k in range(lb.shape[1]):
                    w = float(ub[i, k] - lb[i, k])
                    per_eps_widths[eps].append(w)
                    rows.append({
                        "image_idx": start + i,
                        "epsilon": eps,
                        "logit_idx": k,
                        "lb": float(lb[i, k]),
                        "ub": float(ub[i, k]),
                        "width": w,
                    })
        print(f"[logit-widths] eps={eps}: n_logits={len(per_eps_widths[eps])} "
              f"median_width={median(per_eps_widths[eps]):.4f} "
              f"mean_width={np.mean(per_eps_widths[eps]):.4f}", flush=True)
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default=str(MNIST_CONFIG))
    p.add_argument("--epsilons", type=str, default="0.005")
    p.add_argument("--num-images", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lirpa-method", type=str, default="CROWN")
    p.add_argument("--seed", type=int, default=123)
    args = p.parse_args()

    ensure_out_dirs()
    rows = run(args)
    out_csv = FIG_DATA_DIR / "logit_widths.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image_idx", "epsilon", "logit_idx", "lb", "ub", "width"])
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {out_csv} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
