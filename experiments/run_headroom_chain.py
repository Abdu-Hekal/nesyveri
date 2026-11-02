#!/usr/bin/env python3
"""Clean log P(accept) (the certificate 'budget') per A2 chain length.

Separates A2's decline into spending (per-step width, from the bound dumps) vs
budget (clean margin h): as chain length grows, more mandatory advancement guards
each subtract from clean log P_acc, so the y=1 budget shrinks while y=0 headroom
grows.  Clean forward pass only (no perturbation).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from statistics import median

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments._common import FIG_DATA_DIR  # noqa: E402
from src.log_semiring_automaton import LogSemiringTemporalSystem  # noqa: E402
from src.verification.config import load_system_spec  # noqa: E402
from src.verification.system import build_system  # noqa: E402


def clean_log_p_acc(cfg_path: str, num_sequences=1000, seed=123):
    spec = load_system_spec(cfg_path)
    args = argparse.Namespace(num_sequences=num_sequences, seed=seed, custom_data=None,
                              batch_size=1, config=cfg_path)
    sysc = build_system(spec, apply_logic_constraints=True, args=args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lm = sysc.model_factory.build_logits().to(device).eval()
    ls = LogSemiringTemporalSystem(
        cnn_model=lm, automaton=sysc.automaton, symbol_map=sysc.symbol_map,
        symbol_config=sysc.symbol_config, use_path_unroll=False,
        input_shape=sysc.data.sequences.shape[2:],
        use_contrastive_gap=False, use_temporal_op=False,
    ).to(device).eval()
    seqs = sysc.data.sequences.to(device); mask = sysc.data.mask.to(device)
    labels = sysc.data.labels.cpu().numpy()
    N = seqs.shape[0]; lp = np.zeros(N)
    with torch.no_grad():
        for i in range(0, N, 64):
            j = min(i + 64, N)
            lp[i:j] = ls(seqs[i:j], mask[i:j]).squeeze(-1).cpu().numpy()
    return labels, lp


def main():
    out = FIG_DATA_DIR / "expA2_headroom.csv"
    rows = []
    for L in (5, 10, 15):
        cfg = str(ROOT / "examples" / "MNIST_ABLATION" / f"expA2_L{L}" / "system.yaml")
        labels, lp = clean_log_p_acc(cfg)
        for lab in (1, 0):
            v = lp[labels == lab]
            v = v[np.isfinite(v)]
            rows.append({"L": L, "label": lab, "n": len(v),
                         "median_clean_log_p_acc": float(np.median(v)),
                         "mean": float(np.mean(v))})
            print(f"L={L:2d} y={lab}: median clean log P_acc = {np.median(v):8.3f}  (n={len(v)})")
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["L", "label", "n", "median_clean_log_p_acc", "mean"])
        w.writeheader(); w.writerows(rows)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
