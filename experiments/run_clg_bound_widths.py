#!/usr/bin/env python3
r"""
Per-transition CROWN bound widths for baseline vs CLG.

For each test image x and each automaton transition m, computes the CROWN
interval bound [s^l_m, s^u_m] on log P(m | x) under two transition-score heads
that share the same CNN, the same joint-logit construction z = G u, and the
same input epsilon-ball:

  baseline:  s_m = LSE_{S_m}(z) - LSE_F(z)
  CLG:       s_m = -softplus(LSE_{S_m^c}(z) - LSE_{S_m}(z))

This isolates the per-step relaxation effect from any compounding through the
log-semiring DP / temporal aggregation, and directly tests the structural
claim behind the CLG slack bound.

Outputs (under results/figures/data/):
  clg_bound_widths_{tag}.csv   long-form: image_idx, eps, trans_idx,
                               baseline_lb, baseline_ub, clg_lb, clg_ub,
                               baseline_width, clg_width, log10_ratio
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
import torch.nn as nn

# Allow running as script without package install
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments._common import (
    FIG_DATA_DIR,
    MNIST_CONFIG,
    ensure_out_dirs,
)


# ---------------------------------------------------------------------------
# Lazy imports of project modules (heavy: torch, auto_LiRPA, system loader).
# ---------------------------------------------------------------------------

def _project_imports():
    from auto_LiRPA import BoundedModule, BoundedTensor, PerturbationLpNorm
    from src.log_semiring_automaton import (
        LogSemiringTemporalSystem,
        TransitionBoundsModule,
        register_dc_gap_op,
        register_logsumexp_op,
    )
    from src.verification.config import load_system_spec
    from src.verification.system import build_system

    return {
        "BoundedModule": BoundedModule,
        "BoundedTensor": BoundedTensor,
        "PerturbationLpNorm": PerturbationLpNorm,
        "LogSemiringTemporalSystem": LogSemiringTemporalSystem,
        "TransitionBoundsModule": TransitionBoundsModule,
        "register_dc_gap_op": register_dc_gap_op,
        "register_logsumexp_op": register_logsumexp_op,
        "load_system_spec": load_system_spec,
        "build_system": build_system,
    }


# ---------------------------------------------------------------------------
# Baseline transition-bounds module: s_m = LSE_{S_m}(z) - LSE_F(z)
# Same CNN, same joint logits z = sum_g logits[:, s:e] @ W_g, but uses the
# textbook two-LSE subtraction instead of the contrastive-gap form.
# ---------------------------------------------------------------------------

class BaselineTransitionBoundsModule(nn.Module):
    """Baseline analogue of TransitionBoundsModule using LSE_{S_m} - LSE_F.

    Per-transition LSE_S is computed by gathering the satisfying coordinates
    via a precomputed (K, nc_m) one-hot selector and matmul, then LSE over the
    nc_m-vector. This mirrors the existing _compute_all_trans_scores pattern
    in src/log_semiring_automaton.py and avoids the broadcast-add of a large
    constant mask buffer that CROWN's backward pass cannot bias-propagate.
    """

    def __init__(self, base_cnn, group_slices, W_groups, trans_combo_masks):
        super().__init__()
        self.base_cnn = base_cnn
        self.group_slices = group_slices
        for i, W in enumerate(W_groups):
            self.register_buffer(f"W_group_{i}", W)

        # Build per-transition (K, nc_m) one-hot selectors.
        # trans_combo_masks: (num_trans, K) binary
        num_trans, K = trans_combo_masks.shape
        self.num_trans = int(num_trans)
        self._nc_per_trans: list[int] = []
        for m in range(num_trans):
            mask_m = trans_combo_masks[m]
            idx = mask_m.nonzero(as_tuple=False).squeeze(-1)
            nc_m = int(idx.numel())
            self._nc_per_trans.append(nc_m)
            sel = torch.zeros(K, max(nc_m, 1), dtype=trans_combo_masks.dtype)
            if nc_m > 0:
                sel[idx, torch.arange(nc_m)] = 1.0
            self.register_buffer(f"S_trans_{m}", sel)  # (K, nc_m)

    def forward(self, x):
        """x: (B, C, H, W); returns (B, num_trans) baseline log P(transition)."""
        logits = self.base_cnn(x)  # (B, num_classes)

        # Joint logits z = sum_g logits[:, s:e] @ W_g, shape (B, K)
        z = None
        for i, (_, s, e) in enumerate(self.group_slices):
            W = getattr(self, f"W_group_{i}")
            term = torch.matmul(logits[:, s:e], W)
            z = term if z is None else z + term

        # LSE_F(z): full-K, shape (B,)
        lse_F = torch.logsumexp(z, dim=-1)

        # LSE_{S_m}(z) per transition via one-hot gather + LSE over selected.
        per_trans = []
        for m in range(self.num_trans):
            sel = getattr(self, f"S_trans_{m}")  # (K, nc_m)
            nc_m = self._nc_per_trans[m]
            selected = torch.matmul(z, sel)  # (B, max(nc_m, 1))
            if nc_m <= 1:
                # Empty or singleton: LSE is just the single value.
                lse_S_m = selected.squeeze(-1)
            else:
                lse_S_m = torch.logsumexp(selected, dim=-1)
            per_trans.append(lse_S_m)
        lse_S = torch.stack(per_trans, dim=-1)  # (B, num_trans)

        return lse_S - lse_F.unsqueeze(-1)  # (B, num_trans)


# ---------------------------------------------------------------------------
# Run-loop: build baseline and CLG bounded modules from the same system, run
# CROWN on a batch of images at a fixed epsilon, return per-(image, trans)
# interval bounds for both heads.
# ---------------------------------------------------------------------------

def _build_modules(system, device, deps):
    """Return (clg_bm, baseline_bm, num_trans, dummy_img) sharing one CNN."""
    LogSemiringTemporalSystem = deps["LogSemiringTemporalSystem"]
    BoundedModule = deps["BoundedModule"]

    logits_model = system.model_factory.build_logits().to(device).eval()
    log_system = LogSemiringTemporalSystem(
        cnn_model=logits_model,
        automaton=system.automaton,
        symbol_map=system.symbol_map,
        symbol_config=system.symbol_config,
        use_path_unroll=False,
        max_path_unroll_length=64,
        input_shape=tuple(system.data.sequences.shape[2:]),
        use_contrastive_gap=True,
        use_temporal_op=False,
    ).to(device).eval()

    clg_module = log_system.build_transition_bounds_module().to(device).eval()
    baseline_module = BaselineTransitionBoundsModule(
        log_system.cnn.td_cnn.base,
        log_system.group_slices,
        [getattr(log_system, f"W_group_{i}") for i in range(len(log_system.group_slices))],
        log_system.trans_combo_masks,
    ).to(device).eval()

    dummy_img = system.data.sequences[0, 0:1].to(device)

    # Sanity check: both heads should agree pointwise (the CLG score equals the baseline score).
    with torch.no_grad():
        diff = (clg_module(dummy_img) - baseline_module(dummy_img)).abs().max().item()
    if diff > 1e-4:
        raise RuntimeError(
            f"baseline and CLG heads disagree by {diff:.3e} at the dummy image; "
            "they are mathematically equivalent (implementation bug)."
        )

    # Match engine's bound_opts; "patches" mode breaks for B>=8 on this CNN.
    bound_opts = {
        "conv_mode": "conv",
        "sparse_intermediate_bounds": True,
        "sparse_conv_intermediate_bounds": True,
        "minimum_sparsity": 0.9,
        "optimize_bound_args": {"enable_beta_crown": False, "iteration": 0},
    }
    if device.type == "cuda":
        bound_opts.update({
            "crown_batch_size": 256,
            "max_crown_size": 2000,
            "batched_crown_max_vram_ratio": 0.6,
        })
    clg_bm = BoundedModule(clg_module, (dummy_img,), bound_opts=bound_opts)
    clg_bm.eval()
    baseline_bm = BoundedModule(baseline_module, (dummy_img,), bound_opts=bound_opts)
    baseline_bm.eval()
    num_trans = log_system.trans_combo_masks.shape[0]
    return clg_bm, baseline_bm, num_trans, dummy_img


def _crown_bounds(bm, imgs, eps, method, deps):
    BoundedTensor = deps["BoundedTensor"]
    PerturbationLpNorm = deps["PerturbationLpNorm"]
    ptb = PerturbationLpNorm(norm=np.inf, eps=eps)
    b_in = BoundedTensor(imgs, ptb)
    lb, ub = bm.compute_bounds(x=(b_in,), method=method)
    return lb.detach(), ub.detach()


def _gather_image_pool(system, num_images, device):
    """Take the first `num_images` frames from the test split (one frame per
    sequence, the t=0 frame).  Sufficient for per-image bound-width study:
    the CNN is time-distributed, so any frame index would give the same
    distribution of widths."""
    seqs = system.data.sequences.to(device)  # (N, T, C, H, W)
    n_total = min(num_images, seqs.shape[0])
    return seqs[:n_total, 0]  # (n_total, C, H, W)


def run(args):
    deps = _project_imports()

    spec = deps["load_system_spec"](Path(args.config))
    # Minimal args object for the data loader; mirrors nesyveri defaults.
    class _A:
        pass
    a = _A()
    a.seed = args.seed
    a.batch_size = args.batch_size
    a.num_sequences = max(args.num_images, 1)
    system = deps["build_system"](spec, apply_logic_constraints=False, args=a)

    deps["register_logsumexp_op"]()
    deps["register_dc_gap_op"]()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[clg-widths] device={device}", flush=True)

    clg_bm, baseline_bm, num_trans, _ = _build_modules(system, device, deps)
    print(f"[clg-widths] num_trans={num_trans}", flush=True)

    pool = _gather_image_pool(system, args.num_images, device)
    n_images = pool.shape[0]
    epsilons = [float(x) for x in args.epsilons.split(",")]
    print(f"[clg-widths] n_images={n_images}, epsilons={epsilons}", flush=True)

    rows: list[dict] = []
    for eps in epsilons:
        for start in range(0, n_images, args.batch_size):
            end = min(start + args.batch_size, n_images)
            imgs = pool[start:end]
            t0 = time.time()
            b_lb, b_ub = _crown_bounds(baseline_bm, imgs, eps, args.lirpa_method, deps)
            c_lb, c_ub = _crown_bounds(clg_bm, imgs, eps, args.lirpa_method, deps)
            elapsed = time.time() - t0
            for i in range(end - start):
                img_idx = start + i
                for m in range(num_trans):
                    bw = float(b_ub[i, m] - b_lb[i, m])
                    cw = float(c_ub[i, m] - c_lb[i, m])
                    if bw <= 0 or cw <= 0 or not math.isfinite(bw) or not math.isfinite(cw):
                        log10_ratio = ""
                    else:
                        log10_ratio = f"{math.log10(cw / bw):.6f}"
                    rows.append(
                        {
                            "image_idx": img_idx,
                            "epsilon": eps,
                            "trans_idx": m,
                            "baseline_lb": float(b_lb[i, m]),
                            "baseline_ub": float(b_ub[i, m]),
                            "clg_lb": float(c_lb[i, m]),
                            "clg_ub": float(c_ub[i, m]),
                            "baseline_width": bw,
                            "clg_width": cw,
                            "log10_ratio": log10_ratio,
                        }
                    )
            print(
                f"  eps={eps} batch [{start}:{end}] in {elapsed:.1f}s",
                flush=True,
            )

    return rows


def write_dry_rows(args) -> list[dict]:
    """Synthesize plausible placeholder rows so the figures render."""
    rng = np.random.default_rng(args.seed)
    epsilons = [float(x) for x in args.epsilons.split(",")]
    num_trans = 12  # placeholder count; recalculated for real runs
    rows: list[dict] = []
    for eps in epsilons:
        # Placeholder: baseline width grows ~linearly with eps; CLG ~2/3 of it
        # with multiplicative noise. Keeps figures readable in dry-run.
        scale_b = 0.6 * (eps / 0.001)
        for img_idx in range(min(args.num_images, 64)):
            for m in range(num_trans):
                bw = float(np.clip(scale_b * rng.lognormal(0.0, 0.4), 1e-3, 1e3))
                cw = float(np.clip(bw * rng.lognormal(np.log(0.65), 0.25), 1e-4, 1e3))
                rows.append(
                    {
                        "image_idx": img_idx,
                        "epsilon": eps,
                        "trans_idx": m,
                        "baseline_lb": -bw / 2,
                        "baseline_ub": bw / 2,
                        "clg_lb": -cw / 2,
                        "clg_ub": cw / 2,
                        "baseline_width": bw,
                        "clg_width": cw,
                        "log10_ratio": f"{math.log10(cw / bw):.6f}",
                    }
                )
    return rows


CSV_FIELDS = [
    "image_idx",
    "epsilon",
    "trans_idx",
    "baseline_lb",
    "baseline_ub",
    "clg_lb",
    "clg_ub",
    "baseline_width",
    "clg_width",
    "log10_ratio",
]


def main() -> None:
    p = argparse.ArgumentParser(description="Per-transition bound widths (baseline vs CLG)")
    p.add_argument("--config", type=str, default=str(MNIST_CONFIG),
                   help="System YAML (default: standard MNIST).")
    p.add_argument("--epsilons", type=str, default="0.001,0.002,0.005,0.01")
    p.add_argument("--num-images", type=int, default=2000,
                   help="Number of test images to sample (one frame per sequence).")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lirpa-method", type=str, default="CROWN")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--tag", type=str, default="mnist",
                   help="Output filename suffix: clg_bound_widths_{tag}.csv")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    ensure_out_dirs()
    out_csv = FIG_DATA_DIR / f"clg_bound_widths_{args.tag}.csv"

    if args.dry_run:
        rows = write_dry_rows(args)
        print(f"[clg-widths] dry-run wrote {len(rows)} placeholder rows", flush=True)
    else:
        rows = run(args)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"Wrote {out_csv} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
