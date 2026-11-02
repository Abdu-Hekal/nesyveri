#!/usr/bin/env python3
"""NeSy verification CLI entry point."""

import argparse

from src.verification.config import load_system_spec
from src.verification.engine import run_verification
from src.verification.system import build_system


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="NeSy Verification")
    parser.add_argument("--config", type=str, required=True, help="Path to system YAML")
    parser.add_argument("--epsilon", type=float, required=True)
    parser.add_argument(
        "--method",
        type=str,
        default="e2e",
        choices=["e2e"],
        help="Verification method (e2e: end-to-end CROWN through the perception network and the log-semiring automaton). Kept as a flag for compatibility with the experiment scripts; only e2e is supported.",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--num-sequences",
        type=int,
        default=None,
        help="Number of sequences to load. If omitted, uses value from the config.",
    )
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--verbose", action="store_true", help="Enable detailed logging for verification steps")
    parser.add_argument(
        "--experiment-json",
        action="store_true",
        help="Print a single JSON line at the end for experiment scripts (verified, total, verified_pct, time_sec, "
        "and per-label totals or rates: total_label_0/1, verified_label_0/1, verified_pct_label_0/1)",
    )
    parser.add_argument(
        "--dump-bounds",
        type=str,
        default=None,
        help="Write a per-sequence CSV (label, lb, ub) of the log P(accept) bounds to this path",
    )
    parser.add_argument(
        "--logits",
        action="store_true",
        dest="use_logits",
        default=False,
        help="Use log-semiring end-to-end verification. Operates entirely in log-space.",
    )
    parser.add_argument(
        "--path-unroll",
        action="store_true",
        default=False,
        help="Use path unrolling for log-semiring verification (requires --logits). "
             "Enumerates all valid paths through the automaton and applies a single "
             "logsumexp at the end, eliminating temporal error accumulation in CROWN bounds. "
             "Best for short sequences (T <= 50) with simple automata.",
    )
    parser.add_argument(
        "--clg",
        action=argparse.BooleanOptionalAction,
        default=True,
        dest="use_contrastive_gap",
        help="Use contrastive gap formulation for recursive and path-unroll modes "
             "(requires --logits). Yields tighter CROWN bounds. Default: enabled. "
             "Use --no-clg to fall back to standard LSE(sat) formulation.",
    )
    parser.set_defaults(use_contrastive_gap=True)
    parser.add_argument(
        "--temporal",
        action=argparse.BooleanOptionalAction,
        default=False,
        dest="use_temporal_op",
        help="Use fused temporal DP custom auto_LiRPA op in recursive log-semiring mode "
             "(default: disabled). Use --temporal to enable fused temporal DP; "
             "step-wise unrolling is used by default.",
    )
    parser.add_argument(
        "--max-path-len",
        type=int,
        default=50,
        dest="max_path_unroll_length",
        help="Maximum sequence length for path unrolling (default: 50). "
             "Longer sequences will raise an error if --path-unroll is enabled.",
    )
    parser.add_argument(
        "--trans-simplex",
        action=argparse.BooleanOptionalAction,
        default=False,
        dest="trans_simplex",
        help="Tighten transition log-probability intervals per source state (simplex facet). "
             "Applies to --temporal. Default: off.",
    )
    parser.add_argument(
        "--trans-simplex-iter",
        type=int,
        default=1,
        dest="trans_simplex_iter",
        help="Iterations for transition simplex tightening (default: 1; ignored if --no-trans-simplex).",
    )
    parser.add_argument(
        "--trans-simplex-bidir",
        action="store_true",
        dest="trans_simplex_bidir",
        default=False,
        help="Bidirectional transition tightening (LB+UB) where automaton outgoing partitions are exhaustive.",
    )
    parser.add_argument(
        "--state-simplex",
        action=argparse.BooleanOptionalAction,
        default=False,
        dest="state_simplex",
        help="Interval-DP state exclusivity (cap state UBs using other state LBs). "
             "Applies to --temporal. Default: off.",
    )
    parser.add_argument(
        "--crown-batch-size",
        type=int,
        default=None,
        dest="crown_batch_size",
        help="Spec-dim chunk size for CROWN backward. Lower values trade wall time "
             "for peak GPU memory. Identical bounds; only memory and time differ. "
             "Default: None (uses auto_LiRPA default of 256).",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.path_unroll and not args.use_logits:
        parser.error("--path-unroll requires --logits")

    spec = load_system_spec(args.config)
    # Apply logic constraints when the config specifies logic_constraints_groups
    # (needed for determinism when symbol groups are mutually exclusive, e.g. CAVIAR).
    use_logic_constraints = (
        spec.automaton.logic_constraints_groups is not None
        and len(spec.automaton.logic_constraints_groups) > 0
    )
    system = build_system(spec, apply_logic_constraints=use_logic_constraints, args=args)
    run_verification(args, system)


if __name__ == "__main__":
    main()
