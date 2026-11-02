import argparse
import contextlib
import math
import sys
import os
import time
import json
from pathlib import Path
from dataclasses import dataclass, field
from typing import Callable, Optional
import numpy as np
import torch
from auto_LiRPA import BoundedModule, BoundedTensor, PerturbationLpNorm

# Rich imports for UI
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.layout import Layout
from rich import box

# --- Custom Imports ---
from .system import SystemComponents
from src.differentiable_automaton import TemporalNeSySystem
from src.log_semiring_automaton import (
    LogSemiringTemporalSystem,
    BoundTemporalDP,
    register_logsumexp_op,
    register_dc_gap_op,
    register_temporal_dp_op,
)

# =============================================================================
#  HELPER CLASSES & FUNCTIONS
# =============================================================================

@contextlib.contextmanager
def suppress_output():
    with open(os.devnull, 'w') as devnull:
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        sys.stdout = devnull
        sys.stderr = devnull
        try:
            yield
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr

def _set_global_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# =============================================================================
#  STATISTICS & DISPLAY
# =============================================================================

class VerboseLogger:
    """Unified verbose logging system for all verification methods."""
    
    def __init__(self, console: Console, enabled: bool = False):
        self.console = console
        self.enabled = enabled
    
    def sequence_header(self, seq_idx: int, total: int, elapsed_time: float, label: Optional[int] = None):
        """Print sequence header with consistent formatting."""
        if not self.enabled:
            return
        time_str = format_elapsed_time(elapsed_time)
        label_str = f" | Label: {label}" if label is not None else ""
        self.console.rule(f"[bold]Sequence {seq_idx+1}/{total} | Time: {time_str}{label_str}[/bold]")
    
    def batch_header(self, batch_idx: int, batch_size: int, total: int):
        """Print batch header for batched operations."""
        if not self.enabled:
            return
        end = min(batch_idx + batch_size, total)
        self.console.print(f"[dim]Processing batch: sequences {batch_idx+1}-{end}/{total}[/dim]")
    
    def bounds_result(
        self,
        lb: float,
        ub: float,
        label: int,
        verified: bool = False,
        threshold: float = 0.5,
        threshold_is_log: bool = False,
        check_override: Optional[str] = None,
    ):
        """Print bounds result with consistent formatting."""
        if not self.enabled:
            return
        status = "[green]✓ Verified[/green]" if verified else "[yellow]? Unknown[/yellow]"
        if check_override is not None:
            threshold_check = check_override
        else:
            if threshold_is_log:
                # Log-semiring verification: compare against log(0.5)
                threshold_check = "lb > log(0.5)" if label == 1 else "ub < log(0.5)"
            else:
                threshold_check = (
                    f"lb > {threshold:.3f}" if label == 1 else f"ub < {threshold:.3f}"
                )
        self.console.print(f"  {status} | Bounds: lb={lb:.6f}, ub={ub:.6f} | Check: {threshold_check}")
    
    def verification_result(
        self,
        lb: float,
        ub: float,
        label: int,
        threshold: float = 0.5,
        threshold_is_log: bool = False,
    ):
        """Print final verification result for a sequence."""
        if not self.enabled:
            return
        verified = (label == 1 and lb > threshold) or (label == 0 and ub < threshold)
        self.bounds_result(
            lb,
            ub,
            label,
            verified,
            threshold=threshold,
            threshold_is_log=threshold_is_log,
        )
    
    def info(self, message: str, style: str = "dim"):
        """Print informational message."""
        if not self.enabled:
            return
        self.console.print(f"  [{style}]{message}[/{style}]")
    
    def warning(self, message: str):
        """Print warning message."""
        if not self.enabled:
            return
        self.console.print(f"  [yellow]Warning: {message}[/yellow]")
    
    def error(self, message: str):
        """Print error message."""
        if not self.enabled:
            return
        self.console.print(f"  [red]Error: {message}[/red]")
    
    def success(self, message: str):
        """Print success message."""
        if not self.enabled:
            return
        self.console.print(f"  [green]✓ {message}[/green]")

@dataclass
class VerificationStats:
    total: int = 0
    verified: int = 0
    unknown: int = 0
    total_label_0: int = 0
    total_label_1: int = 0
    verified_label_0: int = 0
    verified_label_1: int = 0

    lbs_label_0: list = field(default_factory=list)
    ubs_label_0: list = field(default_factory=list)
    lbs_label_1: list = field(default_factory=list)
    ubs_label_1: list = field(default_factory=list)

    def add_result(self, label: int, lb: float, ub: float, threshold: float = 0.5):
        self.total += 1
        if label == 0:
            self.total_label_0 += 1
            self.lbs_label_0.append(lb)
            self.ubs_label_0.append(ub)
        else:
            self.total_label_1 += 1
            self.lbs_label_1.append(lb)
            self.ubs_label_1.append(ub)

        result_type = self._classify(label, lb, ub, threshold=threshold)
        if result_type == 'verified':
            self.verified += 1
            if label == 0:
                self.verified_label_0 += 1
            else:
                self.verified_label_1 += 1
        else:
            self.unknown += 1

    def _classify(self, label: int, lb: float, ub: float, threshold: float = 0.5) -> str:
        if threshold == 0.0:
            # CLG mode: prove Ground Truth path is dominant
            # Threshold log(0.5) ≈ -0.693
            if lb > -0.693147:
                return 'verified'
        else:
            # Normal mode: label 1 -> prob > threshold, label 0 -> prob < threshold
            if label == 1:
                if lb > threshold: return 'verified'
            else:
                if ub < threshold: return 'verified'
        return 'unknown'

def format_elapsed_time(elapsed_time: float) -> str:
    """Format elapsed time in seconds to a human-readable string."""
    if elapsed_time < 60:
        return f"{elapsed_time:.1f}s"
    elif elapsed_time < 3600:
        minutes = int(elapsed_time // 60)
        seconds = int(elapsed_time % 60)
        return f"{minutes}m {seconds}s"
    else:
        hours = int(elapsed_time // 3600)
        minutes = int((elapsed_time % 3600) // 60)
        seconds = int(elapsed_time % 60)
        return f"{hours}h {minutes}m {seconds}s"

def create_dashboard(stats: VerificationStats, method: str, epsilon: float, current: int, total: int, elapsed_time: float = 0.0) -> Layout:
    layout = Layout()
    pct_done = 100 * current / total if total > 0 else 0
    time_str = format_elapsed_time(elapsed_time)

    main_table = Table(show_header=False, box=box.ASCII, padding=(0, 1), expand=True)
    main_table.add_column("Key", style="bold cyan")
    main_table.add_column("Value", justify="right")
    main_table.add_row("Progress", f"{current}/{total} ({pct_done:.1f}%)")
    main_table.add_row("Method", f"{method} (eps={epsilon})")
    main_table.add_row("Time Elapsed", time_str)
    main_table.add_section()
    main_table.add_row("[green][V] Verified[/green]", f"{stats.verified}")
    main_table.add_row("[yellow][?] Unknown[/yellow]", f"{stats.unknown}")
    layout.update(Panel(main_table, title="Verification Progress", border_style="blue", box=box.ASCII))
    return layout

def print_summary_table(
    stats: VerificationStats,
    total: int,
    correct: int,
    eps: float,
    method: str,
    elapsed_time: float | None = None,
):
    console = Console()
    console.print()
    console.print(Panel(f"[bold]Method:[/bold] {method}  |  [bold]Epsilon:[/bold] {eps}", title="Verification Complete", style="bold cyan", box=box.ASCII))
    t = Table(title=f"Results (on {correct} correct sequences)", box=box.ASCII)
    t.add_column("Result Type", style="bold")
    t.add_column("Count", justify="right")
    t.add_column("Percentage", justify="right")
    def _row(label, count, style):
        pct = (count / correct * 100) if correct > 0 else 0
        t.add_row(label, str(count), f"{pct:.2f}%", style=style)
    robust_pct = (stats.verified / correct * 100) if correct > 0 else 0.0
    console.print(f"Robustness (%): {robust_pct:.2f}%")
    if elapsed_time is not None and elapsed_time > 0:
        console.print(f"Total verification time: {format_elapsed_time(elapsed_time)} "
                      f"({correct} sequences, {correct / elapsed_time:.2f} seq/s)")
    _row("Verified (Robust)", stats.verified, "green")
    _row("Unknown", stats.unknown, "yellow")
    console.print(t)

# =============================================================================
#  MAIN LOOP WRAPPER
# =============================================================================

def run_verification_loop(
    method: str,
    sequences, labels, masks,
    verify_func: Callable,
    args: argparse.Namespace,
    threshold: float = 0.5,
    threshold_is_log: bool = False,
) -> VerificationStats:
    stats = VerificationStats()
    total = len(sequences)
    console = Console()
    start_time = time.time()
    verbose = getattr(args, "verbose", False)
    verbose_logger = VerboseLogger(console, verbose)

    use_live = not verbose
    live_ctx = Live(create_dashboard(stats, method, args.epsilon, 0, total, 0.0),
                    console=console) if use_live else contextlib.nullcontext()

    with live_ctx as live:
        for i in range(total):
            elapsed_time = time.time() - start_time
            label_for_header = None
            if hasattr(labels, '__getitem__'):
                try:
                    label_for_header = int(labels[i])
                except (IndexError, TypeError):
                    pass
            verbose_logger.sequence_header(i, total, elapsed_time, label_for_header)

            res = verify_func(i)
            label, lb, ub = res[0], res[1], res[2]
            stats.add_result(label, lb, ub, threshold=threshold)

            if verbose:
                verbose_logger.verification_result(
                    lb, ub, label,
                    threshold=threshold,
                    threshold_is_log=threshold_is_log,
                )

            elapsed_time = time.time() - start_time
            if live:
                live.update(create_dashboard(stats, method, args.epsilon, i+1, total, elapsed_time), refresh=True)

    return stats

# =============================================================================
#  MAIN
# =============================================================================

def run_verification(args, system: SystemComponents):
    _set_global_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    console = Console()
    console.print(Panel(f"Device: [bold]{device}[/bold]", style="dim"))

    # 1. Setup Data & Models
    symbol_map = system.symbol_map
    categorical_groups = system.categorical_groups
    sfa = system.automaton

    symbolic_cnn = system.model_factory.build_symbolic().to(device)
    symbolic_cnn.eval()

    padded_sequences = system.data.sequences.to(device).float()
    mask = system.data.mask.to(device).float()
    labels_tensor = system.data.labels.to(device)
    raw_labels = system.data.labels.cpu().tolist()

    # 2. Filter Correctly Classified
    console.print("[dim]Pre-computing predictions...[/dim]")
    aux_keys = list(system.data.aux_inputs.keys()) if getattr(system.data, "aux_inputs", None) else None
    temporal_nesy_system = TemporalNeSySystem(
        symbolic_cnn, sfa, symbol_map, categorical_groups,
        aux_keys=aux_keys,
    ).to(device)
    temporal_nesy_system.eval()
    
    all_preds = []
    batch_size = args.batch_size
    aux_inputs_data = getattr(system.data, "aux_inputs", None)
    # Per-sequence target accepting-state index (set by data loaders that
    # pin a per-sequence target state): when set, filter on
    # ``state_probs[i, target[i]] > 0.5`` instead of the global
    # ``acceptance_prob > 0.5``.  None ⇒ standard binary path.
    accepting_per_seq = getattr(system.data, "accepting_states_per_sequence", None)
    if accepting_per_seq is not None:
        accepting_per_seq = accepting_per_seq.to(device).long()
    with torch.no_grad():
        for i in range(0, len(padded_sequences), batch_size):
            end = min(i + batch_size, len(padded_sequences))
            if aux_inputs_data:
                aux_batch = {k: v.to(device)[i:end] for k, v in aux_inputs_data.items()}
            else:
                aux_batch = {}
            if accepting_per_seq is not None:
                # Compute full state distribution at T and check
                # ``P(state[T] = target[i]) > 0.5`` per sequence.
                state_probs = temporal_nesy_system.forward_state_probs(
                    padded_sequences[i:end], mask[i:end], **aux_batch,
                )
                target_i = accepting_per_seq[i:end]
                p_target = state_probs.gather(1, target_i.view(-1, 1)).squeeze(-1)
                all_preds.append((p_target > 0.5).long())
            else:
                probs = temporal_nesy_system(padded_sequences[i:end], mask[i:end], **aux_batch)
                all_preds.append((probs > 0.5).long().squeeze(-1))

    # Both paths produce (B,) predictions; concat and compare to labels (N,)
    preds_all = torch.cat(all_preds)
    if preds_all.dim() > 1:
        preds_all = preds_all.squeeze(-1)
    correct_idx = torch.where(preds_all == labels_tensor)[0]
    num_loaded = len(padded_sequences)
    num_to_verify = len(correct_idx)
    if num_to_verify == 0:
        console.print("[red]No sequences classified correctly. Exiting.[/red]")
        return
    if num_to_verify < num_loaded:
        console.print(
            f"[dim]Loaded {num_loaded} sequences; {num_to_verify} correctly classified, "
            f"verifying {num_to_verify}.[/dim]"
        )

    verify_seqs = padded_sequences[correct_idx]
    verify_labels = labels_tensor[correct_idx]
    verify_mask = mask[correct_idx]
    verify_accepting_per_seq = (
        accepting_per_seq[correct_idx] if accepting_per_seq is not None else None
    )

    # Auxiliary inputs for models that use them (from DataBundle.aux_inputs)
    verify_aux = None
    if getattr(system.data, "aux_inputs", None):
        verify_aux = {k: v.to(device)[correct_idx] for k, v in system.data.aux_inputs.items()}
    
    # 3. Configure Bound Options
    # conv_mode="conv" is much more memory efficient than "matrix"
    crown_batch_size_arg = getattr(args, "crown_batch_size", None)
    bound_opts = {
        "conv_mode": "conv",
        "sparse_intermediate_bounds": True,
        "sparse_conv_intermediate_bounds": True,
        "minimum_sparsity": 0.9,
        "crown_batch_size": int(crown_batch_size_arg) if crown_batch_size_arg else 256,
        "max_crown_size": 2000,
        "batched_crown_max_vram_ratio": 0.6,
        "optimize_bound_args": {
            "enable_beta_crown": False,
            "iteration": 0,
        },
    }
    if device.type != "cuda":
        # auto_LiRPA auto-batching for CROWN may query CUDA properties even on CPU.
        # Remove GPU-specific knobs to keep CPU CROWN execution stable.
        bound_opts.pop("crown_batch_size", None)
        bound_opts.pop("max_crown_size", None)
        bound_opts.pop("batched_crown_max_vram_ratio", None)

    # 4. Define Verify Function
    verify_func = None
    method_summary_name = "e2e"
    threshold = 0.5
    threshold_is_log = False

    if args.method == "e2e":
        # -----------------------------------------------------------------
        # Log-semiring E2E branch (--logits): true end-to-end CROWN
        # -----------------------------------------------------------------
        if args.use_logits:
            import math
            log_threshold = math.log(0.5)  # ≈ -0.693
            threshold = log_threshold
            threshold_is_log = True

            # Register custom ops before creating BoundedModule
            register_logsumexp_op()
            if getattr(args, "use_contrastive_gap", True):
                register_dc_gap_op()
            if getattr(args, "use_temporal_op", False):
                register_temporal_dp_op()
                BoundTemporalDP.trans_simplex = getattr(args, "trans_simplex", False)
                BoundTemporalDP.state_simplex = getattr(args, "state_simplex", False)

            # Build logits-only model and load weights
            symbol_config = system.symbol_config
            logits_model = system.model_factory.build_logits().to(device)
            logits_model.eval()

            # Aux inputs for BoundedModule trace (per-frame dummy per key)
            aux_dummy_for_trace = None
            if verify_aux is not None:
                aux_dummy_for_trace = {k: v[0:1, 0] for k, v in verify_aux.items()}

            log_system = LogSemiringTemporalSystem(
                cnn_model=logits_model,
                automaton=sfa,
                symbol_map=symbol_map,
                symbol_config=symbol_config,
                use_path_unroll=args.path_unroll,
                max_path_unroll_length=args.max_path_unroll_length,
                input_shape=verify_seqs.shape[2:],  # Pass (C, H, W)
                use_contrastive_gap=getattr(args, "use_contrastive_gap", True),
                use_temporal_op=getattr(args, "use_temporal_op", False),
                aux_dummy_for_trace=aux_dummy_for_trace,
            ).to(device)
            log_system.eval()

            # Configure BoundTemporalDP (when temporal-op is used)
            if getattr(args, "use_temporal_op", False):
                trans_bidir = getattr(args, "trans_simplex_bidir", False)
                state_is_exhaustive = log_system.state_is_exhaustive
                if trans_bidir and not state_is_exhaustive.all():
                    console.print(
                        "[yellow]Warning: --trans-simplex-bidir requested but automaton has "
                        "non-exhaustive states (sum P(trans) < 1). Bidirectional tightening "
                        "requires sum=1 for soundness. Disabling bidirectional.[/yellow]"
                    )
                    trans_bidir = False
                BoundTemporalDP.trans_simplex_iter = getattr(args, "trans_simplex_iter", 1)
                BoundTemporalDP.trans_simplex_bidir = trans_bidir
                BoundTemporalDP.state_is_exhaustive = state_is_exhaustive

            # For path unrolling, must prepare buffers BEFORE creating BoundedModule
            if args.path_unroll:
                seq_len = verify_seqs.shape[1]
                log_system.prepare_path_unroll(seq_len)

            dummy_in, dummy_m = verify_seqs[0:1], verify_mask[0:1]

            # Monolithic E2E: trace the whole log_system (T-replicated CNN).
            # When per-sequence accepting masks are required, the
            # BoundedModule is rebuilt per sequence inside compute_batch
            # (because the accepting mask is captured as a constant in
            # the trace).  Otherwise build it once here.
            if verify_accepting_per_seq is not None:
                if args.batch_size != 1:
                    raise ValueError(
                        "Per-sequence accepting state requires --batch-size 1."
                    )
                bounded_model = None
            else:
                if verify_aux is not None:
                    aux_tensors = [verify_aux[k][0:1] for k in sorted(verify_aux.keys())]
                    trace_args = (dummy_in, dummy_m, *aux_tensors)
                else:
                    trace_args = (dummy_in, dummy_m)
                bounded_model = BoundedModule(log_system, trace_args, bound_opts=bound_opts)
                bounded_model.eval()

            verbose = getattr(args, "verbose", False)
            verbose_logger = VerboseLogger(console, verbose)
            mode_str = "Path-Unrolled" if args.path_unroll else "Recursive"
            console.print(f"[bold cyan]Running E2E Log-Semiring Verification ({mode_str}, Batched)[/bold cyan]")
            method_summary_name = f"e2e (log-semiring, {mode_str.lower()})"

            if args.path_unroll:
                seq_len = verify_seqs.shape[1]
                num_paths = log_system._prepared_num_paths
                console.print(f"[dim]Path unrolling: {num_paths} valid paths for T={seq_len}[/dim]")
            total = len(verify_seqs)
            cache = [None] * total

            def compute_batch(start, end):
                ptb = PerturbationLpNorm(norm=np.inf, eps=args.epsilon)
                if verify_accepting_per_seq is not None:
                    # Per-sequence rebuild: override
                    # log_system._accepting_mask to one_hot(target[i]),
                    # rebuild BoundedModule, run CROWN.  Requires
                    # batch_size=1 (enforced at setup time).
                    target_idx = int(verify_accepting_per_seq[start])
                    new_acc = torch.zeros_like(log_system._accepting_mask)
                    new_acc[target_idx] = 1.0
                    log_system._accepting_mask.copy_(new_acc)
                    log_system._accepting_states = [target_idx]
                    seq_in = verify_seqs[start:end]
                    seq_mask = verify_mask[start:end]
                    if verify_aux is not None:
                        aux_seq = [verify_aux[k][start:end] for k in sorted(verify_aux.keys())]
                        seq_trace_args = (seq_in, seq_mask, *aux_seq)
                    else:
                        seq_trace_args = (seq_in, seq_mask)
                    with suppress_output():
                        seq_bounded_model = BoundedModule(
                            log_system, seq_trace_args, bound_opts=bound_opts,
                        )
                        seq_bounded_model.eval()
                        b_in = BoundedTensor(seq_in, ptb)
                        if verify_aux is not None:
                            x_args = (b_in, seq_mask, *aux_seq)
                        else:
                            x_args = (b_in, seq_mask)
                        lb, ub = seq_bounded_model.compute_bounds(
                            x=x_args, method="CROWN",
                        )
                        del seq_bounded_model
                else:
                    b_in = BoundedTensor(verify_seqs[start:end], ptb)
                    with suppress_output():
                        if verify_aux is not None:
                            aux_batch = [verify_aux[k][start:end] for k in sorted(verify_aux.keys())]
                            x_args = (b_in, verify_mask[start:end], *aux_batch)
                        else:
                            x_args = (b_in, verify_mask[start:end])
                        lb, ub = bounded_model.compute_bounds(
                            x=x_args,
                            method="CROWN",
                        )

                batch_results = []
                for k in range(end - start):
                    label = int(verify_labels[start + k])
                    lb_val = float(lb[k])
                    ub_val = float(ub[k])
                    batch_results.append((label, lb_val, ub_val, None, None))

                del lb, ub, b_in, ptb
                import gc
                gc.collect()
                torch.cuda.empty_cache()
                return batch_results

            def verify_func_log(i):
                if cache[i] is None:
                    start = (i // batch_size) * batch_size
                    end = min(start + batch_size, total)
                    batch_results = compute_batch(start, end)
                    for offset, res in enumerate(batch_results):
                        cache[start + offset] = res
                return cache[i]

            verify_func = verify_func_log
        else:
            raise ValueError(
                "nesyveri requires --logits (log-semiring end-to-end CROWN). "
                "Probability-space E2E is not supported."
            )

    # 5. Run Logic
    if verify_func:
        start_time = time.time()
        stats = run_verification_loop(
            method_summary_name,
            verify_seqs,
            verify_labels,
            verify_mask,
            verify_func,
            args,
            threshold=threshold,
            threshold_is_log=threshold_is_log,
        )
        verification_time = time.time() - start_time
        elapsed_time = verification_time
        print_summary_table(stats, len(raw_labels), len(verify_seqs), args.epsilon, method_summary_name, elapsed_time=elapsed_time)

        if getattr(args, "experiment_json", False):
            n = len(verify_seqs)
            t0, t1 = stats.total_label_0, stats.total_label_1
            v0, v1 = stats.verified_label_0, stats.verified_label_1

            def _finite_mean(xs):
                fin = [x for x in xs if isinstance(x, (int, float)) and math.isfinite(x)]
                return float(sum(fin) / len(fin)) if fin else None

            all_lbs = stats.lbs_label_0 + stats.lbs_label_1
            all_ubs = stats.ubs_label_0 + stats.ubs_label_1
            mean_lb = _finite_mean(all_lbs)
            mean_ub = _finite_mean(all_ubs)
            out = {
                "verified": stats.verified,
                "total": n,
                "verified_pct": 100.0 * stats.verified / n if n > 0 else 0.0,
                "time_sec": elapsed_time,
                "total_label_0": t0,
                "total_label_1": t1,
                "verified_label_0": v0,
                "verified_label_1": v1,
                "verified_pct_label_0": 100.0 * v0 / t0 if t0 > 0 else 0.0,
                "verified_pct_label_1": 100.0 * v1 / t1 if t1 > 0 else 0.0,
                "mean_lb": mean_lb,
                "mean_ub": mean_ub,
                # Stratified (log P(accept)): label 0 → ub is decision-relevant; label 1 → lb is.
                "mean_lb_label_0": _finite_mean(stats.lbs_label_0),
                "mean_ub_label_0": _finite_mean(stats.ubs_label_0),
                "mean_lb_label_1": _finite_mean(stats.lbs_label_1),
                "mean_ub_label_1": _finite_mean(stats.ubs_label_1),
            }
            print(json.dumps(out), flush=True)

        # Per-sequence bounds, for recomputing certified fractions and widths without rerunning.
        if getattr(args, "dump_bounds", None):
            import csv

            dump_path = Path(args.dump_bounds)
            dump_path.parent.mkdir(parents=True, exist_ok=True)
            with dump_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["label", "lb", "ub"])
                for lb, ub in zip(stats.lbs_label_0, stats.ubs_label_0):
                    writer.writerow([0, lb, ub])
                for lb, ub in zip(stats.lbs_label_1, stats.ubs_label_1):
                    writer.writerow([1, lb, ub])

__all__ = ["run_verification"]
