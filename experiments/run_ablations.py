#!/usr/bin/env python3
"""Run the scaling ablations in parallel.

  A   automaton size: off-path decoy states (|Q| in {5,15})
  A2  automaton size: chain length (required events)
  B   alphabet size and guard fan-in

Usage:
    python experiments/run_ablations.py {A,A2,B} [num_sequences] [max_workers] [threads_per_job]

Writes results incrementally to results/figures/data/expA_qsweep.csv,
expA2_chain.csv, or expB_fanin.csv so partial progress survives interruption.
"""

from __future__ import annotations

import concurrent.futures as cf
import csv
import os
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments._common import NesyVariant, run_nesyveri, FIG_DATA_DIR  # noqa: E402

REPO = Path(__file__).resolve().parents[1]

VARIANTS = [
    NesyVariant(latex_name="Baseline (recursive)", use_logits=True, use_contrastive_gap=False),
    NesyVariant(latex_name="CLG (recursive)", use_logits=True, use_contrastive_gap=True),
    NesyVariant(latex_name="CLG temporal-op", use_logits=True, temporal_op=True, use_contrastive_gap=True),
]

FIELDS = [
    "experiment", "config", "axis_name", "axis_value", "fanin", "latex_name", "epsilon",
    "verified", "total", "verified_pct",
    "verified_label_0", "total_label_0", "verified_pct_label_0",
    "verified_label_1", "total_label_1", "verified_pct_label_1",
    "mean_lb_label_0", "mean_ub_label_0", "mean_lb_label_1", "mean_ub_label_1",
    "threshold", "clg_mode", "bounds_file",
    "time_sec", "seq_per_s", "success", "error",
]

_write_lock = threading.Lock()


def _init_csv(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=FIELDS).writeheader()


def _completed(path: Path) -> set:
    """(config, latex_name, epsilon) tuples already recorded with success=True."""
    done = set()
    if not path.exists():
        return done
    with path.open() as f:
        for r in csv.DictReader(f):
            if str(r.get("success", "")).lower() == "true":
                done.add((r["config"], r["latex_name"], r["epsilon"]))
    return done


def _batch_for(job: dict) -> int:
    """Temporal-op materialises larger CROWN intermediates; give it a smaller
    batch so it fits the 16 GB card (baseline/CLG run at the full batch)."""
    if job["variant"].temporal_op:
        return 8 if int(job["axis_value"]) == 216 else 16
    # Baseline intervals blow up at large eps (|lb|~1e3); shrink batch to fit.
    if not job["variant"].use_contrastive_gap and float(job["epsilon"]) >= 0.02:
        return 16
    return int(job.get("batch_size", 100))


def _append_row(path: Path, row: dict) -> None:
    with _write_lock:
        with path.open("a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore").writerow(row)


def _run_one(job: dict, num_sequences: int, out_csv: Path) -> str:
    variant: NesyVariant = job["variant"]
    n = int(job.get("num_sequences", num_sequences))
    bs = _batch_for(job)
    # Per-job per-sequence bounds dump for post-hoc synthesis.
    vslug = variant.latex_name.replace(" ", "_").replace("(", "").replace(")", "")
    dump = FIG_DATA_DIR / "bounds" / f"{job['experiment']}_{job['config_name']}_{vslug}_eps{job['epsilon']}.csv"
    res = run_nesyveri(
        variant,
        config_path=job["config_path"],
        epsilon=job["epsilon"],
        num_sequences=n,
        batch_size=bs,
        dump_bounds=str(dump),
    )
    t = float(res.get("time_sec", 0.0) or 0.0)
    tot = int(res.get("total", 0) or 0)
    row = {
        "experiment": job["experiment"],
        "config": job["config_name"],
        "axis_name": job["axis_name"],
        "axis_value": job["axis_value"],
        "fanin": job.get("fanin", ""),
        "latex_name": res.get("latex_name", variant.latex_name),
        "epsilon": job["epsilon"],
        "verified": res.get("verified", 0),
        "total": tot,
        "verified_pct": res.get("verified_pct", 0.0),
        "verified_label_0": res.get("verified_label_0", 0),
        "total_label_0": res.get("total_label_0", 0),
        "verified_pct_label_0": res.get("verified_pct_label_0", 0.0),
        "verified_label_1": res.get("verified_label_1", 0),
        "total_label_1": res.get("total_label_1", 0),
        "verified_pct_label_1": res.get("verified_pct_label_1", 0.0),
        "mean_lb_label_0": res.get("mean_lb_label_0", ""),
        "mean_ub_label_0": res.get("mean_ub_label_0", ""),
        "mean_lb_label_1": res.get("mean_lb_label_1", ""),
        "mean_ub_label_1": res.get("mean_ub_label_1", ""),
        "threshold": res.get("threshold", ""),
        "clg_mode": res.get("clg_mode", ""),
        "bounds_file": str(dump.relative_to(REPO)) if res.get("success") else "",
        "time_sec": t,
        "seq_per_s": (tot / t) if t > 0 else 0.0,
        "success": res.get("success", False),
        "error": res.get("error", ""),
    }
    _append_row(out_csv, row)
    tag = f"{job['experiment']} {job['axis_name']}={job['axis_value']} eps={job['epsilon']} {variant.latex_name}"
    return f"[done] {tag}: y0={row['verified_pct_label_0']:.1f} y1={row['verified_pct_label_1']:.1f} ({t:.0f}s, {row['seq_per_s']:.2f} seq/s)"


def build_jobs_A() -> list[dict]:
    jobs = []
    # Bounds are invariant to the number of decoy states, so only the extremes
    # are run at full N. The Q7/Q10 configs can be added here if needed.
    for q in (5, 15):
        cfg = REPO / "examples" / "MNIST_ABLATION" / f"expA_Q{q}" / "system.yaml"
        for v in VARIANTS:
            jobs.append(dict(experiment="A", config_path=cfg, config_name=f"expA_Q{q}",
                             axis_name="num_states", axis_value=q, epsilon=0.005, variant=v,
                             num_sequences=2000, batch_size=100))
    return jobs


def build_jobs_A2() -> list[dict]:
    """Required-event structure (pure chain, no decoys).

    Chain length L in {5,10,15} = L states, all on the accepting path (L-1
    mandatory advancement guards), same K/eps/T as experiment A. Since A shows
    extra states are free, any decline here is the cost of more required events.
    """
    jobs = []
    for L in (5, 10, 15):
        cfg = REPO / "examples" / "MNIST_ABLATION" / f"expA2_L{L}" / "system.yaml"
        for v in VARIANTS:
            jobs.append(dict(experiment="A2", config_path=cfg, config_name=f"expA2_L{L}",
                             axis_name="chain_len", axis_value=L, epsilon=0.005, variant=v,
                             num_sequences=1000, batch_size=100))
    return jobs


def build_jobs_B() -> list[dict]:
    """Alphabet size and guard fan-in.

    K=6 (single digit): full ε sweep. K=36 (two digits) and K=216 (three digits):
    ε grids around each configuration's certification cliff, with guard fan-in
    varied at K=216.
    """
    jobs = []
    # K=6 endpoint: same scale as the main MNIST runs (N=2000, batch 100).
    cfg6 = REPO / "examples" / "MNIST_ABLATION" / "expB_K6" / "system.yaml"
    for eps in [0.001, 0.002, 0.005, 0.01, 0.02, 0.04]:
        for v in VARIANTS:
            jobs.append(dict(experiment="B", config_path=cfg6, config_name="expB_K6",
                             axis_name="K", axis_value=6, epsilon=eps, variant=v,
                             num_sequences=2000, batch_size=100))
    # K=36 (2-digit, fan-in-1): eps grid brackets its cliff
    # (between K=6 ~0.009 and K=216 fan-in-1 ~0.0034) and includes 0.001 for width.
    cfg36 = REPO / "examples" / "MNIST_ABLATION" / "expB_K36_fanin1" / "system.yaml"
    if cfg36.exists():
        for eps in [0.001, 0.002, 0.004, 0.008]:
            for v in VARIANTS:
                jobs.append(dict(experiment="B", config_path=cfg36, config_name="expB_K36_fanin1",
                                 axis_name="K", axis_value=36, epsilon=eps, variant=v,
                                 num_sequences=600, batch_size=32, fanin="1"))
    # K=216 endpoints: MNIST-extended full split (N=600, batch 4).
    # fan-in-1 (guards read d1 only) and fan-in-3 (cross-stream d1&d2&d3).
    # K=6/fan-in-1 vs K=216/fan-in-1 isolates joint-LSE ENCODING cost;
    # K=216/fan-in-1 vs K=216/fan-in-3 isolates guard FAN-IN cost at fixed K.
    # fanin3hard: per-channel difficulty matched to fan-in-1 (unmatched joint
    # firing) -> the clean fan-in isolation.  N=300 (rarer positives; still
    # constructible via planted satisfying triples).
    # fanin label: read-channel count (2h/3h = hard per-channel; 3 = easy).
    k216_arms = (
        ("expB_K216_fanin1", "1", 600),
        ("expB_K216_fanin2hard", "2h", 600),
        ("expB_K216_fanin3", "3", 600),
        ("expB_K216_fanin3hard", "3h", 600),
    )
    for cfg_name, fanin, nseq in k216_arms:
        cfg216 = REPO / "examples" / "MNIST_ABLATION" / cfg_name / "system.yaml"
        if not cfg216.exists():
            continue
        for eps in [0.0005, 0.001, 0.002, 0.004]:
            for v in VARIANTS:
                jobs.append(dict(experiment="B", config_path=cfg216, config_name=cfg_name,
                                 axis_name="K", axis_value=216, epsilon=eps, variant=v,
                                 num_sequences=nseq, batch_size=32, fanin=fanin))
    return jobs


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "A"
    num_sequences = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    max_workers = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    threads = sys.argv[4] if len(sys.argv) > 4 else "7"

    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = threads
    # Reduce CUDA fragmentation OOM for the larger-|Q| jobs on a 16 GB card.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    builders = {"A": build_jobs_A, "A2": build_jobs_A2, "B": build_jobs_B}
    csv_names = {"A": "expA_qsweep.csv", "A2": "expA2_chain.csv", "B": "expB_fanin.csv"}
    jobs = builders[which]()
    out_csv = FIG_DATA_DIR / csv_names[which]

    # Resume: keep prior successful rows, skip those jobs. Only write a fresh
    # header if the file does not already exist.
    done = _completed(out_csv)
    if not out_csv.exists():
        _init_csv(out_csv)
    pending = [j for j in jobs
               if (j["config_name"], j["variant"].latex_name, str(j["epsilon"])) not in done]

    print(f"Experiment {which}: {len(jobs)} jobs, {len(done)} already done, "
          f"{len(pending)} to run; workers={max_workers}, threads/job={threads} -> {out_csv}", flush=True)

    with cf.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_run_one, j, num_sequences, out_csv) for j in pending]
        for fut in cf.as_completed(futs):
            print(fut.result(), flush=True)

    print(f"Experiment {which} complete -> {out_csv}", flush=True)


if __name__ == "__main__":
    main()
