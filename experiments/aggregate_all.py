#!/usr/bin/env python3
"""Aggregate the scaling-ablation results into summary CSVs.

Writes:
  results/figures/data/all_results.csv    consolidated A/A2/B summary rows
  results/figures/data/bound_stats.csv    per (exp,config,variant,eps,label): n,
                                          certified frac, and width/lb/ub quantiles
                                          from the per-sequence bound dumps
  results/figures/data/cliff_summary.csv  per (config,variant,label): eps_50 (radius
                                          at 50% certified, interpolated) for y1/y0
"""
from __future__ import annotations

import csv
import glob
import math
import re
from pathlib import Path

import numpy as np

# Decision threshold on log P(acc): our runs use logits mode without --clg-k,
# so clg_mode=False and threshold = log(0.5).  (Verified: dump+this threshold
# reproduces the engine's certified counts exactly.)
CERT_THR = math.log(0.5)

ROOT = Path(__file__).resolve().parents[1]
FD = ROOT / "results" / "figures" / "data"
BD = FD / "bounds"
VSLUGS = {"Baseline_recursive": "Baseline (recursive)",
          "CLG_recursive": "CLG (recursive)",
          "CLG_temporal-op": "CLG temporal-op"}


def _read(path):
    return list(csv.DictReader(open(path))) if path.exists() else []


# ---- 1. consolidated summary ------------------------------------------------
def consolidate():
    rows = []
    for name in ("expA_qsweep.csv", "expA2_chain.csv", "expB_fanin.csv"):
        rows += _read(FD / name)
    if not rows:
        return
    fields = list({k for r in rows for k in r})
    order = ["experiment", "config", "axis_name", "axis_value", "fanin", "latex_name",
             "epsilon", "verified", "total", "verified_pct",
             "verified_pct_label_0", "verified_pct_label_1",
             "verified_label_0", "total_label_0", "verified_label_1", "total_label_1",
             "mean_lb_label_0", "mean_ub_label_0", "mean_lb_label_1", "mean_ub_label_1",
             "threshold", "clg_mode", "time_sec", "seq_per_s", "bounds_file", "success", "error"]
    cols = [c for c in order if c in fields] + [c for c in fields if c not in order]
    with (FD / "all_results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"[all_results] {len(rows)} rows -> {FD/'all_results.csv'}")


# ---- 2. per-sequence bound distribution stats -------------------------------
def _parse_dump(fname):
    m = re.match(r"^(A2|A|B)_(exp.+?)_(Baseline_recursive|CLG_recursive|CLG_temporal-op)_eps([0-9.]+)\.csv$", fname)
    if not m:
        return None
    return m.group(1), m.group(2), VSLUGS[m.group(3)], m.group(4)


def bound_stats():
    out = []
    for fp in sorted(BD.glob("*.csv")):
        p = _parse_dump(fp.name)
        if not p:
            continue
        exp, cfg, variant, eps = p
        rows = _read(fp)
        for lab in ("0", "1"):
            lb = np.array([float(r["lb"]) for r in rows if r["label"] == lab])
            ub = np.array([float(r["ub"]) for r in rows if r["label"] == lab])
            if lb.size == 0:
                continue
            width = ub - lb
            # certified at the true threshold log(0.5): y1 -> lb>thr ; y0 -> ub<thr
            # (matches the engine's counts exactly; recompute at any threshold via CSV).
            cert = (lb > CERT_THR).mean() if lab == "1" else (ub < CERT_THR).mean()
            def q(a, ps): return [float(np.percentile(a, x)) for x in ps]
            wq = q(width, [10, 25, 50, 75, 90, 95])
            lq = q(lb, [10, 25, 50, 75, 90])
            out.append({
                "experiment": exp, "config": cfg, "variant": variant, "epsilon": eps, "label": lab,
                "n": lb.size, "cert_frac_indicative": round(cert, 4),
                "width_mean": round(float(width.mean()), 5),
                "width_p10": round(wq[0], 5), "width_p25": round(wq[1], 5),
                "width_p50": round(wq[2], 5), "width_p75": round(wq[3], 5),
                "width_p90": round(wq[4], 5), "width_p95": round(wq[5], 5),
                "lb_p10": round(lq[0], 5), "lb_p25": round(lq[1], 5), "lb_p50": round(lq[2], 5),
                "lb_p75": round(lq[3], 5), "lb_p90": round(lq[4], 5),
            })
    if out:
        cols = list(out[0].keys())
        with (FD / "bound_stats.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader(); w.writerows(out)
        print(f"[bound_stats] {len(out)} rows -> {FD/'bound_stats.csv'}")


# ---- 3. cliff radius eps_50 (interpolated) ----------------------------------
def _interp_eps50(pts):
    # pts: list of (eps, pct in 0..100) sorted by eps; find eps where pct crosses 50
    pts = sorted(pts)
    for (e0, p0), (e1, p1) in zip(pts, pts[1:]):
        if (p0 - 50) * (p1 - 50) <= 0 and p0 != p1:
            # linear interp in log-eps
            import math
            t = (50 - p0) / (p1 - p0)
            return float(math.exp(math.log(e0) + t * (math.log(e1) - math.log(e0))))
    return None


def cliff_summary():
    rows = _read(FD / "all_results.csv") or (_read(FD / "expA_qsweep.csv") + _read(FD / "expA2_chain.csv") + _read(FD / "expB_fanin.csv"))
    by = {}
    for r in rows:
        key = (r["config"], r["latex_name"])
        by.setdefault(key, {"1": [], "0": []})
        try:
            e = float(r["epsilon"])
            by[key]["1"].append((e, float(r["verified_pct_label_1"])))
            by[key]["0"].append((e, float(r["verified_pct_label_0"])))
        except (ValueError, KeyError):
            pass
    out = []
    for (cfg, var), d in sorted(by.items()):
        out.append({"config": cfg, "variant": var,
                    "eps50_y1": _interp_eps50(d["1"]), "eps50_y0": _interp_eps50(d["0"]),
                    "n_eps": len(d["1"])})
    if out:
        with (FD / "cliff_summary.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
            w.writeheader(); w.writerows(out)
        print(f"[cliff_summary] {len(out)} rows -> {FD/'cliff_summary.csv'}")


def main():
    consolidate()
    bound_stats()
    cliff_summary()


if __name__ == "__main__":
    main()
