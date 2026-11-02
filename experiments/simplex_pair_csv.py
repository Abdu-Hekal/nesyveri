r"""Load paired baseline vs.\ treatment rows written by ``scan_simplex_pair_vs_baseline.py``."""

from __future__ import annotations

import csv
from pathlib import Path


def _parse_bool(x: str | bool) -> bool:
    if isinstance(x, bool):
        return x
    return str(x).strip().lower() in ("true", "1", "yes")


def load_simplex_pair_csv(path: Path) -> list[dict]:
    rows: list[dict] = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(
                {
                    "seq": int(r["seq"]),
                    "label": int(r["label"]),
                    "base_lb": float(r["base_lb"]),
                    "base_ub": float(r["base_ub"]),
                    "simp_lb": float(r["simp_lb"]),
                    "simp_ub": float(r["simp_ub"]),
                    "delta_lb": float(r["delta_lb"]),
                    "delta_ub": float(r["delta_ub"]),
                    "verified_baseline": _parse_bool(r["verified_baseline"]),
                    "verified_simplex": _parse_bool(r["verified_simplex"]),
                    "cert_flip": _parse_bool(r["cert_flip"]),
                    "benefit_score": float(r["benefit_score"]),
                }
            )
    return rows
