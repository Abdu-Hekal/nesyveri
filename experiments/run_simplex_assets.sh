#!/usr/bin/env bash
# Regenerate simplex-related tables, paired-scan CSVs, and ECDF grid figure.
# Heavy: generate_simplex_tables runs nesyveri (5 strategies × 3 ε).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export NO_COLOR="${NO_COLOR:-1}"

NSEQ="${NSEQ:-2000}"
BATCH="${BATCH:-100}"
SEED="${SEED:-123}"
EPS="${EPS:-0.01}"
LOG="${LOG:-$ROOT/experiments/logs}"
mkdir -p "$LOG"

echo "==> Simplex certified-accuracy tables (main + full grid)"
python experiments/generate_simplex_tables.py \
  --num-sequences "$NSEQ" --batch-size "$BATCH" --seed "$SEED"

echo "==> Paired baseline vs treatment CSVs (ECDF: trans + state only, ε=$EPS)"
for v in trans state; do
  python experiments/scan_simplex_pair_vs_baseline.py \
    --variant "$v" \
    --epsilon "$EPS" \
    --num-sequences "$NSEQ" \
    --batch-size "$BATCH" \
    --seed "$SEED" \
    --csv "$LOG/simplex_pair_${v}_eps${EPS}.csv"
done

echo "==> ECDF figure (stratified by label, trans vs state) + LaTeX snippet"
python experiments/render_simplex_ecdf_grid.py \
  --layout stratified \
  --epsilon "$EPS" \
  --seed "$SEED" \
  --num-sequences "$NSEQ" \
  --batch-size "$BATCH" \
  --panel "trans:$LOG/simplex_pair_trans_eps${EPS}.csv" \
  --panel "state:$LOG/simplex_pair_state_eps${EPS}.csv"

echo "Done. Outputs are in results/tables and results/figures."
