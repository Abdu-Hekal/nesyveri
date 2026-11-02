# Experiment scripts

Scripts generate LaTeX snippets and data under `results/tables/` and `results/figures/`.

## Figure data vs reformatting (no re-run)

**Canonical numbers** for the MNIST $T$-scaling figure live in:

- `results/figures/data/mnist_T_scaling_long.json` (and a flat `mnist_T_scaling_long.csv`)

After you change matplotlib styling, axis labels, or the LaTeX wrapper in `experiments/fig_mnist_t_scaling.py` / `experiments/_common.py`, regenerate the PDF and `.tex` without re-running verification:

```bash
python experiments/render_figures.py
```

See `results/figures/data/README.md`.

**Tables** (`results/tables/*.csv`) are already the saved experiment results; you can regenerate `.tex` from CSV with a small script later, or edit the `.tex` by hand; the CSV remains the audit trail.

## Requirements

- Project environment with `nesyveri.py` dependencies (Poetry).
- Optional: `matplotlib` (Poetry group `dev`) for PDF line plots (`results/figures/gen/*.pdf`). Without it, T-scaling still writes CSV/JSON and a fallback numeric table.

## Layout

| Script | Output |
|--------|--------|
| `run_mnist_main_eps.py` | `results/tables/mnist_main_eps.{csv,tex}` |
| `run_mnist_T_scaling_long.py` | `results/figures/data/mnist_T_scaling_long.{json,csv}` + `figures/gen/mnist_T_scaling_long.pdf` + `figures/mnist_T_scaling_long.tex` (default $T\in\{4,6,\ldots,20\}$, step 2; override with `--t-values`) |
| `render_figures.py` | Re-reads `figures/data/mnist_T_scaling_long.json`, rewrites long PDF + `.tex` |
| `fig_mnist_t_scaling.py` | Shared render logic (imported by `run_mnist_T_scaling_long.py` and `render_figures.py`) |
| `run_mnist_ext_main_eps.py` | `results/tables/mnist_ext_main_eps.{csv,tex}`: baseline / CLG recursive / CLG temporal-op (no path-unroll); default config `len_30_dim_3_10_states_3variate`, `--num-sequences 100` (label-balanced subsample), `--batch-size 4` (full split: `--num-sequences 600`) |
| `generate_simplex_tables.py` | `results/tables/simplex_eps_grid_main.tex` (wraptable, default $\varepsilon=0.01$ only; edit `EPS_GRID` in script to add columns), `results/figures/data/simplex_grid_results.jsonl`; `--tex-only` rebuilds TeX from JSONL |
| `scan_simplex_pair_vs_baseline.py` | Paired baseline vs a simplex variant; CSV for `render_simplex_ecdf_grid.py` |
| `render_simplex_ecdf_grid.py` | `results/figures/gen/simplex_ecdf_grid.pdf` + `results/figures/simplex_ecdf_grid_appendix.tex`; default `--layout stratified` (two rows: $\Delta u$ for $y{=}0$, $\Delta\ell$ for $y{=}1$); `--layout pooled` (label-aware $s$, all labels in one curve); `--layout bounds` (overlaid $u$/$\ell$ vs $-\log 2$) |
| `run_simplex_assets.sh` | Runs table generation, four paired scans, and ECDF render (optional env `NSEQ`, `BATCH`, `SEED`, `EPS`) |
| `simplex_pair_csv.py` | CSV loader shared by `render_simplex_ecdf_grid.py` |
| `compare_simplex_verbose.py` | `run_once` / verbose parsing for paired scans; optional standalone compare |
| `run_all.py` | Runs `run_mnist_main_eps.py` and `run_mnist_ext_main_eps.py` only (not long $T$-scaling, simplex, or `render_figures.py`) |

## Usage

From the repository root:

```bash
# Placeholder LaTeX/CSV without running verification
python experiments/run_all.py --dry-run

# Full runs (long)
python experiments/run_all.py

# Individual experiment
python experiments/run_mnist_main_eps.py --epsilons 0.002,0.005,0.01 --num-sequences 2000
```

To include the MNIST $T$-scaling figure in a LaTeX document:

```latex
\input{figures/mnist_T_scaling_long.tex}
```

Graphics path: figures use `\includegraphics{figures/gen/mnist_T_scaling_long.pdf}` relative to the `results/` directory, so compile from `results/` or set `\graphicspath{{figures/}}`.

## MNIST fixed sequence length

Scripts that need a fixed $T$ call `experiments/mnist_fixed_length_config.py`, which writes
`experiments/generated/mnist_system_fixed_T_<T>.yaml` (from `examples/MNIST/system.yaml` plus
`data.args.fixed_sequence_length`). The MNIST data loader reads that key from YAML.

`nesyveri.py` has no extra CLI flag for this; generated YAML files are gitignored (see `.gitignore`).
