# Figure data (canonical)

These files are the **source of truth** for plots. Regenerate PDFs and LaTeX wrappers **without** re-running experiments:

```bash
python experiments/render_figures.py
```

| File | Produced by | Contents |
|------|-------------|----------|
| `mnist_T_scaling_long.json` | `experiments/run_mnist_T_scaling_long.py` | Schema `mnist_T_scaling_long/v1`: optional `t_values` (default $4,6,\ldots,20$ step $2$), `rows` (per variant × $T$) |
| `mnist_T_scaling_long.csv` | same | Flat mirror of `rows` for spreadsheets |
| `simplex_grid_results.jsonl` | `experiments/generate_simplex_tables.py` | One JSON object per nesyveri run (strategy × $\varepsilon$) |

Edit plotting in `experiments/fig_mnist_t_scaling.py` and re-run `render_figures.py`. Simplex grid: `results/tables/simplex_eps_grid_main.tex` via `generate_simplex_tables.py`; ECDF: `run_simplex_assets.sh`; see `experiments/README.md`.
