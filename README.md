# nesyveri: End-to-End Verification of Neuro-symbolic Automata via Contrastive Logit-Gaps

nesyveri is a formal robustness verifier for neuro-symbolic automata (NeSyA). In a NeSyA, a neural perception network maps each frame of an input sequence to a distribution over abstract symbols, and a finite automaton over those symbols decides whether the sequence is accepted. Given an $L_\infty$ perturbation radius ε, nesyveri computes certified lower and upper bounds on the log-probability of acceptance over every perturbed input sequence. It does this end to end, propagating linear (CROWN-style) bounds through the network and the automaton together. If the bounds stay on the correct side of the decision threshold, the sequence's classification is certified robust.

Naive bound propagation through this composition becomes vacuous on long sequences. nesyveri keeps the bounds tight with two components.

- **Contrastive logit-gap (CLG) transition score.** A reparameterization of the log-space transition score whose two log-sum-exp terms act on disjoint logit coordinates, so they admit much tighter linear bounds.
- **Fused temporal operator.** Bounds the whole sequence from a single linearization instead of relaxing step by step, which gives corner-tight bounds and stops relaxation slack from compounding over time.

The repository includes three benchmarks, scripts for every experiment, and precomputed results.

## Installation

```bash
# Python 3.11+, dependencies pinned in poetry.lock
poetry install

# dsharp knowledge compiler, which deepfa uses to compile automaton guards
# (builds from source into ~/.local/bin, which must be on PATH)
./install_dsharp.sh

# CAVIAR benchmark only: download the dataset
poetry run python scripts/download_caviar.py
```

## Quickstart

```bash
# Check the verification pipeline
poetry run pytest tests/test_e2e_smoke.py -q

# Verify 100 NeSyA-MNIST sequences at ε=0.001 with CLG and the fused temporal operator
poetry run python nesyveri.py \
  --config examples/MNIST/system.yaml --epsilon 0.001 \
  --method e2e --logits --clg --temporal \
  --num-sequences 100 --batch-size 100 --experiment-json
```

## Benchmarks

| Config | Description |
| :--- | :--- |
| `examples/MNIST/` | NeSyA-MNIST. Digit magnitude and parity symbols, 4-state DFA, sequence length T∈[3,10]. |
| `examples/MNIST_EXT/` | Extended MNIST. Triplet symbols (alphabet size K=216), T=30. |
| `examples/CAVIAR/` | CAVIAR video event recognition. |
| `examples/MNIST_ABLATION/` | Synthetic automata that vary automaton size, alphabet size, and guard fan-in one at a time. |

## Method variants

| Variant | Flags |
| :--- | :--- |
| Baseline (recursive) | `--logits --no-clg` |
| CLG (recursive) | `--logits --clg` |
| CLG path-unroll | `--logits --clg --path-unroll` |
| CLG temporal-op | `--logits --clg --temporal` |

## CLI reference: `nesyveri.py`

| Flag | Description |
| :--- | :--- |
| `--config <path>` | Benchmark config YAML (e.g. `examples/MNIST/system.yaml`) |
| `--epsilon <float>` | $L_\infty$ perturbation radius |
| `--method e2e` | End-to-end CROWN through the perception network and the log-semiring automaton |
| `--logits` | Use the log-semiring forward pass |
| `--clg / --no-clg` | Use the contrastive logit-gap transition score (default on) |
| `--temporal` | Use the fused temporal operator |
| `--path-unroll` | Aggregate over unrolled accepting paths (runs out of memory at long T) |
| `--num-sequences <int>` | Number of test sequences to load |
| `--batch-size <int>` | Verification batch size |
| `--seed <int>` | Test-set construction seed (default 123) |
| `--experiment-json` | Print a single JSON summary line at the end |
| `--dump-bounds <path>` | Write per-sequence bounds on log P(accept) (`label,lb,ub`) to a CSV |
| `--verbose` | Detailed per-step logging |

## Experiments

Each script in `experiments/` runs one experiment through `nesyveri.py` and writes its results.

| Experiment | Script | Output |
| :--- | :--- | :--- |
| NeSyA-MNIST certified fraction by variant and ε | `run_mnist_main_eps.py` | `results/tables/mnist_main_eps.{csv,tex}`, `results/tables/appendix/mnist_eps_per_label.tex` |
| CAVIAR certified count by variant and ε | `run_caviar_main_eps.py` | `results/tables/caviar_main_eps.{csv,tex}` |
| Extended MNIST certified fraction by variant and ε | `run_mnist_ext_main_eps.py` | `results/tables/mnist_ext_main_eps.{csv,tex}`, `results/tables/appendix/mnist_ext_eps_per_label.tex` |
| Certified fraction vs sequence length at ε=0.005 | `run_mnist_T_scaling_long.py` | `results/figures/data/mnist_T_scaling_long.{json,csv}`, `results/figures/gen/mnist_T_scaling_long.pdf` |
| Per-pair transition-score bound widths, CLG vs baseline | `run_clg_bound_widths.py`, then `figures/plot_clg_widths_alts.py` | `results/figures/data/clg_bound_widths_mnist.csv`, `results/figures/gen/clg_widths_*.pdf` |
| Simplex-constraint tightening | `scan_simplex_pair_vs_baseline.py`, then `render_simplex_ecdf_grid.py` and `generate_simplex_tables.py` | `results/tables/simplex_eps_grid_main.tex` |
| Clean acceptance headroom (log P(accept) on unperturbed inputs) | `run_headroom_check.py` | `results/figures/data/headroom.csv`, `results/figures/gen/headroom.pdf` |
| Per-frame regime distribution vs the SAT accepting path | `run_regime_routing.py` | `results/figures/data/regime_routing.csv`, `results/figures/gen/regime_routing.pdf` |
| SAT-path dominance (predicted vs actual bounds) | `run_sat_path_dominance.py` | `results/figures/data/sat_path_dominance.csv`, `results/figures/gen/sat_path_dominance.pdf` |
| Isolated scaling ablations | see [below](#scaling-ablations) | `results/figures/data/`, `results/figures/gen/ablation_*.pdf`, `results/tables/ablation/*.tex` |

To run every experiment in one pass (several GPU-hours):

```bash
poetry run python experiments/run_all.py
```

### Scaling ablations

The ablation automata are in `examples/MNIST_ABLATION/` (regenerate them with `experiments/gen_ablation_configs.py`). Each run writes a summary CSV and per-sequence bound dumps under `results/figures/data/`.

```bash
poetry run python experiments/run_ablations.py A    # automaton size: off-path decoy states
poetry run python experiments/run_ablations.py A2   # automaton size: chain length (required events)
poetry run python experiments/run_ablations.py B    # alphabet size and guard fan-in
poetry run python experiments/run_headroom_chain.py # clean margin per chain length
poetry run python experiments/run_logit_widths.py   # CROWN widths of the CNN logits
poetry run python experiments/aggregate_all.py      # all_results.csv, bound_stats.csv, cliff_summary.csv
poetry run python experiments/build_ablation_appendix.py  # summary tables and figures
```

## Outputs

- **`results/figures/data/*.csv`**: raw per-experiment numbers. Schemas are documented in each generator script.
- **`results/figures/data/*.json`**: structured payloads for figures with richer schemas (e.g. T-scaling rows and metadata).
- **`results/figures/gen/*.pdf`**: rendered figures.
- **`results/tables/*.tex`**: LaTeX tables (booktabs).
- **`results/tables/*.csv`**: machine-readable copy of each table.

Each script prints a short summary when it finishes. Precomputed results for every experiment are included, so you can inspect the numbers without re-running anything.

## Repository layout

```
src/                 verification engine (CROWN-style bound propagation through
                     the perception network and the log-semiring automaton)
nesyveri.py          single-experiment CLI
examples/            benchmark configs, CNN architectures, and data loaders
experiments/         experiment drivers (run_*.py) and figure rendering helpers
results/             experiment outputs and precomputed results
scripts/             dataset download
tests/               end-to-end smoke tests
```

## Hardware

Developed and tested on a Linux workstation with an NVIDIA RTX 4060 Ti (16 GB). The larger sweeps take a while: about 2 h for the full CAVIAR sweep, 3 h for the MNIST sequence-length sweep, and 30 min for the MNIST ε sweep.

## Citation

nesyveri accompanies the NeurIPS 2026 paper *End-to-End Verification of Neuro-symbolic Automata via Contrastive Logit-Gaps*. The scripts in `experiments/` reproduce its tables and figures. If you use this code, please cite:

```bibtex
@inproceedings{hekal2026nesyveri,
  title     = {End-to-End Verification of Neuro-symbolic Automata via Contrastive Logit-Gaps},
  author    = {Hekal, Abdelrahman and Manginas, Vasileios and Manginas, Nikolaos and Lomuscio, Alessio},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

## License

This project is licensed under the GNU General Public License v3.0. See [LICENSE](LICENSE). It builds on [deepfa](https://github.com/nmanginas/deepfa) and adapts the CAVIAR pipeline from [nesya](https://github.com/nmanginas/nesya), both GPL-3.0.
