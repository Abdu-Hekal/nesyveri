# CAVIAR Example

CAVIAR complex event recognition from [nesya](https://github.com/nmanginas/nesya/tree/main/nesya/caviar).

**Events:** no_event (0), moving (1), interacting (2)
**Symbols:** p1 (walking, running, active, inactive), p2 (same), close_p1_p2 (binary)

**Verification claim (3-class robustness).** Each sequence's "accepting state"
is its *silver state at the final frame* (`c* = silvers[T-1]`, produced by
running the automaton on ground-truth atoms, the same target the model is
trained to predict). After filtering to `argmax_c P(state[T]=c) == c*`, we
verify under L∞ perturbation that `lb on log P(state[T]=c*) > log(0.5)`.

## Setup

1. **Download CAVIAR dataset** (videos + XML annotations):
   ```bash
   python scripts/download_caviar.py
   ```
   This downloads to `~/.cache/caviar_raw/caviar_videos/`.

2. **Verify** (uses pre-trained weights shipped under `saved_models/`):
   ```bash
   PYTHONPATH=. python nesyveri.py --config examples/CAVIAR/system.yaml \
     --epsilon 0.01 --method e2e --logits --clg --temporal \
     --num-sequences 20 --batch-size 2
   ```

## Files

- `system.yaml` – Verification config (points at the pre-trained grounder)
- `model_definition.py` – CaviarSymbolGrounder CNN
- `data.py` – CAVIAR data loader
- `caviar_utils.py` – XML parsing utilities
- `saved_models/caviar_symbol_grounder.pt` – Pre-trained weights
