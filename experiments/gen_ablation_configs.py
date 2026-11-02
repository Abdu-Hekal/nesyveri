#!/usr/bin/env python3
"""Generate system.yaml configs for the ablation experiments.

Experiment A (automaton-size ablation): automata with |Q| in {5,7,10,15}
over the single-digit MNIST alphabet (K=6), T=20.  Every advancement guard is a
single (magnitude & parity) conjunction satisfied by exactly two of ten digits,
so the guard "shape" -- and thus the clean firing probability / regime mix -- is
held constant across sizes; the only thing that varies is |Q|.

Experiment A2 (chain length): pure chains of 5, 10, and 15 states, T=20.

Experiment B (alphabet size and guard fan-in): 4-state chains at K=6, 36, and
216, T=10.

Configs are written under examples/MNIST_ABLATION/<name>/system.yaml and consumed
by examples/MNIST/data_chain.py:load_chain_system_data.
"""

from __future__ import annotations

from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
OUT_ROOT = REPO / "examples" / "MNIST_ABLATION"
WEIGHTS = "examples/MNIST/saved_models/cnn_no_softmax.pt"
MODEL_ARCH = "examples/MNIST/model_definition.py:NormalizedSimpleEventCNN"
LOADER = "examples/MNIST/data_chain.py:load_chain_system_data"

# Matched-shape advance guards: each is (parity & magnitude), 2/10 satisfying
# digits -> identical clean firing probability across the chain.
#   odd & between_3_and_6 -> {3,5}   even & smaller_than_3 -> {0,2}
#   odd & larger_than_6   -> {7,9}   even & between_3_and_6 -> {4,6}
ADV_MENU = [
    "odd & between_3_and_6",
    "even & smaller_than_3",
    "odd & larger_than_6",
    "even & between_3_and_6",
]

SYMBOLS = {
    "groups": {
        "magnitude": ["smaller_than_3", "between_3_and_6", "larger_than_6"],
        "parity": ["even", "odd"],
    },
    "order": ["magnitude", "parity"],
}

# Three-digit alphabet (K=216): per-digit magnitude x parity, three streams.
SYMBOLS_DIM3 = {
    "groups": {
        "magnitude_d1": ["smaller_than_3_d1", "between_3_and_6_d1", "larger_than_6_d1"],
        "parity_d1": ["even_d1", "odd_d1"],
        "magnitude_d2": ["smaller_than_3_d2", "between_3_and_6_d2", "larger_than_6_d2"],
        "parity_d2": ["even_d2", "odd_d2"],
        "magnitude_d3": ["smaller_than_3_d3", "between_3_and_6_d3", "larger_than_6_d3"],
        "parity_d3": ["even_d3", "odd_d3"],
    },
    "order": ["magnitude_d1", "parity_d1", "magnitude_d2", "parity_d2", "magnitude_d3", "parity_d3"],
}

# Two-digit alphabet (K=36): per-digit magnitude x parity, two streams.
SYMBOLS_DIM2 = {
    "groups": {
        "magnitude_d1": ["smaller_than_3_d1", "between_3_and_6_d1", "larger_than_6_d1"],
        "parity_d1": ["even_d1", "odd_d1"],
        "magnitude_d2": ["smaller_than_3_d2", "between_3_and_6_d2", "larger_than_6_d2"],
        "parity_d2": ["even_d2", "odd_d2"],
    },
    "order": ["magnitude_d1", "parity_d1", "magnitude_d2", "parity_d2"],
}

# Fan-in-1 advance guards: same matched shape, but reading only the d1 stream.
ADV_MENU_D1 = [g.replace("odd", "odd_d1").replace("even", "even_d1")
                .replace("between_3_and_6", "between_3_and_6_d1")
                .replace("smaller_than_3", "smaller_than_3_d1")
                .replace("larger_than_6", "larger_than_6_d1")
               for g in ADV_MENU]


def _chain_transitions(num_states: int, menu=ADV_MENU) -> list[dict]:
    trans = []
    for s in range(num_states - 1):
        adv = menu[s % len(menu)]
        trans.append({"src": s, "dst": s, "guard": f"~({adv})"})
        trans.append({"src": s, "dst": s + 1, "guard": adv})
    trans.append({"src": num_states - 1, "dst": num_states - 1, "guard": "true"})
    return trans


# Decoy trigger at the initial state: disjoint from the first advance guard
# (odd & between_3_and_6 -> {3,5}); larger_than_6 -> {7,8,9}.
DECOY_TRIGGER = "larger_than_6"


def _fixedpath_transitions(num_states: int) -> list[dict]:
    """Fixed 3-advancement accepting task (states 0->1->2->3), with |Q|-4
    off-path decoy states appended.

    The accepting path and its three advance guards are identical for every
    ``num_states``; growing ``num_states`` only enlarges the automaton state
    space (the DP dimension) via decoy states that carry probability mass on
    perturbed/rejecting inputs but never reach the accepting state.  This
    isolates pure state-count $|Q|$ from accepting-path length.
    """
    assert num_states >= 4
    g1, g2, g3 = ADV_MENU[0], ADV_MENU[1], ADV_MENU[2]
    trans = []
    has_decoy = num_states > 4
    # State 0: advance on g1; if decoys exist, branch to first decoy on the
    # decoy trigger and self-loop on the remainder; else plain self-loop ~g1.
    trans.append({"src": 0, "dst": 1, "guard": g1})
    if has_decoy:
        trans.append({"src": 0, "dst": 4, "guard": DECOY_TRIGGER})
        trans.append({"src": 0, "dst": 0, "guard": f"~(({g1}) | {DECOY_TRIGGER})"})
    else:
        trans.append({"src": 0, "dst": 0, "guard": f"~({g1})"})
    # States 1,2: self-loop + advance (unchanged across sizes).
    trans.append({"src": 1, "dst": 1, "guard": f"~({g2})"})
    trans.append({"src": 1, "dst": 2, "guard": g2})
    trans.append({"src": 2, "dst": 2, "guard": f"~({g3})"})
    trans.append({"src": 2, "dst": 3, "guard": g3})
    # Accepting state.
    trans.append({"src": 3, "dst": 3, "guard": "true"})
    # Decoy chain 4 -> 5 -> ... -> (num_states-1), last self-loops; none accept.
    for s in range(4, num_states - 1):
        trans.append({"src": s, "dst": s + 1, "guard": "true"})
    if has_decoy:
        trans.append({"src": num_states - 1, "dst": num_states - 1, "guard": "true"})
    return trans


def _build_yaml_fixedpath(name: str, num_states: int, T: int) -> dict:
    return {
        "system": {"name": name},
        "model": {"arch": MODEL_ARCH, "weights": WEIGHTS, "args": {"num_classes": 5}},
        "symbols": SYMBOLS,
        "automaton": {
            "states": list(range(num_states)),
            "initial": 0,
            "accepting": [3],
            "logic_constraints_groups": ["magnitude"],
            "transitions": _fixedpath_transitions(num_states),
        },
        "data": {
            "loader": LOADER,
            "args": {"only_test": True, "fixed_sequence_length": T},
        },
    }


# Fan-in-3 advance guards: each is a cross-stream conjunction reading all three
# digit streams.  Every per-digit condition is satisfied by 6 of 10 digits
# (p=0.6), so each guard fires clean at ~0.6^3 = 0.216 -- matched to the
# fan-in-1 guards' 0.2 -- while its perturbation slack integrates three
# independent CNN channels.  This isolates guard fan-in at fixed alphabet K=216.
def _fanin3_guard(cond_d: str) -> str:
    # cond_d is a per-digit condition template using the bare atom names; expand
    # to a conjunction over the three suffixed streams.
    parts = []
    for suf in ("_d1", "_d2", "_d3"):
        c = (cond_d.replace("odd", f"odd{suf}").replace("even", f"even{suf}")
             .replace("between_3_and_6", f"between_3_and_6{suf}")
             .replace("smaller_than_3", f"smaller_than_3{suf}")
             .replace("larger_than_6", f"larger_than_6{suf}"))
        parts.append(f"({c})")
    return " & ".join(parts)


FANIN3_CONDS = [
    "odd | larger_than_6",       # {1,3,5,7,8,9}  (6/10)
    "even | smaller_than_3",     # {0,1,2,4,6,8}  (6/10)
    "smaller_than_3 | larger_than_6",  # {0,1,2,7,8,9} (6/10)
]


def _fanin3_transitions(num_states: int = 4) -> list[dict]:
    guards = [_fanin3_guard(c) for c in FANIN3_CONDS]
    trans = []
    for s in range(num_states - 1):
        g = guards[s % len(guards)]
        trans.append({"src": s, "dst": s, "guard": f"~({g})"})
        trans.append({"src": s, "dst": s + 1, "guard": g})
    trans.append({"src": num_states - 1, "dst": num_states - 1, "guard": "true"})
    return trans


# Hard fan-in-3: per-digit condition is the SAME magnitude&parity conjunction
# used by the fan-in-1 guards (2/10 digits each), replicated across all three
# streams.  This holds per-channel difficulty at the fan-in-1 level (unlike the
# matched-joint-firing fan-in-3, whose per-digit conditions are individually
# easy), so fan-in-1 and this configuration differ ONLY in the number of integrated
# channels -> a clean isolation of fan-in slack (joint firing 0.2^3=0.008;
# positives are still constructible since the labeller plants satisfying triples).
def _fanin3_hard_guard(cond_d: str) -> str:
    parts = []
    for suf in ("_d1", "_d2", "_d3"):
        c = (cond_d.replace("odd", f"odd{suf}").replace("even", f"even{suf}")
             .replace("between_3_and_6", f"between_3_and_6{suf}")
             .replace("smaller_than_3", f"smaller_than_3{suf}")
             .replace("larger_than_6", f"larger_than_6{suf}"))
        parts.append(f"({c})")
    return " & ".join(parts)


def _fanin3_hard_transitions(num_states: int = 4) -> list[dict]:
    guards = [_fanin3_hard_guard(c) for c in ADV_MENU[:3]]  # same conds as fan-in-1
    trans = []
    for s in range(num_states - 1):
        g = guards[s % len(guards)]
        trans.append({"src": s, "dst": s, "guard": f"~({g})"})
        trans.append({"src": s, "dst": s + 1, "guard": g})
    trans.append({"src": num_states - 1, "dst": num_states - 1, "guard": "true"})
    return trans


def _build_yaml_triplet_fanin3hard(name: str, num_states: int, T: int) -> dict:
    d = _build_yaml_triplet_fanin3(name, num_states, T)
    d["automaton"]["transitions"] = _fanin3_hard_transitions(num_states)
    return d


def _fanin2_hard_guard(cond_d: str) -> str:
    # per-channel condition on d1 and d2 only (d3 is a free distractor).
    parts = []
    for suf in ("_d1", "_d2"):
        c = (cond_d.replace("odd", f"odd{suf}").replace("even", f"even{suf}")
             .replace("between_3_and_6", f"between_3_and_6{suf}")
             .replace("smaller_than_3", f"smaller_than_3{suf}")
             .replace("larger_than_6", f"larger_than_6{suf}"))
        parts.append(f"({c})")
    return " & ".join(parts)


def _fanin2_hard_transitions(num_states: int = 4) -> list[dict]:
    guards = [_fanin2_hard_guard(c) for c in ADV_MENU[:3]]
    trans = []
    for s in range(num_states - 1):
        g = guards[s % len(guards)]
        trans.append({"src": s, "dst": s, "guard": f"~({g})"})
        trans.append({"src": s, "dst": s + 1, "guard": g})
    trans.append({"src": num_states - 1, "dst": num_states - 1, "guard": "true"})
    return trans


def _build_yaml_triplet_fanin2hard(name: str, num_states: int, T: int) -> dict:
    # Read-channel midpoint: 2 hard channels (d1,d2), d3 distractor. Tests
    # linearity of per-step slack in read-channel count {1,2,3} at fixed K=216.
    d = _build_yaml_triplet_fanin3(name, num_states, T)
    d["automaton"]["transitions"] = _fanin2_hard_transitions(num_states)
    return d


def _build_yaml_triplet_fanin3(name: str, num_states: int, T: int) -> dict:
    return {
        "system": {"name": name},
        "model": {
            "arch": "examples/MNIST_EXT/model_triplet.py:TripletNormalizedSimpleEventCNN",
            "weights": WEIGHTS,
            "args": {"num_classes": 5},
        },
        "symbols": SYMBOLS_DIM3,
        "automaton": {
            "states": list(range(num_states)),
            "initial": 0,
            "accepting": [num_states - 1],
            "logic_constraints_groups": ["magnitude_d1", "magnitude_d2", "magnitude_d3"],
            "transitions": _fanin3_transitions(num_states),
        },
        "data": {
            "loader": "examples/MNIST/data_chain.py:load_chain_triplet_general",
            "args": {"only_test": True, "fixed_sequence_length": T},
        },
    }


def _build_yaml_dim2_fanin1(name: str, num_states: int, T: int) -> dict:
    # K=36: 2-digit alphabet, guards read d1 only (d2 distractor).
    return {
        "system": {"name": name},
        "model": {
            "arch": "examples/MNIST_EXT/model_multistream.py:MultiStreamNormalizedSimpleEventCNN",
            "weights": WEIGHTS,
            "args": {"num_classes": 5, "num_streams": 2},
        },
        "symbols": SYMBOLS_DIM2,
        "automaton": {
            "states": list(range(num_states)),
            "initial": 0,
            "accepting": [num_states - 1],
            "logic_constraints_groups": ["magnitude_d1", "magnitude_d2"],
            "transitions": _chain_transitions(num_states, menu=ADV_MENU_D1),
        },
        "data": {
            "loader": "examples/MNIST/data_chain.py:load_chain_multidigit_data",
            "args": {"only_test": True, "fixed_sequence_length": T, "num_digits": 2},
        },
    }


def _build_yaml_triplet(name: str, num_states: int, T: int) -> dict:
    return {
        "system": {"name": name},
        "model": {
            "arch": "examples/MNIST_EXT/model_triplet.py:TripletNormalizedSimpleEventCNN",
            "weights": WEIGHTS,
            "args": {"num_classes": 5},
        },
        "symbols": SYMBOLS_DIM3,
        "automaton": {
            "states": list(range(num_states)),
            "initial": 0,
            "accepting": [num_states - 1],
            "logic_constraints_groups": ["magnitude_d1", "magnitude_d2", "magnitude_d3"],
            "transitions": _chain_transitions(num_states, menu=ADV_MENU_D1),
        },
        "data": {
            "loader": "examples/MNIST/data_chain.py:load_chain_triplet_data",
            "args": {"only_test": True, "fixed_sequence_length": T},
        },
    }


def _build_yaml(name: str, num_states: int, T: int) -> dict:
    return {
        "system": {"name": name},
        "model": {"arch": MODEL_ARCH, "weights": WEIGHTS, "args": {"num_classes": 5}},
        "symbols": SYMBOLS,
        "automaton": {
            "states": list(range(num_states)),
            "initial": 0,
            "accepting": [num_states - 1],
            "logic_constraints_groups": ["magnitude"],
            "transitions": _chain_transitions(num_states),
        },
        "data": {
            "loader": LOADER,
            "args": {"only_test": True, "fixed_sequence_length": T},
        },
    }


def _write(name: str, data: dict) -> None:
    out_dir = OUT_ROOT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "system.yaml"
    with out_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, default_flow_style=False)
    print(f"Wrote {out_path.relative_to(REPO)}")


def main() -> None:
    # Experiment A: |Q| sweep, T=20 -- fixed 3-advancement accepting path,
    # |Q| grows via off-path decoy states (isolates pure state count).  Every
    # size (including the reference) has the SAME state-0 outgoing structure
    # (advance g1, decoy on larger_than_6, self-loop on the rest), so the
    # transition structure y=0 mass flows through is identical across sizes;
    # only the decoy-chain length varies.  Reference is 5 states (1 decoy).
    for q in (5, 7, 10, 15):
        _write(f"expA_Q{q}", _build_yaml_fixedpath(f"mnist_expA_Q{q}", q, T=20))
    # Experiment A2: required-event structure -- pure chain, length L = L states
    # all on the accepting path (L-1 mandatory advancements), no decoys.
    for L in (5, 10, 15):
        _write(f"expA2_L{L}", _build_yaml(f"mnist_expA2_L{L}", L, T=20))
    # Experiment B: K=6 endpoint, |Q|=4, T=10
    _write("expB_K6", _build_yaml("mnist_expB_K6", 4, T=10))
    # Experiment B: K=36 (2-digit, fan-in-1, d2 distractor), |Q|=4, T=10
    _write("expB_K36_fanin1", _build_yaml_dim2_fanin1("mnist_expB_K36_fanin1", 4, T=10))
    # Experiment B: K=216 fan-in-1 endpoint (guards read d1 only), |Q|=4, T=10
    _write("expB_K216_fanin1", _build_yaml_triplet("mnist_expB_K216_fanin1", 4, T=10))
    # Experiment B: K=216 fan-in-3 endpoint (cross-stream d1&d2&d3 guards), |Q|=4, T=10
    _write("expB_K216_fanin3", _build_yaml_triplet_fanin3("mnist_expB_K216_fanin3", 4, T=10))
    # Experiment B: K=216 fan-in-3 HARD (per-channel difficulty matched to fan-in-1), |Q|=4, T=10
    _write("expB_K216_fanin3hard", _build_yaml_triplet_fanin3hard("mnist_expB_K216_fanin3hard", 4, T=10))
    # Experiment B: K=216 fan-in-2 HARD (read-channel midpoint: d1,d2 hard; d3 distractor)
    _write("expB_K216_fanin2hard", _build_yaml_triplet_fanin2hard("mnist_expB_K216_fanin2hard", 4, T=10))


if __name__ == "__main__":
    main()
