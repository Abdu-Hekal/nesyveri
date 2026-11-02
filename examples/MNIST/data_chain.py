"""Generic chain-automaton data loader for the ablation experiments.

Unlike :func:`examples.MNIST.data.load_mnist_system_data` (whose accepting/
rejecting digit sequences are hand-constructed for one specific 4-state
automaton), this loader reads the automaton straight from the system YAML and
generates a balanced, correctly-labelled dataset for *any* chain automaton over
the single-digit MNIST alphabet (magnitude x parity, K=6).

It is used by the automaton-size ablations (experiments A and A2) and the K=6
configuration of the alphabet ablation (experiment B).

Guard semantics are taken from the same ``resolve_guard`` parser the verifier
uses, so labels match exactly what the verified map computes on clean inputs.
"""

from __future__ import annotations

import os
import random
from collections import defaultdict

import nnf
import torch
from torch.nn.utils.rnn import pad_sequence
from torchvision.datasets import MNIST
import torchvision.transforms as transforms


# --- MNIST single-digit -> symbol-atom truth assignment (domain knowledge) ----
def _digit_model(d: int, suffix: str = "") -> dict[str, bool]:
    return {
        f"smaller_than_3{suffix}": d < 3,
        f"between_3_and_6{suffix}": 3 <= d <= 6,
        f"larger_than_6{suffix}": d > 6,
        f"even{suffix}": d % 2 == 0,
        f"odd{suffix}": d % 2 != 0,
    }


_ALL_DIGITS = list(range(10))


def _satisfying_digits(guard: nnf.NNF, suffix: str = "") -> list[int]:
    return [d for d in _ALL_DIGITS if guard.satisfied_by(_digit_model(d, suffix))]


class _Chain:
    """Parsed chain automaton: ordered advance guards + self-loop guards.

    ``suffix`` selects the perception channel the guards read (``""`` for the
    single-digit alphabet, ``"_d1"`` for the fan-in-1 triplet chain).
    """

    def __init__(self, spec, suffix: str = ""):
        from src.verification.config import resolve_guard

        self.suffix = suffix
        self.initial = spec.automaton.initial
        self.accepting = set(spec.automaton.accepting)
        # guards[src][dst] = nnf
        guards: dict[int, dict[int, nnf.NNF]] = {}
        for t in spec.automaton.transitions:
            guards.setdefault(t.src, {})[t.dst] = resolve_guard(t.guard)
        self.guards = guards
        self.states = sorted(spec.automaton.states)

        # Self-loop guard per state (src->src), if any.
        self.selfloop_guard: dict[int, nnf.NNF] = {}
        for src, dests in guards.items():
            if src in dests:
                self.selfloop_guard[src] = dests[src]

        # Identify the accepting path via BFS (shortest #transitions from the
        # initial state to any accepting state).  This is robust to off-path
        # decoy states: the "advance" transitions are exactly the non-self-loop
        # steps along this path; everything else (decoy jumps, decoy chains) is
        # deliberately avoided when constructing positive sequences.
        parent: dict[int, tuple[int, nnf.NNF]] = {}
        frontier = [self.initial]
        visited = {self.initial}
        goal = None
        while frontier:
            nxt = []
            for s in frontier:
                if s in self.accepting:
                    goal = s
                    break
                for dst, g in guards.get(s, {}).items():
                    if dst != s and dst not in visited:
                        visited.add(dst)
                        parent[dst] = (s, g)
                        nxt.append(dst)
            if goal is not None:
                break
            frontier = nxt
        if goal is None and self.initial in self.accepting:
            goal = self.initial

        # Reconstruct ordered advance guards along initial -> accepting path.
        self.advance_guard: dict[int, nnf.NNF] = {}
        self.advance_dst: dict[int, int] = {}
        self.advance_order: list[int] = []
        path_edges = []
        cur = goal
        while cur is not None and cur in parent:
            src, g = parent[cur]
            path_edges.append((src, cur, g))
            cur = src
        for src, dst, g in reversed(path_edges):
            self.advance_guard[src] = g
            self.advance_dst[src] = dst
            self.advance_order.append(src)

    # -- concrete NFA acceptance (ground-truth label) --------------------------
    def accepts(self, digits: list[int]) -> bool:
        reach = {self.initial}
        for d in digits:
            m = _digit_model(d, self.suffix)
            nxt = set()
            for s in reach:
                for dst, g in self.guards.get(s, {}).items():
                    if g.satisfied_by(m):
                        nxt.add(dst)
            reach = nxt
            if not reach:
                break
        return bool(reach & self.accepting)


def _build_positive(chain: _Chain, T: int, rng: random.Random) -> list[int] | None:
    """Construct a length-T digit sequence that the chain accepts.

    Plants a satisfying digit for each advance guard at increasing positions and
    fills the gaps with self-loop-consistent digits for the current state.
    """
    adv_states = chain.advance_order
    n_adv = len(adv_states)
    if n_adv > T:
        return None

    # Precompute satisfying / self-loop digit pools per advancing state.
    adv_pool = {s: _satisfying_digits(chain.advance_guard[s], chain.suffix) for s in adv_states}
    loop_pool = {s: _satisfying_digits(chain.selfloop_guard[s], chain.suffix) for s in adv_states}
    if any(len(adv_pool[s]) == 0 for s in adv_states):
        return None

    # Choose strictly increasing advance positions in [0, T-1].
    positions = sorted(rng.sample(range(T), n_adv))

    seq: list[int] = []
    adv_idx = 0
    for pos in range(T):
        if adv_idx < n_adv and pos == positions[adv_idx]:
            s = adv_states[adv_idx]
            seq.append(rng.choice(adv_pool[s]))
            adv_idx += 1
        elif adv_idx < n_adv:
            s = adv_states[adv_idx]
            pool = loop_pool[s] if loop_pool[s] else _ALL_DIGITS
            seq.append(rng.choice(pool))
        else:
            # Past the last advance: in the accepting state (self-loop true).
            seq.append(rng.choice(_ALL_DIGITS))
    return seq


def _load_mnist_pool(only_test: bool):
    dataset = MNIST(os.path.expanduser("~/.cache/mnist"), train=not only_test, download=True)
    to_tensor = transforms.ToTensor()
    label2id: dict[int, list[int]] = defaultdict(list)
    for i, (_, label) in enumerate(dataset):
        label2id[int(label)].append(i)
    return dataset, to_tensor, label2id


def load_chain_system_data(config: dict, args) -> "DataBundle":
    from src.utils import resolve_num_sequences
    from src.verification.config import load_system_spec
    from src.verification.system import DataBundle

    num_sequences = resolve_num_sequences(args, config, default=2000)
    seed = int(config.get("seed", getattr(args, "seed", 123)))
    only_test = bool(config.get("only_test", True))
    T = int(config.get("fixed_sequence_length", config.get("T", 10)))

    spec = load_system_spec(args.config)
    chain = _Chain(spec)
    rng = random.Random(seed)

    n_pos = num_sequences // 2
    n_neg = num_sequences - n_pos

    # -- positives (constructive) --
    positives: list[list[int]] = []
    guard_pos = 0
    while len(positives) < n_pos and guard_pos < n_pos * 200:
        guard_pos += 1
        cand = _build_positive(chain, T, rng)
        if cand is not None and chain.accepts(cand):
            positives.append(cand)
    if len(positives) < n_pos:
        raise RuntimeError(
            f"Only generated {len(positives)}/{n_pos} positives for T={T}; "
            "chain may need more timesteps than T."
        )

    # -- negatives (rejection sampling of random sequences) --
    negatives: list[list[int]] = []
    guard_neg = 0
    while len(negatives) < n_neg and guard_neg < n_neg * 500:
        guard_neg += 1
        cand = [rng.choice(_ALL_DIGITS) for _ in range(T)]
        if not chain.accepts(cand):
            negatives.append(cand)
    if len(negatives) < n_neg:
        raise RuntimeError(f"Only generated {len(negatives)}/{n_neg} negatives for T={T}.")

    digit_seqs = positives + negatives
    raw_labels = [1] * len(positives) + [0] * len(negatives)

    # -- map digits -> MNIST image tensors --
    dataset, to_tensor, label2id = _load_mnist_pool(only_test)
    image_sequences = []
    for seq in digit_seqs:
        imgs = [to_tensor(dataset[rng.choice(label2id[d])][0]).float() for d in seq]
        image_sequences.append(torch.stack(imgs))

    padded = pad_sequence(image_sequences, batch_first=True, padding_value=0.0).float()
    seq_lengths = torch.tensor([len(s) for s in image_sequences])
    mask = (torch.arange(padded.size(1))[None, :] < seq_lengths[:, None]).float()
    labels_tensor = torch.tensor(raw_labels)

    return DataBundle(
        sequences=padded,
        mask=mask,
        labels=labels_tensor,
        original_indices=list(range(len(raw_labels))),
    )


def _triple_model(t: tuple[int, int, int]) -> dict[str, bool]:
    d1, d2, d3 = t
    m = {}
    m.update(_digit_model(d1, "_d1"))
    m.update(_digit_model(d2, "_d2"))
    m.update(_digit_model(d3, "_d3"))
    return m


_ALL_TRIPLES = [(a, b, c) for a in _ALL_DIGITS for b in _ALL_DIGITS for c in _ALL_DIGITS]


def load_chain_triplet_general(config: dict, args) -> "DataBundle":
    """General 3-digit chain labeller supporting arbitrary cross-stream guards.

    Unlike :func:`load_chain_triplet_data` (fan-in-1, d1-only), this handles
    guards that read any combination of the three digit streams -- e.g. the
    fan-in-3 configuration whose advance guards are d1&d2&d3 conjunctions.  Positive
    sequences are built by planting, at each advance step, a digit triple
    satisfying that step's guard, and filling other steps with triples that
    satisfy the corresponding self-loop guard; labels are confirmed by running
    the automaton over the triples.
    """
    from src.utils import resolve_num_sequences
    from src.verification.config import load_system_spec
    from src.verification.system import DataBundle

    num_sequences = resolve_num_sequences(args, config, default=2000)
    seed = int(config.get("seed", getattr(args, "seed", 123)))
    only_test = bool(config.get("only_test", True))
    T = int(config.get("fixed_sequence_length", config.get("T", 10)))

    spec = load_system_spec(args.config)
    chain = _Chain(spec)  # BFS gives advance_order + guards (over _d1/_d2/_d3 atoms)
    rng = random.Random(seed)

    def sat_triples(guard):
        return [t for t in _ALL_TRIPLES if guard.satisfied_by(_triple_model(t))]

    def accepts(triples):
        reach = {chain.initial}
        for t in triples:
            m = _triple_model(t)
            nxt = set()
            for s in reach:
                for dst, g in chain.guards.get(s, {}).items():
                    if g.satisfied_by(m):
                        nxt.add(dst)
            reach = nxt
            if not reach:
                break
        return bool(reach & chain.accepting)

    adv_states = chain.advance_order
    adv_pool = {s: sat_triples(chain.advance_guard[s]) for s in adv_states}
    loop_pool = {s: sat_triples(chain.selfloop_guard[s]) for s in adv_states if s in chain.selfloop_guard}
    if any(len(adv_pool[s]) == 0 for s in adv_states):
        raise RuntimeError("An advance guard has no satisfying digit triple.")

    def build_positive():
        n_adv = len(adv_states)
        if n_adv > T:
            return None
        positions = sorted(rng.sample(range(T), n_adv))
        seq, ai = [], 0
        for pos in range(T):
            if ai < n_adv and pos == positions[ai]:
                seq.append(rng.choice(adv_pool[adv_states[ai]]))
                ai += 1
            elif ai < n_adv:
                s = adv_states[ai]
                pool = loop_pool.get(s) or _ALL_TRIPLES
                seq.append(rng.choice(pool))
            else:
                seq.append(rng.choice(_ALL_TRIPLES))
        return seq

    n_pos = num_sequences // 2
    n_neg = num_sequences - n_pos
    positives, tries = [], 0
    while len(positives) < n_pos and tries < n_pos * 200:
        tries += 1
        c = build_positive()
        if c is not None and accepts(c):
            positives.append(c)
    if len(positives) < n_pos:
        raise RuntimeError(f"Only {len(positives)}/{n_pos} positives (T={T}).")
    negatives, tries = [], 0
    while len(negatives) < n_neg and tries < n_neg * 500:
        tries += 1
        c = [rng.choice(_ALL_TRIPLES) for _ in range(T)]
        if not accepts(c):
            negatives.append(c)
    if len(negatives) < n_neg:
        raise RuntimeError(f"Only {len(negatives)}/{n_neg} negatives (T={T}).")

    triple_seqs = positives + negatives
    raw_labels = [1] * len(positives) + [0] * len(negatives)

    dataset, to_tensor, label2id = _load_mnist_pool(only_test)

    def img(d):
        return to_tensor(dataset[rng.choice(label2id[d])][0]).float()

    seq_tensors = []
    for seq in triple_seqs:
        frames = [torch.cat([img(d1), img(d2), img(d3)], dim=0) for (d1, d2, d3) in seq]
        seq_tensors.append(torch.stack(frames))

    padded = pad_sequence(seq_tensors, batch_first=True, padding_value=0.0).float()
    seq_lengths = torch.tensor([len(s) for s in seq_tensors])
    mask = (torch.arange(padded.size(1))[None, :] < seq_lengths[:, None]).float()
    labels_tensor = torch.tensor(raw_labels, dtype=torch.long)
    return DataBundle(sequences=padded, mask=mask, labels=labels_tensor,
                      original_indices=list(range(len(raw_labels))))


def load_chain_multidigit_data(config: dict, args) -> "DataBundle":
    """General N-digit chain labeller (N = ``num_digits`` from the config).

    Guards may read any subset of the N streams; unread streams are random
    distractors that enlarge the joint alphabet (K = 6^N) without affecting the
    label.  Used for the K=36 (N=2) encoding midpoint; subsumes the triplet
    (N=3) loader.  Sequences are (B, T, N, H, W) for the N-stream CNN.
    """
    import itertools
    from src.utils import resolve_num_sequences
    from src.verification.config import load_system_spec
    from src.verification.system import DataBundle

    num_sequences = resolve_num_sequences(args, config, default=2000)
    seed = int(config.get("seed", getattr(args, "seed", 123)))
    only_test = bool(config.get("only_test", True))
    T = int(config.get("fixed_sequence_length", config.get("T", 10)))
    ndig = int(config.get("num_digits", 3))

    spec = load_system_spec(args.config)
    chain = _Chain(spec)  # BFS -> advance_order + guards (over _d1.._dN atoms)
    rng = random.Random(seed)

    def model(tup):
        m = {}
        for i, d in enumerate(tup):
            m.update(_digit_model(d, f"_d{i+1}"))
        return m

    ALL = list(itertools.product(_ALL_DIGITS, repeat=ndig))

    def sat(guard):
        return [t for t in ALL if guard.satisfied_by(model(t))]

    def accepts(tuples):
        reach = {chain.initial}
        for t in tuples:
            m = model(t)
            nxt = set()
            for s in reach:
                for dst, g in chain.guards.get(s, {}).items():
                    if g.satisfied_by(m):
                        nxt.add(dst)
            reach = nxt
            if not reach:
                break
        return bool(reach & chain.accepting)

    adv = chain.advance_order
    adv_pool = {s: sat(chain.advance_guard[s]) for s in adv}
    loop_pool = {s: sat(chain.selfloop_guard[s]) for s in adv if s in chain.selfloop_guard}
    if any(len(adv_pool[s]) == 0 for s in adv):
        raise RuntimeError("An advance guard has no satisfying digit tuple.")

    def build_positive():
        n = len(adv)
        if n > T:
            return None
        pos = sorted(rng.sample(range(T), n))
        seq, ai = [], 0
        for p in range(T):
            if ai < n and p == pos[ai]:
                seq.append(rng.choice(adv_pool[adv[ai]])); ai += 1
            elif ai < n:
                seq.append(rng.choice(loop_pool.get(adv[ai]) or ALL))
            else:
                seq.append(rng.choice(ALL))
        return seq

    n_pos = num_sequences // 2
    n_neg = num_sequences - n_pos
    positives, tries = [], 0
    while len(positives) < n_pos and tries < n_pos * 300:
        tries += 1
        c = build_positive()
        if c is not None and accepts(c):
            positives.append(c)
    if len(positives) < n_pos:
        raise RuntimeError(f"Only {len(positives)}/{n_pos} positives (T={T}, ndig={ndig}).")
    negatives, tries = [], 0
    while len(negatives) < n_neg and tries < n_neg * 500:
        tries += 1
        c = [rng.choice(ALL) for _ in range(T)]
        if not accepts(c):
            negatives.append(c)
    if len(negatives) < n_neg:
        raise RuntimeError(f"Only {len(negatives)}/{n_neg} negatives.")

    seqs = positives + negatives
    raw_labels = [1] * len(positives) + [0] * len(negatives)
    dataset, to_tensor, label2id = _load_mnist_pool(only_test)

    def img(d):
        return to_tensor(dataset[rng.choice(label2id[d])][0]).float()

    seq_tensors = []
    for seq in seqs:
        frames = [torch.cat([img(d) for d in tup], dim=0) for tup in seq]  # (ndig,H,W)
        seq_tensors.append(torch.stack(frames))  # (T, ndig, H, W)
    padded = pad_sequence(seq_tensors, batch_first=True, padding_value=0.0).float()
    seq_lengths = torch.tensor([len(s) for s in seq_tensors])
    mask = (torch.arange(padded.size(1))[None, :] < seq_lengths[:, None]).float()
    labels_tensor = torch.tensor(raw_labels, dtype=torch.long)
    return DataBundle(sequences=padded, mask=mask, labels=labels_tensor,
                      original_indices=list(range(len(raw_labels))))


def load_chain_triplet_data(config: dict, args) -> "DataBundle":
    """Fan-in-1 chain over the 3-digit (K=216) MNIST alphabet.

    The automaton guards read only channel d1, so sequence acceptance depends
    solely on the d1 stream; channels d2/d3 are random distractors that inflate
    the joint-assignment alphabet to K=216 without affecting the label.  This
    isolates the *encoding cost* of the joint-K LSE from the *margin cost* of
    guard fan-in (Experiment B).  Generated programmatically -- no
    clingo / .lp dependency.
    """
    from src.utils import resolve_num_sequences
    from src.verification.config import load_system_spec
    from src.verification.system import DataBundle

    num_sequences = resolve_num_sequences(args, config, default=2000)
    seed = int(config.get("seed", getattr(args, "seed", 123)))
    only_test = bool(config.get("only_test", True))
    T = int(config.get("fixed_sequence_length", config.get("T", 10)))

    spec = load_system_spec(args.config)
    chain = _Chain(spec, suffix="_d1")
    rng = random.Random(seed)

    n_pos = num_sequences // 2
    n_neg = num_sequences - n_pos

    positives_d1: list[list[int]] = []
    tries = 0
    while len(positives_d1) < n_pos and tries < n_pos * 200:
        tries += 1
        cand = _build_positive(chain, T, rng)
        if cand is not None and chain.accepts(cand):
            positives_d1.append(cand)
    if len(positives_d1) < n_pos:
        raise RuntimeError(f"Only {len(positives_d1)}/{n_pos} positives (T={T}).")

    negatives_d1: list[list[int]] = []
    tries = 0
    while len(negatives_d1) < n_neg and tries < n_neg * 500:
        tries += 1
        cand = [rng.choice(_ALL_DIGITS) for _ in range(T)]
        if not chain.accepts(cand):
            negatives_d1.append(cand)
    if len(negatives_d1) < n_neg:
        raise RuntimeError(f"Only {len(negatives_d1)}/{n_neg} negatives (T={T}).")

    d1_seqs = positives_d1 + negatives_d1
    raw_labels = [1] * len(positives_d1) + [0] * len(negatives_d1)

    dataset, to_tensor, label2id = _load_mnist_pool(only_test)

    def img(d: int):
        return to_tensor(dataset[rng.choice(label2id[d])][0]).float()

    seq_tensors = []
    for d1_seq in d1_seqs:
        frames = []
        for d1 in d1_seq:
            d2 = rng.choice(_ALL_DIGITS)
            d3 = rng.choice(_ALL_DIGITS)
            # (3, H, W): channel 0=d1, 1=d2, 2=d3
            frames.append(torch.cat([img(d1), img(d2), img(d3)], dim=0))
        seq_tensors.append(torch.stack(frames))  # (T, 3, H, W)

    padded = pad_sequence(seq_tensors, batch_first=True, padding_value=0.0).float()
    seq_lengths = torch.tensor([len(s) for s in seq_tensors])
    mask = (torch.arange(padded.size(1))[None, :] < seq_lengths[:, None]).float()
    labels_tensor = torch.tensor(raw_labels, dtype=torch.long)

    return DataBundle(
        sequences=padded,
        mask=mask,
        labels=labels_tensor,
        original_indices=list(range(len(raw_labels))),
    )
