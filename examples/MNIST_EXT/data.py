"""
Load MNIST_EXT benchmarks from pre-generated Clingo ``.lp`` files under ``examples/MNIST_EXT/<dataset>/``.

Resolves digit sequences to MNIST image tensors for verification with ``nesyveri.py``.
"""

from __future__ import annotations

import os
import random
import re
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torchvision.transforms as transforms
from torch.nn.utils.rnn import pad_sequence
from torchvision.datasets import MNIST


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _parse_lp_dim1(text: str) -> tuple[dict[int, list[int]], dict[int, int]]:
    by_t: dict[int, dict[int, int]] = defaultdict(dict)
    for m in re.finditer(r"seq\((\d+),obs\(d1,(\d+)\),(\d+)\)\.", text):
        sid, digit, t = int(m.group(1)), int(m.group(2)), int(m.group(3))
        by_t[sid][t] = digit
    labels: dict[int, int] = {}
    for m in re.finditer(r"class\((\d+),(\d+)\)", text):
        labels[int(m.group(1))] = int(m.group(2))

    seqs: dict[int, list[int]] = {}
    for sid, ts in by_t.items():
        if not ts:
            continue
        tmax = max(ts.keys())
        digits = [ts[t] for t in range(tmax + 1)]
        seqs[sid] = digits
    return seqs, labels


def _parse_lp_dim3(text: str) -> tuple[dict[int, list[tuple[int, int, int]]], dict[int, int]]:
    streams: dict[str, dict[int, dict[int, int]]] = {
        "d1": defaultdict(dict),
        "d2": defaultdict(dict),
        "d3": defaultdict(dict),
    }
    for key in ("d1", "d2", "d3"):
        pat = rf"seq\((\d+),obs\({key},(\d+)\),(\d+)\)\."
        for m in re.finditer(pat, text):
            sid, digit, t = int(m.group(1)), int(m.group(2)), int(m.group(3))
            streams[key][sid][t] = digit
    labels: dict[int, int] = {}
    for m in re.finditer(r"class\((\d+),(\d+)\)", text):
        labels[int(m.group(1))] = int(m.group(2))

    seqs: dict[int, list[tuple[int, int, int]]] = {}
    sids = set(streams["d1"].keys()) & set(streams["d2"].keys()) & set(streams["d3"].keys())
    for sid in sids:
        tmax = max(
            max(streams["d1"][sid].keys(), default=-1),
            max(streams["d2"][sid].keys(), default=-1),
            max(streams["d3"][sid].keys(), default=-1),
        )
        triples: list[tuple[int, int, int]] = []
        for t in range(tmax + 1):
            triples.append(
                (
                    streams["d1"][sid][t],
                    streams["d2"][sid][t],
                    streams["d3"][sid][t],
                )
            )
        seqs[sid] = triples
    return seqs, labels


def load_mnist_ext_data(config: dict, args: Any) -> "DataBundle":
    """
    YAML ``data.args``:

    - ``dataset_root``: path relative to repository root, e.g.
      ``examples/MNIST_EXT/len_30_dim_3_10_states_3variate``
    - ``only_test``: if true, load ``clingo_generated_test.lp``; else train split
    - ``dim``: ``1`` or ``3``. For ``3``, d1–d3 are stacked as channels ``(B, T, 3, H, W)`` (no aux tensors).
    """
    from src.utils import cap_num_sequences, resolve_num_sequences
    from src.verification.system import DataBundle

    root = _repo_root()
    dataset_root = config.get("dataset_root")
    if not dataset_root:
        raise ValueError(
            "mnist_ext loader requires data.args.dataset_root "
            "(e.g. examples/MNIST_EXT/len_30_dim_3_10_states_3variate)"
        )
    lp_dir = root / dataset_root
    if not lp_dir.is_dir():
        raise FileNotFoundError(f"dataset_root not found: {lp_dir}")

    only_test = bool(config.get("only_test", True))
    split = "test" if only_test else "train"
    lp_path = lp_dir / f"clingo_generated_{split}.lp"
    if not lp_path.is_file():
        raise FileNotFoundError(f"Missing LP file: {lp_path}")

    dim = int(config.get("dim", 1))
    text = lp_path.read_text(encoding="utf-8")
    if dim == 1:
        seq_digits, labels_map = _parse_lp_dim1(text)
    elif dim == 3:
        seq_digits, labels_map = _parse_lp_dim3(text)
    else:
        raise ValueError("dim must be 1 or 3")

    entries: list[tuple[int, Any, int]] = []
    for sid in sorted(seq_digits.keys()):
        if sid not in labels_map:
            continue
        entries.append((sid, seq_digits[sid], labels_map[sid]))

    random_seed = int(config.get("seed", getattr(args, "seed", 123)))
    random.seed(random_seed)

    mnist_raw = MNIST(
        os.path.expanduser("~/.cache/mnist"),
        train=not only_test,
        download=True,
    )
    label2id: dict[int, list[int]] = defaultdict(list)
    for i, (_, lab) in enumerate(mnist_raw):
        label2id[int(lab)].append(i)

    to_tensor = transforms.ToTensor()

    def tensor_from_idx(idx: int) -> torch.Tensor:
        img, _ = mnist_raw[idx]
        return to_tensor(img).float()

    num_requested = resolve_num_sequences(args, config, default=min(2000, len(entries)))
    num_use = cap_num_sequences(num_requested, len(entries), source_name="mnist_ext")
    if num_use < len(entries):
        e0 = [e for e in entries if e[2] == 0]
        e1 = [e for e in entries if e[2] == 1]
        n0_tgt, n1_tgt = num_use // 2, num_use - (num_use // 2)
        if len(e0) >= n0_tgt and len(e1) >= n1_tgt:
            rng = random.Random(random_seed)
            rng.shuffle(e0)
            rng.shuffle(e1)
            picked = e0[:n0_tgt] + e1[:n1_tgt]
            picked.sort(key=lambda t: t[0])
            entries = picked
        else:
            warnings.warn(
                "mnist_ext: cannot take a balanced label split "
                f"({n0_tgt} label-0 + {n1_tgt} label-1); "
                f"have {len(e0)}/{len(e1)}. Using the first {num_use} sequences in sorted-ID order.",
                UserWarning,
                stacklevel=1,
            )
            entries = entries[:num_use]

    raw_labels: list[int] = []
    aux_inputs: dict[str, torch.Tensor] | None = None
    if dim == 1:
        idx_sequences: list[list[int]] = []
        for _sid, seq, lab in entries:
            idx_sequences.append([random.choice(label2id[d]) for d in seq])
            raw_labels.append(lab)
        image_sequences = [
            torch.stack([tensor_from_idx(i) for i in seq]) for seq in idx_sequences
        ]
        padded = pad_sequence(image_sequences, batch_first=True, padding_value=0.0).float()
    else:
        idx_sequences_t: list[list[tuple[int, int, int]]] = []
        for _sid, seq, lab in entries:
            row: list[tuple[int, int, int]] = []
            for d1, d2, d3 in seq:
                row.append(
                    (
                        random.choice(label2id[d1]),
                        random.choice(label2id[d2]),
                        random.choice(label2id[d3]),
                    )
                )
            idx_sequences_t.append(row)
            raw_labels.append(lab)
        stacks_d1 = []
        stacks_d2 = []
        stacks_d3 = []
        for seq in idx_sequences_t:
            f1, f2, f3 = [], [], []
            for i1, i2, i3 in seq:
                f1.append(tensor_from_idx(i1))
                f2.append(tensor_from_idx(i2))
                f3.append(tensor_from_idx(i3))
            stacks_d1.append(torch.stack(f1, dim=0))
            stacks_d2.append(torch.stack(f2, dim=0))
            stacks_d3.append(torch.stack(f3, dim=0))
        p1 = pad_sequence(stacks_d1, batch_first=True, padding_value=0.0).float()
        p2 = pad_sequence(stacks_d2, batch_first=True, padding_value=0.0).float()
        p3 = pad_sequence(stacks_d3, batch_first=True, padding_value=0.0).float()
        # Stack d1,d2,d3 in the channel dim so verification uses one 5D tensor (no aux inputs).
        # LiRPA e2e matches dim-1: a single BoundedTensor over (B,T,C,H,W) with C=3.
        padded = torch.cat([p1, p2, p3], dim=2)
        aux_inputs = None

    seq_lengths = torch.tensor([len(e[1]) for e in entries])
    mask = (torch.arange(padded.size(1))[None, :] < seq_lengths[:, None]).float()
    labels_tensor = torch.tensor(raw_labels, dtype=torch.long)
    original_indices = list(range(len(raw_labels)))

    return DataBundle(
        sequences=padded,
        mask=mask,
        labels=labels_tensor,
        original_indices=original_indices,
        aux_inputs=aux_inputs,
    )
