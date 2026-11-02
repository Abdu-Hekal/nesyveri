"""
CAVIAR data loader for temporal NeSy verification.
Loads video sequences with bounding box crops (from nesya/caviar).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torchvision
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from src.utils import resolve_num_sequences
from src.verification.system import DataBundle

from examples.CAVIAR.caviar_utils import parse_caviar_dataset

# Remove problematic sequences (from nesya caviar_vision) plus spgt:0,
# whose Split.mpg is missing from the upstream NeSyA archive.
REMOVE_KEYS = {
    "fomdgt2:2", "fomdgt2:3", "lb1gt:1", "lb2gt:0", "lb2gt:1",
    "lbgt:0", "lbpugt:0", "lbpugt:1",
    "spgt:0",  # Split.mpg missing in upstream nesya/caviar zip
}

SIMPLE_EVENT2ID = {"walking": 0, "running": 1, "active": 2, "inactive": 3}
INT2LABEL = {0: "no_event", 1: "moving", 2: "interacting"}


def _silver_events_for_history(history: list[dict]) -> list[int]:
    """Run the CAVIAR automaton on ground-truth atoms (p1/p2 simple_event +
    distance < 25) and return the sequence of automaton states. This is the
    "silver label" the model is trained to predict (see train.py); using it
    as ground-truth for sequence verification matches what the model was
    optimized for, rather than the noisier per-frame ``complex_event``
    annotation."""
    state = 0
    silvers: list[int] = []
    for frame in history:
        p1_evt = frame["objects"][0]["simple_event"]
        p2_evt = frame["objects"][1]["simple_event"]
        close = frame["distance"] < 25.0
        a = SIMPLE_EVENT2ID[p1_evt]
        b = SIMPLE_EVENT2ID[p2_evt]
        p1_walking, p1_running, p1_active, p1_inactive = (a == i for i in range(4))
        p2_walking, p2_running, p2_active, p2_inactive = (b == i for i in range(4))
        t12 = p1_walking and p2_walking and close
        t13 = close and (p1_active or p1_inactive) and (p2_active or p2_inactive)
        t21 = ((not close) and (p1_walking or p2_walking)) \
              or (p1_active and (p2_active or p2_inactive)) \
              or (p1_inactive and p2_active) \
              or p1_running or p2_running
        t31 = ((not close) and (p1_walking or p2_walking)) or p1_running or p2_running
        if state == 0:
            if t12: state = 1
            elif t13: state = 2
            else: state = 0
        elif state == 1:
            state = 0 if t21 else 1
        elif state == 2:
            state = 0 if t31 else 2
        silvers.append(state)
    return silvers


def _extract_bbox_crop(frame: torch.Tensor, obj: dict, size: int = 80) -> torch.Tensor:
    """Extract and resize bounding box crop from frame. frame: (C, H, W)."""
    xc, yc = obj["box_xcenter"], obj["box_ycenter"]
    w, h = obj["box_width"], obj["box_height"]
    x0 = max(0, xc - w // 2)
    y0 = max(0, yc - h // 2)
    x1 = min(frame.shape[2], xc + w // 2)
    y1 = min(frame.shape[1], yc + h // 2)
    if x1 <= x0 or y1 <= y0:
        return torch.zeros(3, size, size)
    crop = frame[:, y0:y1, x0:x1]
    return torch.nn.functional.interpolate(
        crop.unsqueeze(0), size=(size, size), mode="bilinear", align_corners=False
    ).squeeze(0)


def _load_video_frames(video_path: Path) -> torch.Tensor:
    """Load video as (T, C, H, W) tensor."""
    if not video_path.exists():
        return torch.zeros(0, 3, 240, 320)  # placeholder
    try:
        video, _, _ = torchvision.io.read_video(str(video_path), pts_unit="sec")
        return video.permute(0, 3, 1, 2)  # (T, C, H, W)
    except Exception:
        return torch.zeros(0, 3, 240, 320)


class CaviarSequenceDataset(Dataset):
    """
    CAVIAR video sequences: two-person tracking with complex events.
    Each sample: stacked bbox crops (p1 left, p2 right) per frame -> (T, 3, 80, 160)
    Label: 0=no_event, 1=moving, 2=interacting. For binary verification: 1=moving (accepting).
    """

    def __init__(
        self,
        root_dir: str | Path,
        subset: str = "all",
        test_keys: set[str] | None = None,
        min_frames: int = 20,
        seq_len: int | None = None,
        stride: int = 1,
    ):
        self.root_dir = Path(root_dir)
        self.min_frames = min_frames
        self.seq_len = seq_len
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")
        self.stride = stride
        test_keys = test_keys or {"fomdgt2:0", "fra2gt:0", "lb1gt:0", "wk2gt:0", "mwt1gt:0"}

        raw = parse_caviar_dataset(root_dir, minimum_frames=min_frames)
        filtered = {
            k: v for k, v in raw.items()
            if k not in REMOVE_KEYS
        }

        if subset == "test":
            self.keys = [k for k in filtered if k in test_keys]
        elif subset == "train":
            self.keys = [k for k in filtered if k not in test_keys]
        else:
            self.keys = list(filtered.keys())

        self.data = {k: filtered[k] for k in self.keys if k in filtered}

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, torch.Tensor, torch.Tensor]:
        """Returns ``(seq, silver_state_at_T, frame_labels, distances)``.

        The second element is the *silver state* at the final frame (3-class:
        0=no_event, 1=moving, 2=interacting), produced by running the
        automaton on ground-truth atoms (p1/p2 simple_event + distance < 25)
        exactly as in train.py. This is the state the end-to-end NeSy
        pipeline should output if perception were perfect, and is what the
        model was trained to predict per-frame.

        For verification we use this as a per-sequence "accepting state":
        each sequence is verified against ``argmax_c P(state[T]=c) = silver``
        (3-class robustness), rather than a fixed binary "is moving"."""
        key = self.keys[idx]
        if key not in self.data:
            return torch.zeros(1, 3, 80, 160), 0, torch.zeros(1, dtype=torch.long), torch.zeros(1)
        item = self.data[key]
        video_path = self.root_dir / item["video_file"]
        frames = _load_video_frames(video_path)

        seq_frames = []
        labels_list = []
        distances_list = []
        valid_history: list[dict] = []
        # Stride-k subsampling: keep every k-th history entry.  CNN is per-
        # frame and the automaton is event-driven, so this just chooses
        # which frames the system runs over. No model retraining is needed.
        # Silver labels are recomputed below from the kept history, so the
        # verification target stays consistent with the downsampled trajectory.
        kept_history = item["history"][:: self.stride]
        for h in kept_history:
            fid = h["frame_id"]
            if fid >= frames.shape[0]:
                continue
            frame = frames[fid].float() / 255.0
            obj0 = {**h["objects"][0], "box_xcenter": h["objects"][0]["box_xcenter"],
                    "box_ycenter": h["objects"][0]["box_ycenter"],
                    "box_width": h["objects"][0]["box_width"],
                    "box_height": h["objects"][0]["box_height"]}
            obj1 = {**h["objects"][1], "box_xcenter": h["objects"][1]["box_xcenter"],
                    "box_ycenter": h["objects"][1]["box_ycenter"],
                    "box_width": h["objects"][1]["box_width"],
                    "box_height": h["objects"][1]["box_height"]}
            c1 = _extract_bbox_crop(frame, obj0)
            c2 = _extract_bbox_crop(frame, obj1)
            stacked = torch.cat([c1, c2], dim=2)  # (3, 80, 160)
            seq_frames.append(stacked)
            ce = h["complex_event"]
            lab = 1 if ce == "moving" else (2 if ce == "interacting" else 0)
            labels_list.append(lab)
            distances_list.append(h["distance"])
            valid_history.append(h)

        if not seq_frames:
            return torch.zeros(1, 3, 80, 160), 0, torch.zeros(1, dtype=torch.long), torch.zeros(1)

        # Compute silver labels (automaton run on ground-truth atoms).
        silvers = _silver_events_for_history(valid_history)

        seq = torch.stack(seq_frames)
        labels = torch.tensor(labels_list, dtype=torch.long)
        silvers_t = torch.tensor(silvers, dtype=torch.long)
        distances = torch.tensor(distances_list, dtype=torch.float32)
        if self.seq_len:
            seq = seq[: self.seq_len]
            labels = labels[: self.seq_len]
            silvers_t = silvers_t[: self.seq_len]
            distances = distances[: self.seq_len]
        # Silver state at the final frame (3-class: 0/1/2).  For verification
        # this is converted to a per-sequence accepting_mask = one_hot(silver).
        silver_state_at_T = int(silvers_t[-1]) if silvers_t.numel() > 0 else 0
        return seq, silver_state_at_T, labels, distances


def load_caviar_system_data(config: dict[str, Any], args: Any) -> DataBundle:
    import os
    assets_dir = config.get("caviar_dir", str(Path.home() / ".cache" / "caviar_raw" / "caviar_videos"))
    assets_dir = Path(os.path.expanduser(assets_dir))
    if not assets_dir.is_absolute():
        project_root = Path(__file__).resolve().parent.parent.parent
        assets_dir = project_root / assets_dir

    num_sequences = resolve_num_sequences(args, config, default=50)
    subset = config.get("subset", "all")
    seq_len = config.get("seq_len")
    stride = int(config.get("stride", 1))

    dataset = CaviarSequenceDataset(
        root_dir=assets_dir,
        subset=subset,
        min_frames=config.get("min_frames", 20),
        seq_len=seq_len,
        stride=stride,
    )

    if len(dataset) == 0:
        return DataBundle(
            sequences=torch.zeros(1, 1, 3, 80, 160),
            mask=torch.ones(1, 1),
            labels=torch.zeros(1, dtype=torch.long),
            original_indices=[0],
            aux_inputs=None,
            accepting_states_per_sequence=torch.zeros(1, dtype=torch.long),
        )

    sequences = []
    silver_states = []
    distances_list = []
    n = min(len(dataset), num_sequences)
    for i in range(n):
        seq, silver_state, _, dist = dataset[i]
        sequences.append(seq)
        silver_states.append(silver_state)
        distances_list.append(dist)

    padded = pad_sequence(sequences, batch_first=True, padding_value=0.0).float()
    mask = (torch.arange(padded.size(1))[None, :] < torch.tensor([s.size(0) for s in sequences])[:, None]).float()
    # All sequences verify the *positive* claim ("model predicts silver state
    # at T under perturbation").  The per-sequence accepting state lives in
    # ``accepting_states_per_sequence``.
    labels_tensor = torch.ones(n, dtype=torch.long)
    silver_states_tensor = torch.tensor(silver_states, dtype=torch.long)
    original_indices = list(range(n))
    # Pad distances and compute close_val = (distance < 25).float() for nesya
    padded_dist = pad_sequence(distances_list, batch_first=True, padding_value=0.0).float()
    close_val = (padded_dist < 25.0).float()  # nesya: close_p1_p2 from distance < 25

    return DataBundle(
        sequences=padded,
        mask=mask,
        labels=labels_tensor,
        original_indices=original_indices,
        aux_inputs={"close_val": close_val},
        accepting_states_per_sequence=silver_states_tensor,
    )
