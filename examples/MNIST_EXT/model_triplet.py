"""Tri-stream MNIST CNN: same weights as ``NormalizedSimpleEventCNN``, applied to d1/d2/d3."""

import importlib.util
from pathlib import Path

import torch
import torch.nn as nn


def _load_mnist_model_def():
    p = Path(__file__).resolve().parent.parent / "MNIST" / "model_definition.py"
    spec = importlib.util.spec_from_file_location("mnist_model_definition", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


_m = _load_mnist_model_def()
NormalizedSimpleEventCNN = _m.NormalizedSimpleEventCNN


class TripletNormalizedSimpleEventCNN(nn.Module):
    """
    Three parallel digit streams encoded as **three grayscale channels** per timestep.

    **Input per timestep:** ``(B, 3, H, W)``, with channel 0 = d1, 1 = d2, 2 = d3. The full
    video tensor from ``load_mnist_ext_data(..., dim=3)`` is ``(B, T, 3, H, W)``.

    One shared ``NormalizedSimpleEventCNN`` (5 logits) is applied to each channel slice;
    outputs are concatenated to **15 logits** per timestep: ``[d1 | d2 | d3]``.

    There is no branching on shapes or optional kwargs so **tracing / auto_LiRPA**
    sees a single static graph (avoids ``TracerWarning`` on tensor→bool).

    Weights load from the same checkpoint as dim-1 MNIST (``cnn_no_softmax.pt``).
    """

    def __init__(self, num_classes: int = 5):
        super().__init__()
        if num_classes != 5:
            raise ValueError("TripletNormalizedSimpleEventCNN expects num_classes=5 per stream (15 logits total).")
        self.stream = NormalizedSimpleEventCNN(num_classes=num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Fixed 3-way split, no Python control flow on shapes (trace-friendly).
        o1 = self.stream(x[:, 0:1])
        o2 = self.stream(x[:, 1:2])
        o3 = self.stream(x[:, 2:3])
        return torch.cat([o1, o2, o3], dim=-1)

    def load_state_dict(self, state_dict, strict: bool = True):  # type: ignore[override]
        return self.stream.load_state_dict(state_dict, strict=strict)
