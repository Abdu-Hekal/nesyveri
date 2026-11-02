"""N-stream MNIST CNN: the shared NormalizedSimpleEventCNN applied to each of
``num_streams`` grayscale channels, outputs concatenated to 5*num_streams logits.

Generalises TripletNormalizedSimpleEventCNN to any channel count; used for the
K=36 (2-digit) alphabet ablation.  Same checkpoint as dim-1 MNIST.
"""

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


NormalizedSimpleEventCNN = _load_mnist_model_def().NormalizedSimpleEventCNN


class MultiStreamNormalizedSimpleEventCNN(nn.Module):
    """Input ``(B, num_streams, H, W)`` -> ``(B, 5*num_streams)`` logits."""

    def __init__(self, num_classes: int = 5, num_streams: int = 2):
        super().__init__()
        if num_classes != 5:
            raise ValueError("expects num_classes=5 per stream")
        self.num_streams = int(num_streams)
        self.stream = NormalizedSimpleEventCNN(num_classes=num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outs = [self.stream(x[:, i:i + 1]) for i in range(self.num_streams)]
        return torch.cat(outs, dim=-1)

    def load_state_dict(self, state_dict, strict: bool = True):  # type: ignore[override]
        return self.stream.load_state_dict(state_dict, strict=strict)
