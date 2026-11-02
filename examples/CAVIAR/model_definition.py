"""
CAVIAR symbol grounder aligned with nesya (https://github.com/nmanginas/nesya/tree/main/nesya/caviar).

Matches nesya CaviarNet:
- CNN backbone: Conv2d(3,32,5,1) + ReLU + MaxPool2d(2) x4, no adaptive pool (80x80 -> 64 dims)
- p1, p2: Linear(64, 4) each (walking, running, active, inactive)
- close_p1_p2: nesya uses distance < 25 (deterministic); we support both distance and learned

Input: (B, 3, 80, 160) stacked crops [p1 left 80x80 | p2 right 80x80]
Output: 10 logits [p1_x4, p2_x4, close_x2]
"""

import torch
import torch.nn as nn


class CaviarSymbolGrounder(nn.Module):
    """
    CNN for CAVIAR, aligned with nesya CaviarNet.
    Processes stacked (p1 | p2) crops (3, 80, 160).
    Output: 10 logits [p1_x4, p2_x4, close_x2]
    """

    def __init__(self):
        super().__init__()
        # nesya CNN backbone (neural/neural.py): 4 conv blocks, 80x80 -> 1x1 -> 64 dims
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 5, 1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 5, 1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 5, 1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 5, 1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        # nesya: projection = Linear(64, 4) for p1 and p2
        self.p1_proj = nn.Linear(64, 4)
        self.p2_proj = nn.Linear(64, 4)
        # nesya uses distance < 25 for close (deterministic). We learn from concat(e1,e2) when distance is None.
        self.close_proj = nn.Linear(128, 2)

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode 80x80 crop to 64-dim vector (matches nesya CNN.forward)."""
        return self.encoder(x).reshape(x.shape[0], -1)

    def forward(
        self,
        x: torch.Tensor,
        distance: torch.Tensor | None = None,
        close_val: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # x: (B, 3, 80, 160) - p1 left 80x80, p2 right 80x80
        p1_crop = x[:, :, :, :80]   # (B, 3, 80, 80)
        p2_crop = x[:, :, :, 80:]  # (B, 3, 80, 80)
        e1 = self._encode(p1_crop)  # (B, 64)
        e2 = self._encode(p2_crop)  # (B, 64)
        p1_logits = self.p1_proj(e1)
        p2_logits = self.p2_proj(e2)
        if close_val is not None:
            # Pre-computed (e.g. for verification to avoid Less op in CROWN)
            eps = 1e-6
            close_logits = torch.stack(
                [torch.log(close_val + eps), torch.log(1.0 - close_val + eps)],
                dim=-1,
            )
        elif distance is not None:
            # nesya: close(p1,p2) = (distances < 25).float() (training path)
            close_val = (distance < 25.0).float()
            eps = 1e-6
            close_logits = torch.stack(
                [torch.log(close_val + eps), torch.log(1.0 - close_val + eps)],
                dim=-1,
            )
        else:
            close_logits = self.close_proj(torch.cat([e1, e2], dim=-1))
        return torch.cat([p1_logits, p2_logits, close_logits], dim=-1)
