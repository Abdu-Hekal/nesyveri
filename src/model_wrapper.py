import torch
import torch.nn as nn
from typing import Dict


class TimeDistributedLogitsWrapper(nn.Module):
    """Returns raw logits (B, T, K) without softmax. For log-semiring use.
    Supports optional auxiliary inputs via **aux_inputs."""
    def __init__(self, model: nn.Module):
        super().__init__()
        self.td_cnn = TimeDistributedSimpleCNN(model)

    def forward(self, x: torch.Tensor, **aux_inputs) -> torch.Tensor:
        return self.td_cnn(x, **aux_inputs)


class TimeDistributedSimpleCNN(nn.Module):
    """
    Apply a 2D CNN to each time step sequentially.
    Input:  (B, T, C, H, W), optional **aux_inputs (each B, T or B, T, ...)
    Output: (B, T, num_classes)
    """
    def __init__(self, base_cnn: nn.Module):
        super().__init__()
        self.base = base_cnn

    def forward(self, x: torch.Tensor, **aux_inputs) -> torch.Tensor:
        B, T = x.shape[:2]
        outputs = []
        for t in range(T):
            xt = x[:, t]
            aux_t = {k: v[:, t] if v.dim() >= 2 else v for k, v in aux_inputs.items()}
            if aux_t:
                yt = self.base(xt, **aux_t)
            else:
                yt = self.base(xt)
            outputs.append(yt.unsqueeze(1))
        logits = torch.cat(outputs, dim=1)
        return logits



class TimeDistributedGeneralSymbolicWrapper(nn.Module):
    """
    Time-distributed softmax over symbol groups for the clean-prediction filter.

    Accepts (B, T, C, H, W); returns dict[group] -> (B, T, |group|) of softmax
    probabilities computed via the LSE decomposition softmax_i(x) =
    exp(x_i - logsumexp(x)) (mean shift for stability).
    """
    def __init__(
        self,
        model: nn.Module,
        symbol_config: Dict[str, tuple[int, int]],
    ):
        super().__init__()
        self.td_cnn = TimeDistributedSimpleCNN(model)
        self.symbol_config = symbol_config

    def forward(self, x: torch.Tensor, **aux_inputs) -> dict[str, torch.Tensor]:
        logits = self.td_cnn(x, **aux_inputs)  # (B, T, num_classes)
        symbol_tensors: dict[str, torch.Tensor] = {}

        for symbol_name, (start_idx, end_idx) in self.symbol_config.items():
            sym_logits = logits[..., start_idx:end_idx]  # (B, T, K)
            K = sym_logits.shape[-1]

            shift = torch.sum(sym_logits, dim=-1, keepdim=True) / K
            logits_shifted = sym_logits - shift
            log_sum_exp_shifted = torch.log(torch.sum(torch.exp(logits_shifted), dim=-1, keepdim=True))
            probs = torch.exp(logits_shifted - log_sum_exp_shifted)

            probs = torch.relu(probs)
            probs = 1.0 - torch.relu(1.0 - probs)
            symbol_tensors[symbol_name] = probs

        return symbol_tensors
