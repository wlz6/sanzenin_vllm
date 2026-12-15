from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from layers.base import BaseOP


class RMSNorm(BaseOP):
    def __init__(self, size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = torch.empty([size])
        self._eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_type = x.dtype
        x = x.float()
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(variance + self._eps)
        return self.weight * x.to(input_type)
