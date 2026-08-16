from __future__ import annotations
from typing import Any

import torch
import torch.nn.functional as F

from base import BaseOP

class RMSNorm(BaseOP):
    def __init__(self,size:int,eps:float=1e-6) -> None:
        super().__init__()
        self.weight=torch.empty([size])
        self.eps=eps

    def forward(self,x:torch.Tensor)->torch.Tensor:
        tmp=x.pow(2).mean(dim=-1)
        return x/torch.rsqrt(tmp+self.eps)*self.weight
    