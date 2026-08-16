from __future__ import annotations
from turtle import forward
from typing import Any

import torch
import torch.nn.functional as F

from base import BaseOP

class VocabEmbedding(BaseOP):
    def __init__(self,vocab_size:int,hidden_size:int) -> None:
        super().__init__()
        self.weight=torch.empty(vocab_size,hidden_size)

    def forward(self,input_ids)->torch.Tensor:
        return F.embedding(input=input_ids,weight=self.weight)


class LMHead(BaseOP):
    def __init__(self, vocab_size: int, hidden_size: int) -> None:
        self.weight = torch.empty(vocab_size, hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight)

    