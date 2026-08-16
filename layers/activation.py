from __future__ import annotations
from turtle import forward
from typing import Any

import torch
import torch.nn.functional as F

from base import BaseOP,StateLessOP

class SiluAndMul(StateLessOP):

    def __init__(self) -> None:
        super().__init__()

    def forward(self,x:torch.Tensor):
        gate,up=x.chunk(2,dim=-1)
        return F.silu(gate)*up

    