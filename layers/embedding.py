from __future__ import annotations

from math import inf

import torch
import torch.nn.functional as F

from layers.base import BaseOP
from utils.distributed import (
    get_tp_rank,
    get_tp_size,
    tp_all_reduce,
)


class VocabEmbedding(BaseOP):
    def __init__(self, vocab_size: int, hidden_size: int) -> None:
        super().__init__()
        self.weight = torch.empty(vocab_size, hidden_size)

    def forward(self, input_ids) -> torch.Tensor:
        return F.embedding(input=input_ids, weight=self.weight)


class LMHead(BaseOP):
    def __init__(
        self, vocab_size: int, hidden_size: int, *, weight: torch.Tensor | None = None
    ) -> None:
        super().__init__()
        if weight is not None and weight.shape != (vocab_size, hidden_size):
            raise ValueError("Tied embedding shape mismatch")
        self.weight = torch.empty(vocab_size, hidden_size) if weight is None else weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight)


class VocabParallelEmbedding(VocabEmbedding):
    def __init__(self, vocab_size: int, hidden_size: int) -> None:
        self._tp_rank = get_tp_rank()
        self._tp_size = get_tp_size()
        self._org_vocab_size = vocab_size
        self._padded_vocab_size = (
            (vocab_size + self._tp_size - 1) // self._tp_size
        ) * self._tp_size
        self._local_vocab_size = self._padded_vocab_size // self._tp_size
        self._vocab_start_index = self._tp_rank * self._local_vocab_size
        self._vocab_end_index = self._vocab_start_index + self._local_vocab_size
        super().__init__(self._local_vocab_size, hidden_size)
        self.register_weight_loader("weight", self._local_vocab_parallel_weight)

    def _local_vocab_parallel_weight(
        self, name: str, param: torch.Tensor, loaded_weight: torch.Tensor
    ):

        real_end_index = min(self._org_vocab_size, self._vocab_end_index)
        real_size = max(0, real_end_index - self._vocab_start_index)
        param[: self._local_vocab_size].zero_()
        if real_size == 0:
            return
        weight = loaded_weight.narrow(0, self._vocab_start_index, real_size)
        param[:real_size].copy_(weight)

    def forward(self, input_ids) -> torch.Tensor:
        mask: torch.Tensor = (
            (input_ids >= self._vocab_start_index)
            & (input_ids < self._vocab_end_index)
            & (input_ids < self._org_vocab_size)
        )
        input_ids = mask * (input_ids - self._local_vocab_size * self._tp_rank)
        output = F.embedding(input_ids, self.weight)
        output = output.masked_fill(~mask.unsqueeze(-1), 0)
        tp_all_reduce(output)
        return output


class ParallelLMHead(LMHead):
    def __init__(
        self, vocab_size: int, hidden_size: int, *, weight: torch.Tensor | None = None
    ) -> None:
        self._tp_rank = get_tp_rank()
        self._tp_size = get_tp_size()
        self._org_vocab_size = vocab_size
        self._padded_vocab_size = (
            (vocab_size + self._tp_size - 1) // self._tp_size
        ) * self._tp_size
        self._local_vocab_size = self._padded_vocab_size // self._tp_size
        self._vocab_start_index = self._tp_rank * self._local_vocab_size
        self._vocab_end_index = self._vocab_start_index + self._local_vocab_size
        super().__init__(self._local_vocab_size, hidden_size, weight=weight)
        self.register_weight_loader("weight", self._local_lmhead_parallel_weight)

    def _local_lmhead_parallel_weight(
        self, name: str, param: torch.Tensor, loaded_weight: torch.Tensor
    ):

        real_end_index = min(self._org_vocab_size, self._vocab_end_index)
        real_size = max(0, real_end_index - self._vocab_start_index)
        param[: self._local_vocab_size].zero_()
        if real_size == 0:
            return
        weight = loaded_weight.narrow(0, self._vocab_start_index, real_size)
        param[:real_size].copy_(weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = F.linear(x, self.weight)
        local_real_vocab_size = max(
            0,
            min(self._vocab_end_index, self._org_vocab_size) - self._vocab_start_index,
        )
        logits[..., local_real_vocab_size:] = -inf
        return logits
