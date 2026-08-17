from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from base import BaseOP


def get_tp_rank() -> int:
    return dist.get_rank() if dist.is_initialized() else 0


def get_tp_size() -> int:
    return dist.get_world_size() if dist.is_initialized() else 1


class Linear(BaseOP):
    def __init__(self, input_dim: int, output_size: int, bias: bool = False) -> None:
        super().__init__()
        self.weight = torch.empty([output_size, input_dim])
        self.bias = torch.empty([output_size]) if bias else None

    def forward(self, x: torch.Tensor) -> Any:
        return F.linear(x, self.weight, self.bias)


# 实际上切分的行
class ColumnParallelLinear(Linear):
    def __init__(self, input_dim: int, output_size: int, bias: bool = False) -> None:
        self._tp_rank = get_tp_rank()
        self._tp_size = get_tp_size()

        local_output_size = output_size // self._tp_size
        super().__init__(input_dim=input_dim, output_size=local_output_size, bias=bias)
        self.register_tensor_parallel_weight(
            "weight", shard_dim=0, rank=self._tp_rank, world_size=self._tp_size
        )

        if bias:
            self.register_tensor_parallel_weight(
                "bias",
                shard_dim=0,
                rank=self._tp_rank,
                world_size=self._tp_size,
            )


class RowParallelLinear(Linear):
    def __init__(self, input_dim: int, output_size: int, bias: bool = False) -> None:
        self._tp_rank = get_tp_rank()
        self._tp_size = get_tp_size()

        local_input_size = input_dim // self._tp_size

        super().__init__(input_dim=local_input_size, output_size=output_size, bias=bias)

        self.register_tensor_parallel_weight(
            "weight", shard_dim=1, rank=self._tp_rank, world_size=self._tp_size
        )

    def forward(self, x: torch.Tensor) -> Any:
        output = F.linear(x, self.weight, bias=None)

        if self._tp_size > 1:
            dist.all_reduce(output)

        if self.bias is not None:
            output = output + self.bias

        return output


class MergedColumnParallelLinear(Linear):
    def __init__(
        self, input_dim: int, output_sizes: list[int], bias: bool = False
    ) -> None:
        self._tp_rank = get_tp_rank()
        self._tp_size = get_tp_size()
        self._output_sizes = list(output_sizes)
        local_total_output_size = 0
        self._local_output_sizes = []
        for output_size in output_sizes:
            if output_size % self._tp_size != 0:
                raise ValueError(
                    f"output_size ({output_size}) must be divisible by tp_size ({self._tp_size})"
                )
            self._local_output_sizes.append(output_size // self._tp_size)
            local_total_output_size += output_size // self._tp_size

        super().__init__(input_dim, local_total_output_size, bias)
        self.register_weight_loader("weight", self._load_merged_column_weight)
        if bias:
            self.register_weight_loader("bias", self._load_merged_column_weight)

    def _load_merged_column_weight(
        self,
        name: str,
        param: torch.Tensor,
        loaded_weight: torch.Tensor,
    ) -> None:
        full_segments = torch.split(loaded_weight, self._output_sizes, dim=0)
        local_segments = []
        for local_output_size, full_segment in zip(
            self._local_output_sizes,
            full_segments,
            strict=True,
        ):
            start = self._tp_rank * local_output_size
            local_segments.append(full_segment.narrow(0, start, local_output_size))
        local_weight = torch.cat(local_segments, dim=0)
        if param.shape != local_weight.shape:
            raise RuntimeError(
                f"Shape mismatch for {name}: expected {param.shape}, got {local_weight.shape}"
            )
        param.copy_(local_weight)


class QKVColumnParallelLinear(MergedColumnParallelLinear):
    def __init__(
        self,
        input_dim: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        bias: bool = False,
    ) -> None:
        self._tp_size = get_tp_size()
        self._tp_rank = get_tp_rank()
        if num_heads % self._tp_size != 0:
            raise ValueError(
                f"num_heads ({num_heads}) must be divisible by tp_size ({self._tp_size})"
            )
        if num_kv_heads % self._tp_size != 0:
            raise ValueError(
                f"num_kv_heads ({num_kv_heads}) must be divisible by tp_size ({self._tp_size})"
            )
        self._num_heads = num_heads
        self._num_kv_heads = num_kv_heads
        self._head_dim = head_dim
        self._local_num_heads = num_heads // self._tp_size
        self._local_num_kv_heads = num_kv_heads // self._tp_size
        q_size = num_heads * head_dim
        k_size = num_kv_heads * head_dim
        v_size = num_kv_heads * head_dim
        super().__init__(
            input_dim=input_dim, output_sizes=[q_size, k_size, v_size], bias=bias
        )
