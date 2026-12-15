import torch
from layers.activation import SiluAndMul
from layers.base import BaseOP
from layers.linear import MergedColumnParallelLinear, RowParallelLinear


class Qwen3MLP(BaseOP):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()

        self.gate_up_proj = MergedColumnParallelLinear(
            input_dim=hidden_size,
            output_sizes=[intermediate_size, intermediate_size],
            bias=False,
        )
        self.act_fn = SiluAndMul()
        self.down_proj = RowParallelLinear(
            input_dim=intermediate_size, output_size=hidden_size, bias=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up = self.gate_up_proj(x)

        x = self.act_fn(gate_up)

        x = self.down_proj(x)
        return x
