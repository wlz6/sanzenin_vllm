from __future__ import annotations

import torch

from layers.base import StateLessOP


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    q_embded = q * cos + rotate_half(q) * sin
    k_embded = k * cos + rotate_half(k) * sin
    return q_embded, k_embded


def _compute_default_rope_parameters(
    head_dim: int, rope_theta: float
) -> tuple[torch.Tensor, float]:
    inv_freq = 1.0 / (
        rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    )
    return inv_freq, 1.0


class RotaryEmbedding(StateLessOP):
    def __init__(
        self,
        head_dim: int,
        max_position_embeddings: int,  # 最大上下文长度
        base: float = 1000000.0,
    ) -> None:
        super().__init__()
        self.config = (head_dim, max_position_embeddings, base)
        inv_frq, self._attn_scaling = _compute_default_rope_parameters(head_dim, base)

        t = torch.arange(max_position_embeddings, dtype=torch.float32)
        freqs = torch.outer(t, inv_frq)

        emb = torch.cat((freqs, freqs), dim=-1)
        self._cos_cache = emb.cos() * self._attn_scaling
        self._sin_cache = emb.sin() * self._attn_scaling

    def set_device(self, device: torch.device) -> None:
        self._cos_cache = self._cos_cache.to(device)
        self._sin_cache = self._sin_cache.to(device)

    def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cos = self._cos_cache[position_ids]
        sin = self._sin_cache[position_ids]
        return cos.unsqueeze(1), sin.unsqueeze(1)  # 添加head_dim
