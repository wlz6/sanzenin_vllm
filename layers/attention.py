from __future__ import annotations

import torch
import torch.nn.functional as F

from layers.attention_backend import TritonAttentionBackend
from layers.base import BaseOP
from layers.kv_cache import KVCache
from layers.linear import QKVColumnParallelLinear, RowParallelLinear
from layers.norm import RMSNorm
from layers.rotary import RotaryEmbedding, apply_rotary_pos_emb
from utils.context import Context
from utils.distributed import get_tp_size


class Qwen3Attention(BaseOP):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        max_position_embeddings: int,
        *,
        head_dim: int | None = None,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 1_000_000.0,
        qkv_bias: bool = False,
        o_bias: bool = False,
        rotary_emb: RotaryEmbedding | None = None,
        layer_id: int = 0,
    ) -> None:
        super().__init__()

        self._tp_size = get_tp_size()
        if num_heads % self._tp_size != 0:
            raise ValueError(
                f"num_heads ({num_heads}) must be divisible by tp_size ({self._tp_size})"
            )
        if num_kv_heads % self._tp_size != 0:
            raise ValueError(
                f"num_kv_heads ({num_kv_heads}) must be divisible by tp_size ({self._tp_size})"
            )
        if head_dim is None:
            if hidden_size % num_heads != 0:
                raise ValueError(
                    f"hidden_size ({hidden_size}) must be divisible by num_heads ({num_heads})"
                )
            head_dim = hidden_size // num_heads

        self._head_dim = head_dim
        self._local_num_heads = num_heads // self._tp_size
        self._local_num_kv_heads = num_kv_heads // self._tp_size
        self._q_size = self._local_num_heads * self._head_dim
        self._kv_size = self._local_num_kv_heads * self._head_dim
        self._scale = head_dim**-0.5
        self.layer_id = layer_id
        self._backend = TritonAttentionBackend()

        self.qkv_proj = QKVColumnParallelLinear(
            input_dim=hidden_size,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=self._head_dim,
            bias=qkv_bias,
        )
        self.q_norm = RMSNorm(self._head_dim, eps=rms_norm_eps)
        self.k_norm = RMSNorm(self._head_dim, eps=rms_norm_eps)
        if rotary_emb is not None and (
            rotary_emb.config != (self._head_dim, max_position_embeddings, rope_theta)
            or rotary_emb._cos_cache.device != self.qkv_proj.weight.device
        ):
            raise ValueError("Shared RoPE configuration or device mismatch")
        self.rotary_emb = rotary_emb or RotaryEmbedding(
            head_dim=self._head_dim,
            max_position_embeddings=max_position_embeddings,
            base=rope_theta,
        )
        self.o_proj = RowParallelLinear(
            input_dim=num_heads * self._head_dim,
            output_size=hidden_size,
            bias=o_bias,
        )

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        *,
        kv_cache: KVCache | None = None,
        context: Context | None = None,
    ) -> torch.Tensor:
        # x: [total_tokens, hidden]  positions: [total_tokens]
        # 1. QKV 投影: 列并行, 本 rank 只算本地头, 无通信
        qkv = self.qkv_proj(x)  # [T, q_size + 2 * kv_size]

        # 2. 切分 + 变形到头视角
        q, k, v = qkv.split([self._q_size, self._kv_size, self._kv_size], dim=-1)
        q = q.view(-1, self._local_num_heads, self._head_dim)  # [T, H, D]
        k = k.view(-1, self._local_num_kv_heads, self._head_dim)  # [T, KV_H, D]
        v = v.view(-1, self._local_num_kv_heads, self._head_dim)

        # 3. Qwen3 特有: q/k 逐头 RMSNorm
        q = self.q_norm(q)
        k = self.k_norm(k)

        # 4. RoPE 只作用于 q/k
        cos, sin = self.rotary_emb(positions)  # [T, 1, D]
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        q = q.to(v.dtype)
        k = k.to(v.dtype)

        if kv_cache is None:
            assert (
                context is None
            )  # context记录 K/V 的写入位置、物理页映射、序列长度等信息
            # 5. GQA attention. 无 cache 时 q_len == k_len, is_causal 才合法
            # SDPA 的 3D 语义是 [num_heads, seq, dim], varlen 布局要先转置
            o = F.scaled_dot_product_attention(
                q.transpose(0, 1),  # [H, T, D]
                k.transpose(0, 1),  # [KV_H, T, D]
                v.transpose(0, 1),
                scale=self._scale,
                is_causal=True,
                enable_gqa=True,
            ).transpose(0, 1)  # 回到 [T, H, D]

        else:
            assert context is not None
            o = self._backend.forward(q, k, v, kv_cache, self.layer_id, context)

        o = o.reshape(-1, self._local_num_heads * self._head_dim)

        return self.o_proj(o)  # [T, hidden]
