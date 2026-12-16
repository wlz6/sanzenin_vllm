import torch

from layers.attention import Qwen3Attention
from layers.base import BaseOP
from layers.kv_cache import KVCache
from layers.mlp import Qwen3MLP
from layers.norm import RMSNorm
from layers.rotary import RotaryEmbedding
from utils.context import Context


class Qwen3DecoderLayer(BaseOP):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_heads: int,
        num_kv_heads: int,
        max_position_embeddings: int,
        *,
        layer_id: int,
        head_dim: int | None = None,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 1_000_000.0,
        qkv_bias: bool = False,
        o_bias: bool = False,
        rotary_emb: RotaryEmbedding | None = None,
    ) -> None:
        super().__init__()
        self.self_attn = Qwen3Attention(
            hidden_size=hidden_size,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            max_position_embeddings=max_position_embeddings,
            head_dim=head_dim,
            rms_norm_eps=rms_norm_eps,
            rope_theta=rope_theta,
            qkv_bias=qkv_bias,
            o_bias=o_bias,
            rotary_emb=rotary_emb,
            layer_id=layer_id,
        )
        self.mlp = Qwen3MLP(
            hidden_size=hidden_size, intermediate_size=intermediate_size
        )
        self.input_layernorm = RMSNorm(size=hidden_size, eps=rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(size=hidden_size, eps=rms_norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        *,
        kv_cache: KVCache | None = None,
        context: Context | None = None,
    ) -> torch.Tensor:
        residual = x
        x = self.input_layernorm(x)  # 返回一个新的tensor
        x = self.self_attn(x, positions, kv_cache=kv_cache, context=context)
        x = residual + x
        residual = x
        x = self.post_attention_layernorm(x)
        x = self.mlp(x)
        x = residual + x
        return x
