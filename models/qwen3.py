from __future__ import annotations

import torch

from layers.base import BaseOP, OPList
from layers.decoder import Qwen3DecoderLayer
from layers.embedding import ParallelLMHead, VocabParallelEmbedding
from layers.kv_cache import KVCache
from layers.norm import RMSNorm
from layers.rotary import RotaryEmbedding
from utils.context import Context


class Qwen3Model(BaseOP):
    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        intermediate_size: int,
        num_hidden_layers: int,
        num_heads: int,
        num_kv_heads: int,
        max_position_embeddings: int,
        *,
        head_dim: int | None = None,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 1_000_000.0,
        qkv_bias: bool = False,
        o_bias: bool = False,
    ) -> None:
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(
            vocab_size=vocab_size, hidden_size=hidden_size
        )
        # RoPE tables are read-only and live exactly as long as this model.
        rotary_emb = RotaryEmbedding(
            head_dim if head_dim is not None else hidden_size // num_heads,
            max_position_embeddings,
            rope_theta,
        )
        self.layers = OPList(
            [
                Qwen3DecoderLayer(
                    hidden_size=hidden_size,
                    intermediate_size=intermediate_size,
                    num_heads=num_heads,
                    num_kv_heads=num_kv_heads,
                    max_position_embeddings=max_position_embeddings,
                    layer_id=i,
                    head_dim=head_dim,
                    rms_norm_eps=rms_norm_eps,
                    rope_theta=rope_theta,
                    qkv_bias=qkv_bias,
                    o_bias=o_bias,
                    rotary_emb=rotary_emb,
                )
                for i in range(num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(size=hidden_size, eps=rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        *,
        kv_cache: KVCache | None = None,
        context: Context | None = None,
    ) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x, positions, kv_cache=kv_cache, context=context)
        x = self.norm(x)
        return x


class Qwen3ForCausalLM(BaseOP):
    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        intermediate_size: int,
        num_hidden_layers: int,
        num_heads: int,
        num_kv_heads: int,
        max_position_embeddings: int,
        *,
        head_dim: int | None = None,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 1_000_000.0,
        qkv_bias: bool = False,
        o_bias: bool = False,
        tie_word_embeddings: bool = False,
    ) -> None:
        super().__init__()

        self.model = Qwen3Model(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_hidden_layers,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            max_position_embeddings=max_position_embeddings,
            head_dim=head_dim,
            rms_norm_eps=rms_norm_eps,
            rope_theta=rope_theta,
            qkv_bias=qkv_bias,
            o_bias=o_bias,
        )

        self.lm_head = ParallelLMHead(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            weight=self.model.embed_tokens.weight if tie_word_embeddings else None,
        )
        self._tie_word_embeddings = tie_word_embeddings

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        *,
        kv_cache: KVCache | None = None,
        context: Context | None = None,
    ) -> torch.Tensor:
        return self.model(
            input_ids,
            positions,
            kv_cache=kv_cache,
            context=context,
        )

    def compute_logits(
        self, hidden_states: torch.Tensor, token_indices: torch.Tensor | None = None
    ) -> torch.Tensor:
        if token_indices is not None:
            hidden_states = hidden_states[token_indices]
        return self.lm_head(hidden_states)
