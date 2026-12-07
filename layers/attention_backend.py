import torch

from kernels.paged_attention import paged_decode_attention, paged_prefill_attention
from layers.kv_cache import KVCache
from utils.context import Context


class TritonAttentionBackend:
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        kv_cache: KVCache,
        layer_id: int,
        context: Context,
    ) -> torch.Tensor:
        slot_mapping = context.slot_mapping
        block_tables = context.block_tables

        assert slot_mapping is not None
        assert block_tables is not None

        assert slot_mapping.numel() == q.shape[0]
        assert k.shape == v.shape
        assert q.shape[0] == k.shape[0]

        if k.stride(-1) != 1 or k.stride(-2) != k.shape[-1]:
            k = k.contiguous()

        if v.stride(-1) != 1 or v.stride(-2) != v.shape[-1]:
            v = v.contiguous()

        # attention计算只关注计算多少个Q k,v都是存储好并取出来
        kv_cache.store(layer_id, k, v, slot_mapping)

        k_cache = kv_cache.get_k_cache(layer_id)
        v_cache = kv_cache.get_v_cache(layer_id)

        if context.is_prefill:
            cu_seqlens_q = context.cu_seqlens_q
            cu_seqlens_k = context.cu_seqlens_k

            assert cu_seqlens_q is not None
            assert cu_seqlens_k is not None

            return paged_prefill_attention(
                q,
                k_cache,
                v_cache,
                cu_seqlens_q,
                cu_seqlens_k,
                block_tables,
                context.max_seqlen_q,
            )
        else:
            context_lens = context.context_lens

            assert context_lens is not None

            return paged_decode_attention(
                q, k_cache, v_cache, context_lens, block_tables, context.max_seqlen_k
            )
