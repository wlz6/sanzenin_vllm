import pytest
import torch

from tests.reference import assert_fp32_close, causal_gqa_reference
from utils.context import Context

pytestmark = pytest.mark.cuda


def test_backend_reuses_cached_prefix_through_chunked_prefill_and_decode(cuda_dtype, rng):
    from layers.attention_backend import TritonAttentionBackend
    from layers.kv_cache import KVCache

    device = torch.device("cuda:0")
    cache = KVCache(2, 8, 16, 2, 64, cuda_dtype, device)
    cache.cache.zero_()
    backend = TritonAttentionBackend()
    # 写入第三页再跳到第一页，最后一个 token 落到第七页。
    blocks = torch.tensor([[3, 1, 7]], dtype=torch.int32, device=device)
    positions = torch.arange(33, device=device)
    slots = blocks[0, positions // 16] * 16 + positions % 16
    q = torch.randn((33, 4, 64), generator=rng).to(device, cuda_dtype)
    interleaved = torch.randn((33, 2, 128), generator=rng).to(device, cuda_dtype)
    k, v = interleaved[..., ::2], interleaved[..., 1::2]

    for start, end, is_prefill in [(0, 13, True), (13, 32, True), (32, 33, False)]:
        context = Context()
        context.is_prefill = is_prefill
        context.block_tables = blocks
        context.slot_mapping = slots[start:end]
        context.max_seqlen_k = end
        if is_prefill:
            context.max_seqlen_q = end - start
            context.cu_seqlens_q = torch.tensor([0, end - start], dtype=torch.int32, device=device)
            context.cu_seqlens_k = torch.tensor([0, end], dtype=torch.int32, device=device)
        else:
            context.context_lens = torch.tensor([end], dtype=torch.int32, device=device)

        out = backend.forward(q[start:end], k[start:end], v[start:end], cache, 1, context)
        assert out.dtype == cuda_dtype
        assert_fp32_close(out, causal_gqa_reference(q[start:end], k[:end], v[:end]))
        pages, offsets = slots[:end] // 16, slots[:end] % 16
        torch.testing.assert_close(cache.get_k_cache(1)[pages, offsets], k[:end], rtol=0, atol=0)
        torch.testing.assert_close(cache.get_v_cache(1)[pages, offsets], v[:end], rtol=0, atol=0)

    assert torch.count_nonzero(cache.cache[:, 0]).item() == 0
