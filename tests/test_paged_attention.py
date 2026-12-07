from itertools import accumulate

import pytest
import torch

from tests.reference import assert_fp32_close, causal_gqa_reference, pack_kv_pages

pytestmark = pytest.mark.cuda


@pytest.mark.parametrize(("q_lens", "kv_lens", "kv_heads", "head_dim", "page_size"), [
    ((33, 1, 15), (33, 1, 15), 2, 64, 16),
    ((17, 2), (17, 2), 4, 128, 32),
    ((35, 1), (72, 17), 1, 128, 16),
], ids=["gqa-page-and-tile-boundary", "mha", "chunked-mqa"])
def test_paged_prefill(cuda_dtype, rng, q_lens, kv_lens, kv_heads, head_dim, page_size):
    from kernels.paged_attention import paged_prefill_attention

    q = torch.randn((sum(q_lens), 4, head_dim * 2), generator=rng).to("cuda", cuda_dtype)[..., ::2]
    keys = [torch.randn((n, kv_heads, head_dim), generator=rng).to("cuda", cuda_dtype) for n in kv_lens]
    values = [torch.randn(k.shape, generator=rng).to("cuda", cuda_dtype) for k in keys]
    k_cache, v_cache, blocks = pack_kv_pages(keys, values, page_size)
    cu_q = torch.tensor(list(accumulate(q_lens, initial=0)), dtype=torch.int32, device="cuda")
    cu_k = torch.tensor(list(accumulate(kv_lens, initial=0)), dtype=torch.int32, device="cuda")

    out = paged_prefill_attention(q, k_cache, v_cache, cu_q, cu_k, blocks, max(q_lens))
    expected = torch.cat([
        causal_gqa_reference(qi, k, v)
        for qi, k, v in zip(q.split(q_lens), keys, values, strict=True)
    ])
    assert out.shape == q.shape and out.dtype == q.dtype
    assert_fp32_close(out, expected)


@pytest.mark.parametrize(("kv_lens", "head_dim"), [
    ((1, 32, 0), 64),
    ((1025, 512, 513, 1, 0), 128),
], ids=["one-split", "three-splits-with-empty-tails"])
def test_split_kv_decode(cuda_dtype, rng, kv_lens, head_dim):
    from kernels.paged_attention import paged_decode_attention

    q = torch.randn((len(kv_lens), 8, head_dim), generator=rng).to("cuda", cuda_dtype)[:, ::2]
    keys = [torch.randn((n, 2, head_dim), generator=rng).to("cuda", cuda_dtype) for n in kv_lens]
    values = [torch.randn(k.shape, generator=rng).to("cuda", cuda_dtype) for k in keys]
    k_cache, v_cache, blocks = pack_kv_pages(keys, values, 16)
    lengths = torch.tensor(kv_lens, dtype=torch.int32, device="cuda")

    out = paged_decode_attention(q, k_cache, v_cache, lengths, blocks, max(kv_lens))
    expected = torch.cat([
        causal_gqa_reference(qi[None], k, v) for qi, k, v in zip(q, keys, values, strict=True)
    ])
    assert out.shape == q.shape and out.dtype == q.dtype
    assert_fp32_close(out, expected)
    assert torch.count_nonzero(out[-1]).item() == 0


def test_empty_attention_batch(cuda_dtype):
    from kernels.paged_attention import paged_decode_attention, paged_prefill_attention

    q = torch.empty((0, 4, 64), device="cuda", dtype=cuda_dtype)
    k = torch.empty((1, 16, 2, 64), device="cuda", dtype=cuda_dtype)
    v = torch.empty_like(k)
    blocks = torch.empty((0, 0), device="cuda", dtype=torch.int32)
    lengths = torch.empty(0, device="cuda", dtype=torch.int32)
    cu = torch.zeros(1, device="cuda", dtype=torch.int32)
    torch.testing.assert_close(paged_prefill_attention(q, k, v, cu, cu, blocks, 0), q)
    torch.testing.assert_close(paged_decode_attention(q, k, v, lengths, blocks, 0), q)
