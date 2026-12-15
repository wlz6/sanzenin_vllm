import pytest
import torch

pytestmark = pytest.mark.cuda


@pytest.fixture
def cache(cuda_dtype):
    from layers.kv_cache import KVCache

    cache = KVCache(2, 8, 4, 2, 5, cuda_dtype, torch.device("cuda:0"))
    cache.cache.fill_(-7)
    return cache


@pytest.mark.parametrize("cuda_dtype", [
    pytest.param(torch.float32, id="fp32"),
    pytest.param(torch.float16, id="fp16"),
    pytest.param(torch.bfloat16, id="bf16"),
], indirect=True)
def test_store_physical_slots_and_isolate_layers(cache, cuda_dtype):
    # 每个 token 内部连续，token 之间保留合并 QKV 投影留下的间隔。
    qkv = torch.arange(120, device="cuda", dtype=cuda_dtype).reshape(4, 6, 5)
    k, v = qkv[:, 2:4], qkv[:, 4:6]
    assert not k.is_contiguous() and not v.is_contiguous()
    slots = torch.tensor([10, 11, 28, -1], device="cuda")
    expected = torch.full_like(cache.cache, -7)
    for token, (page, offset) in enumerate([(2, 2), (2, 3), (7, 0)]):
        expected[0, 0, page, offset] = k[token]
        expected[1, 0, page, offset] = v[token]

    first_k_view = cache.get_k_cache(0)
    cache.store(0, k, v, slots)
    torch.testing.assert_close(first_k_view, expected[0, 0], rtol=0, atol=0)
    torch.testing.assert_close(cache.get_v_cache(0), expected[1, 0], rtol=0, atol=0)

    expected[0, 1, 2, 2] = v[0]
    expected[1, 1, 2, 2] = k[0]
    cache.store(1, v[:1], k[:1], slots[:1])
    cache.store(1, k[:0], v[:0], slots[:0])
    torch.testing.assert_close(cache.cache, expected, rtol=0, atol=0)


def test_store_noncontiguous_head_dim(cache):
    packed = torch.arange(60, device="cuda", dtype=cache.cache.dtype).reshape(3, 2, 10)
    k, v = packed[..., ::2], packed[..., 1::2]
    slots = torch.tensor([0, 1, 2], device="cuda")
    cache.store(0, k, v, slots)
    torch.testing.assert_close(cache.get_k_cache(0)[0, :3], k, rtol=0, atol=0)
    torch.testing.assert_close(cache.get_v_cache(0)[0, :3], v, rtol=0, atol=0)


def test_store_strided_slot_mapping(cache):
    k = torch.arange(20, device="cuda", dtype=cache.cache.dtype).reshape(2, 2, 5)
    slots = torch.tensor([0, -1, 5, -1], device="cuda")[::2]
    cache.store(0, k, -k, slots)
    torch.testing.assert_close(cache.get_k_cache(0)[1, 1], k[1], rtol=0, atol=0)


def test_store_out_of_range_slots_are_masked(cache):
    k = torch.ones((4, 2, 5), device="cuda", dtype=cache.cache.dtype)
    slots = torch.tensor([-1, 32, 2**31, 31], device="cuda", dtype=torch.long)
    before = cache.cache.clone()
    cache.store(0, k, -k, slots)
    before[0, 0, 7, 3] = k[-1]
    before[1, 0, 7, 3] = -k[-1]
    torch.testing.assert_close(cache.cache, before, rtol=0, atol=0)
