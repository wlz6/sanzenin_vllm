import pytest
import torch

from layers.kv_cache import KVCache

pytestmark = pytest.mark.cpu


def make_cache(**overrides):
    kwargs = dict(
        num_layers=2,
        num_blocks=4,
        block_size=4,
        num_kv_heads=2,
        head_dim=3,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    kwargs.update(overrides)
    return KVCache(**kwargs)


@pytest.mark.parametrize(
    "field", ["num_layers", "num_blocks", "block_size", "num_kv_heads", "head_dim"]
)
def test_constructor_rejects_nonpositive_dimensions(field):
    kwargs = dict(
        num_layers=2,
        num_blocks=4,
        block_size=4,
        num_kv_heads=2,
        head_dim=3,
    )
    kwargs[field] = 0
    with pytest.raises(ValueError, match="positive"):
        KVCache(dtype=torch.float32, device=torch.device("cpu"), **kwargs)


def test_store_rejects_invalid_layer_and_shapes():
    cache = make_cache()
    k = torch.zeros(2, 2, 3)
    v = torch.zeros(2, 2, 3)
    slots = torch.zeros(2, dtype=torch.long)

    with pytest.raises(IndexError, match="layer"):
        cache.store(-1, k, v, slots)
    with pytest.raises(IndexError, match="layer"):
        cache.store(2, k, v, slots)
    with pytest.raises(ValueError, match="shape"):
        cache.store(0, k.unsqueeze(0), v, slots)
    with pytest.raises(ValueError, match="shape"):
        cache.store(0, k, torch.zeros(3, 2, 3), slots)
    with pytest.raises(ValueError, match="shape"):
        cache.store(0, torch.zeros(2, 1, 3), torch.zeros(2, 1, 3), slots)
    with pytest.raises(ValueError, match="shape"):
        cache.store(0, torch.zeros(2, 2, 4), torch.zeros(2, 2, 4), slots)


def test_store_rejects_device_dtype_and_slot_mapping():
    cache = make_cache()
    k = torch.zeros(2, 2, 3)
    v = torch.zeros(2, 2, 3)
    slots = torch.zeros(2, dtype=torch.long)

    with pytest.raises(ValueError, match="dtype"):
        cache.store(0, k.double(), v.double(), slots)
    meta_k = torch.empty(2, 2, 3, device="meta")
    meta_v = torch.empty(2, 2, 3, device="meta")
    with pytest.raises(ValueError, match="device"):
        cache.store(0, meta_k, meta_v, slots)
    with pytest.raises(ValueError, match="slot"):
        cache.store(0, k, v, torch.zeros(2, dtype=torch.float32))
    with pytest.raises(ValueError, match="slot"):
        cache.store(0, k, v, torch.zeros(3, dtype=torch.long))
    with pytest.raises(ValueError, match="slot"):
        cache.store(0, k, v, torch.zeros((2, 1), dtype=torch.long))


def test_store_empty_tokens_is_noop():
    cache = make_cache()
    cache.cache.zero_()
    before = cache.cache.clone()
    k = torch.empty((0, 2, 3), dtype=torch.float32)
    v = torch.empty((0, 2, 3), dtype=torch.float32)
    slots = torch.empty((0,), dtype=torch.long)
    assert cache.store(0, k, v, slots) is None
    assert torch.equal(cache.cache, before)


def test_get_cache_views():
    cache = make_cache()
    cache.cache.zero_()
    assert cache.get_k_cache(0).shape == (4, 4, 2, 3)
    assert cache.get_v_cache(1).shape == (4, 4, 2, 3)
    cache.get_k_cache(0).fill_(1)
    assert torch.equal(
        cache.get_k_cache(0), torch.ones_like(cache.get_k_cache(0))
    )
