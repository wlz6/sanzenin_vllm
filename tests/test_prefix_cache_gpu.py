"""End-to-end Prefix Cache reuse against uncached Qwen3 on a real GPU."""
import pytest
import torch

from engine.block_manager import BlockManager
from engine.sequence import Sequence
from layers.kv_cache import KVCache
from tests.test_qwen3_model import make
from utils.context import Context

pytestmark = pytest.mark.cuda


def run_segment(model, manager, cache, seq, end, *, prefill=True):
    """Run real model Forward with the block table and slots from BlockManager."""
    start = seq.num_computed_tokens
    assert start < end <= seq.num_tokens
    manager.allocate(seq, end)
    device = cache.cache.device

    def it(values):
        return torch.tensor(values, dtype=torch.int32, device=device)

    context = Context()
    context.is_prefill = prefill
    context.block_tables = it([seq.block_table])
    context.slot_mapping = it(manager.get_slot_mapping(seq, start, end))
    context.context_lens = it([end])
    context.max_seqlen_k = end
    context.max_seqlen_q = end - start
    context.cu_seqlens_q = it([0, end - start])
    context.cu_seqlens_k = it([0, end])

    ids = torch.tensor(seq.token_ids[start:end], device=device, dtype=torch.long)
    positions = torch.arange(start, end, device=device)
    before = cache.cache.clone()
    hidden = model(ids, positions, kv_cache=cache, context=context)
    logits = model.compute_logits(hidden)
    torch.cuda.synchronize()

    # Verify every slot not targeted by this Forward is unchanged, at all layers.
    mask = torch.ones(manager.num_blocks * manager.block_size,
                      device=device, dtype=torch.bool)
    mask[context.slot_mapping.long()] = False
    old = before.flatten(2, 3)
    new = cache.cache.flatten(2, 3)
    assert torch.equal(new[:, :, mask], old[:, :, mask])
    for layer in range(cache.cache.shape[1]):
        assert not torch.equal(new[:, layer, ~mask], old[:, layer, ~mask])

    seq.num_computed_tokens = end
    manager.cache_computed_blocks(seq, start)
    return hidden, logits


def logical_kv(cache, seq):
    """Gather the actual GPU K/V in logical token order, ignoring unused slots."""
    device = cache.cache.device
    positions = torch.arange(seq.num_computed_tokens, device=device)
    table = torch.tensor(seq.block_table, device=device)
    pages = table[positions // seq.block_size]
    offsets = positions % seq.block_size
    return cache.cache[:, :, pages, offsets]


@pytest.mark.parametrize("idle", [False, True], ids=["active", "idle"])
@pytest.mark.parametrize("aligned", [False, True], ids=["unaligned", "aligned"])
@torch.inference_mode()
def test_gpu_prefix_reuse_matches_uncached(rng, cuda_dtype, idle, aligned):
    dev = torch.device("cuda:0")
    bs, pages, d = 16, 10, 64
    model = make(dev, cuda_dtype, rng, True, d)
    shared = torch.randint(129, (32,), generator=rng).tolist()
    if aligned:
        source_tokens = target_tokens = shared
        expected_hits = 1  # Keep the last full block for logits.
    else:
        source_tokens = shared + [11, 12, 13]
        target_tokens = shared + [21, 22, 23, 24, 25, 26, 27]
        expected_hits = 2

    def make_cache():
        c = KVCache(3, pages, bs, 2, d, cuda_dtype, dev)
        c.cache.zero_()
        return c

    manager = BlockManager(pages, bs)
    cache = make_cache()
    source = Sequence(source_tokens, bs)
    # First publish one full block and one partial block, then finish the prompt.
    run_segment(model, manager, cache, source, 19)
    assert len(manager.hash_to_block_id) == 1
    run_segment(model, manager, cache, source, source.num_tokens)
    original_pages = source.block_table.copy()
    if idle:
        manager.deallocate(source)

    target = Sequence(target_tokens, bs)
    hits = manager.find_cached_blocks(target)
    assert hits == original_pages[:expected_hits]
    assert [manager.blocks[b].ref_count for b in hits] == [0 if idle else 1] * expected_hits

    cached_count = expected_hits * bs
    split = cached_count + 3
    assert manager.allocate_with_prefix(target, hits, split)
    assert target.num_computed_tokens == cached_count
    assert target.block_table[:expected_hits] == hits
    assert target.block_table[expected_hits] not in original_pages
    assert [manager.blocks[b].ref_count for b in hits] == [1 if idle else 2] * expected_hits
    shared_before = cache.cache[:, :, hits].clone()

    # Uncached baseline: same weights, separate empty KV pool, full prompt Forward.
    baseline_manager = BlockManager(pages, bs)
    baseline_cache = make_cache()
    baseline = Sequence(target_tokens, bs)
    ref_h, ref_z = run_segment(model, baseline_manager, baseline_cache,
                               baseline, baseline.num_tokens)

    h1, z1 = run_segment(model, manager, cache, target, split)
    h2, z2 = run_segment(model, manager, cache, target, target.num_tokens)
    h = torch.cat([h1, h2])
    z = torch.cat([z1, z2])
    assert h.shape[0] == target.num_tokens - cached_count
    atol, rtol = (0.012, 0.025) if cuda_dtype == torch.float16 else (0.09, 0.08)
    torch.testing.assert_close(h, ref_h[cached_count:], atol=atol, rtol=rtol)
    torch.testing.assert_close(z, ref_z[cached_count:], atol=atol, rtol=rtol)
    torch.testing.assert_close(logical_kv(cache, target),
                               logical_kv(baseline_cache, baseline),
                               atol=atol, rtol=rtol)
    assert torch.equal(cache.cache[:, :, hits], shared_before)
    dense_ids = torch.tensor(target_tokens, device=dev)
    dense_h = model(dense_ids, torch.arange(len(target_tokens), device=dev))
    dense_z = model.compute_logits(dense_h)
    torch.testing.assert_close(z[-1], dense_z[-1], atol=atol, rtol=rtol)
    print(f"{cuda_dtype} idle={idle} aligned={aligned} hit_tokens={cached_count} "
          f"prefill_hidden_max={(h.float()-ref_h[cached_count:].float()).abs().max().item():.8f} "
          f"prefill_logits_max={(z.float()-ref_z[cached_count:].float()).abs().max().item():.8f}")

    # Release the other owner while target still needs the shared pages.
    if not idle:
        manager.deallocate(source)
    assert all(manager.blocks[b].ref_count == 1 for b in hits)

    # Force the same next token, exercising real paged Decode after cache reuse.
    for s in (target, baseline):
        s.append_tokens(42)
    dh, dz = run_segment(model, manager, cache, target, target.num_tokens, prefill=False)
    rh, rz = run_segment(model, baseline_manager, baseline_cache,
                         baseline, baseline.num_tokens, prefill=False)
    torch.testing.assert_close(dh, rh, atol=atol, rtol=rtol)
    torch.testing.assert_close(dz, rz, atol=atol, rtol=rtol)
    torch.testing.assert_close(logical_kv(cache, target),
                               logical_kv(baseline_cache, baseline),
                               atol=atol, rtol=rtol)
    assert torch.equal(cache.cache[:, :, hits], shared_before)
    print(f"decode_logits_max={(dz.float()-rz.float()).abs().max().item():.8f}")
    manager.deallocate(target)
    assert manager.num_free_blocks == pages
    assert all(b.ref_count == 0 for b in manager.blocks)
    # A later request can now reuse all complete blocks of the extended sequence.
    assert manager.find_cached_blocks(Sequence(target.token_ids, bs))
