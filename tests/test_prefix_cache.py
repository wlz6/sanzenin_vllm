"""CPU correctness tests for the prefix-cache lifecycle."""
import hashlib
import random
from collections import Counter

import pytest

from engine.block_manager import BlockManager
from engine.sequence import Sequence

pytestmark = pytest.mark.cpu


def sequence(tokens, block_size=4):
    return Sequence(list(tokens), block_size)


def publish(manager, seq, target):
    """Simulate successful Forward; no GPU work is performed here."""
    old = seq.num_computed_tokens
    manager.allocate(seq, target)
    seq.num_computed_tokens = target
    manager.cache_computed_blocks(seq, old)


def snapshot(manager, seq):
    return (
        tuple(manager.free_block_ids),
        set(manager.used_block_ids),
        dict(manager.hash_to_block_id),
        [(b.ref_count, b.cache_key) for b in manager.blocks],
        tuple(seq.block_table),
        seq.num_computed_tokens,
    )


def check_invariants(manager, live):
    counts = Counter(b for s in live for b in s.block_table)
    free = list(manager.free_block_ids)
    assert len(free) == len(set(free))
    assert set(free) == {b.block_id for b in manager.blocks if b.ref_count == 0}
    assert manager.used_block_ids == set(counts)
    assert set(free).isdisjoint(counts)
    assert set(free) | set(counts) == set(range(manager.num_blocks))
    for b in manager.blocks:
        assert b.ref_count == counts[b.block_id]
    for key, bid in manager.hash_to_block_id.items():
        assert manager.blocks[bid].cache_key == key
    for s in live:
        h = b""
        for i in range(s.num_computed_tokens // manager.block_size):
            start = i * manager.block_size
            h = manager.compute_hash(s.token_ids[start:start + manager.block_size], h)
            assert manager.blocks[s.block_table[i]].cache_key == h


def test_chained_hash():
    m = BlockManager(4, 4)
    a = [1, 2, 3, 4]
    b = [5, 6, 7, 8]

    def raw(tokens):
        return b"".join(t.to_bytes(4, "little") for t in tokens)

    h = m.compute_hash(a)
    assert len(h) == 32
    assert h == hashlib.sha256(raw(a)).digest()
    assert m.compute_hash(b, h) == hashlib.sha256(h + raw(b)).digest()
    assert m.compute_hash(b, h) != m.compute_hash(b, m.compute_hash([9] * 4))


def test_publish_only_complete_blocks():
    m = BlockManager(4, 4)
    s = sequence(range(10))
    m.allocate(s)
    assert m.hash_to_block_id == {}
    publish(m, s, 3)
    assert m.hash_to_block_id == {}
    publish(m, s, 6)
    assert len(m.hash_to_block_id) == 1
    publish(m, s, 10)
    assert len(m.hash_to_block_id) == 2
    assert m.blocks[s.block_table[2]].cache_key is None
    before = snapshot(m, s)
    m.cache_computed_blocks(s, 10)
    assert snapshot(m, s) == before
    check_invariants(m, [s])


@pytest.mark.parametrize("tokens,expected", [
    ([0], []),
    (list(range(4)), []),
    (list(range(5)), [0]),
    (list(range(8)), [0]),
    (list(range(9)), [0, 1]),
    (list(range(12)), [0, 1]),
    (list(range(13)), [0, 1, 2]),
    ([99] * 4 + list(range(4, 12)), []),
    (list(range(4)) + [99] * 4 + list(range(8, 12)), [0]),
])
def test_lookup_is_read_only_and_leaves_query(tokens, expected):
    m = BlockManager(6, 4)
    a = sequence(range(12))
    publish(m, a, 12)
    b = sequence(tokens)
    before = snapshot(m, b)
    assert m.find_cached_blocks(b) == expected
    assert snapshot(m, b) == before


def test_active_hit_and_release():
    m = BlockManager(4, 4)
    a, b = sequence(range(8)), sequence(range(8))
    publish(m, a, 8)
    assert m.allocate_with_prefix(b, m.find_cached_blocks(b), 8)
    assert b.block_table == [0, 2] and b.num_computed_tokens == 4
    assert m.num_free_blocks == 1 and m.blocks[0].ref_count == 2
    check_invariants(m, [a, b])
    m.deallocate(a)
    assert m.blocks[0].ref_count == 1
    check_invariants(m, [b])
    m.deallocate(b)
    assert m.blocks[0].ref_count == 0
    assert m.find_cached_blocks(sequence(range(5))) == [0]
    check_invariants(m, [])


def test_idle_hits_are_pinned_before_new_allocation():
    m = BlockManager(3, 4)
    a = sequence(range(8))
    publish(m, a, 8)
    m.deallocate(a)
    b = sequence(range(9))
    hits = m.find_cached_blocks(b)
    assert hits == [0, 1]
    assert m.allocate_with_prefix(b, hits, 9)
    assert b.block_table == [0, 1, 2] and b.num_computed_tokens == 8
    assert m.num_free_blocks == 0
    assert m.get_slot_mapping(b, 8, 9) == [8]
    check_invariants(m, [b])


def test_mixed_active_and_idle_hits():
    m = BlockManager(4, 4)
    a = sequence(range(8))
    publish(m, a, 8)
    m.deallocate(a)
    b = sequence(range(5))
    assert m.allocate_with_prefix(b, m.find_cached_blocks(b), 5)
    c = sequence(range(9))
    hits = m.find_cached_blocks(c)
    assert hits == [0, 1]
    assert m.blocks[0].ref_count == 1 and m.blocks[1].ref_count == 0
    assert m.allocate_with_prefix(c, hits, 9)
    assert c.block_table == [0, 1, 3] and m.num_free_blocks == 0
    check_invariants(m, [b, c])


def test_insufficient_free_space_is_atomic():
    m = BlockManager(2, 4)
    a = sequence(range(8))
    publish(m, a, 8)
    m.deallocate(a)
    b = sequence(range(9))
    hits = m.find_cached_blocks(b)
    before = snapshot(m, b)
    assert hits == [0, 1]
    assert not m.allocate_with_prefix(b, hits, 9)
    assert snapshot(m, b) == before


def test_publish_after_reuse_and_incremental_allocation():
    m = BlockManager(6, 4)
    a = sequence(range(8))
    publish(m, a, 8)
    b = sequence([0, 1, 2, 3, 11, 12, 13, 14, 15])
    assert m.allocate_with_prefix(b, m.find_cached_blocks(b), 6)
    assert b.num_computed_tokens == 4
    publish(m, b, 6)
    assert m.blocks[b.block_table[1]].cache_key is None
    publish(m, b, 9)
    assert m.find_cached_blocks(sequence(b.token_ids)) == b.block_table[:2]
    check_invariants(m, [a, b])


def test_eviction_breaks_contiguous_lookup():
    m = BlockManager(2, 4)
    a = sequence(range(8))
    publish(m, a, 8)
    m.deallocate(a)
    h0, h1 = [b.cache_key for b in m.blocks]
    m.allocate(sequence([99] * 4))
    assert h0 not in m.hash_to_block_id
    assert h1 in m.hash_to_block_id
    assert m.find_cached_blocks(sequence(range(9))) == []


def test_duplicate_key_eviction_preserves_new_mapping():
    m = BlockManager(2, 4)
    a, b = sequence([1] * 4), sequence([1] * 4)
    publish(m, a, 4)
    publish(m, b, 4)
    key = m.blocks[0].cache_key
    assert m.hash_to_block_id[key] == 1
    m.deallocate(a)
    m.allocate(sequence([99] * 4))
    assert m.hash_to_block_id[key] == 1
    assert m.blocks[0].cache_key is None


@pytest.mark.parametrize("case", [
    "lookup_block_size", "publish_block_size", "negative_old",
    "old_exceeds_computed", "computed_exceeds_tokens", "computed_exceeds_space",
])
def test_invalid_state_rejected_without_publication(case):
    m = BlockManager(3, 4)
    s = sequence(range(5))
    m.allocate(s)
    s.num_computed_tokens = 4
    old = 0
    if case in ("lookup_block_size", "publish_block_size"):
        s = sequence(range(5), 2)
    elif case == "negative_old":
        old = -1
    elif case == "old_exceeds_computed":
        old = 5
    elif case == "computed_exceeds_tokens":
        s.num_computed_tokens = 8
    elif case == "computed_exceeds_space":
        s = sequence(range(12))
        s.num_computed_tokens = 4
    before = snapshot(m, s)
    with pytest.raises(AssertionError):
        if case == "lookup_block_size":
            m.find_cached_blocks(s)
        else:
            m.cache_computed_blocks(s, old)
    assert snapshot(m, s) == before


def test_randomized_prefix_lifecycle():
    rng = random.Random(2026)
    m = BlockManager(12, 4)
    live = []
    for _ in range(1000):
        if live and rng.random() < 0.4:
            m.deallocate(live.pop(rng.randrange(len(live))))
        else:
            tokens = [1, 2, 3, 4]
            tokens += rng.choice([[5, 6, 7, 8], [9, 10, 11, 12]])
            tokens += [rng.randrange(4) for _ in range(rng.randrange(1, 9))]
            s = sequence(tokens)
            hits = m.find_cached_blocks(s)
            before = snapshot(m, s)
            if m.allocate_with_prefix(s, hits, s.num_tokens):
                old = s.num_computed_tokens
                s.num_computed_tokens = s.num_tokens
                m.cache_computed_blocks(s, old)
                live.append(s)
            else:
                assert snapshot(m, s) == before
        check_invariants(m, live)
