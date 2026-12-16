import importlib
import random
import pytest

from engine.sequence import Sequence, SamplingParams, SequenceStatus

# Accept the current filename for behavioral tests; test the public API separately.
try:
    from engine.block_manager import BlockManager
except ModuleNotFoundError as exc:
    if exc.name != "engine.block_manager":
        raise
    from engine.BlockManager import BlockManager

pytestmark = pytest.mark.cpu


def release(manager, seq):
    method = getattr(manager, "deallocate", None)
    if method is None:
        method = manager.dealloate
    method(seq)


def check_pool(manager, seqs):
    free = list(manager.free_block_ids)
    used = manager.used_block_ids
    owned = [b for s in seqs for b in s.block_table]
    assert len(free) == len(set(free))
    assert len(owned) == len(set(owned))
    assert set(owned) == used
    assert set(free).isdisjoint(used)
    assert set(free) | used == set(range(manager.num_blocks))
    assert manager.num_free_blocks == len(free)


def test_sequence():
    tokens = [1, 2, 3, 4]
    params = SamplingParams(temperature=0.5, top_k=2, top_p=0.8)
    s = Sequence(tokens, 4, params)
    assert s.status == SequenceStatus.WAITING
    assert s.num_prompt_tokens == s.num_tokens == 4
    assert s.num_computed_tokens == 0
    assert s.block_table == []
    assert s.num_blocks == 1
    assert s.sampling_params == params
    assert s.sampling_params is not params
    params.temperature = 0.9
    assert s.sampling_params.temperature == 0.5
    s.append_tokens(9)
    assert tokens == [1, 2, 3, 4]
    assert s.token_ids == [1, 2, 3, 4, 9]
    assert s.last_token == 9 and s.num_tokens == 5
    assert s.num_prompt_tokens == 4 and s.num_computed_tokens == 0
    assert s.num_blocks == 2
    assert s.seq_id != Sequence([1], 4).seq_id


def test_initial_allocate():
    m = BlockManager(8, 4)
    a, b = Sequence(list(range(10)), 4), Sequence(list(range(6)), 4)
    check_pool(m, [a, b])
    assert m.can_allocate(a)
    m.allocate(a)
    assert a.block_table == [0, 1, 2]
    m.allocate(b)
    assert b.block_table == [3, 4]
    assert m.num_free_blocks == 3
    check_pool(m, [a, b])


def test_chunked_allocate():
    m = BlockManager(4, 4)
    s = Sequence(list(range(10)), 4)
    for target, blocks in [(0,0),(3,1),(4,1),(8,2),(10,3)]:
        assert m.can_allocate(s, target)
        m.allocate(s, target)
        assert len(s.block_table) == blocks
        assert s.num_computed_tokens == 0
        check_pool(m, [s])


def test_decode_append():
    m = BlockManager(3, 4)
    s = Sequence([1,2,3], 4)
    m.allocate(s)
    s.num_computed_tokens = 3
    s.append_tokens(4)
    m.allocate(s)
    assert s.block_table == [0]
    s.num_computed_tokens = 4
    s.append_tokens(5)
    m.allocate(s)
    assert s.block_table == [0,1]
    assert s.num_computed_tokens == 4
    check_pool(m,[s])


def test_insufficient_capacity_atomic():
    m = BlockManager(2,4)
    a,b = Sequence([1],4), Sequence(list(range(9)),4)
    m.allocate(a)
    before = list(m.free_block_ids)
    assert not m.can_allocate(b)
    with pytest.raises(RuntimeError):
        m.allocate(b)
    assert list(m.free_block_ids) == before
    assert b.block_table == []
    check_pool(m,[a,b])


def test_deallocate_reuse():
    m = BlockManager(4,4)
    a,b = Sequence(list(range(6)),4), Sequence([1],4)
    m.allocate(a)
    m.allocate(b)
    a.num_computed_tokens = 6
    release(m,a)
    assert a.block_table == [] and a.num_computed_tokens == 0
    assert a.num_tokens == 6 and a.token_ids == list(range(6))
    assert b.block_table == [2]
    c = Sequence(list(range(9)),4)
    m.allocate(c)
    assert c.block_table == [3,0,1]
    release(m,a)
    check_pool(m,[a,b,c])


def test_invalid_target():
    m = BlockManager(4,4)
    s = Sequence([1,2,3],4)
    for target in [-1,4]:
        with pytest.raises(AssertionError):
            m.allocate(s,target)
    with pytest.raises(AssertionError):
        m.allocate(Sequence([1],8))
    check_pool(m,[s])


def test_random_lifecycle():
    rng = random.Random(2026)
    m = BlockManager(12,4)
    seqs = [Sequence(list(range(rng.randint(1,12))),4) for _ in range(6)]
    for _ in range(500):
        s = rng.choice(seqs)
        if rng.random() < .25:
            release(m,s)
        else:
            if rng.random() < .5:
                s.append_tokens(123)
            target = rng.randint(0,s.num_tokens)
            if m.can_allocate(s,target):
                m.allocate(s,target)
                assert len(s.block_table)*4 >= target
            else:
                with pytest.raises(RuntimeError):
                    m.allocate(s,target)
        check_pool(m,seqs)


def test_module_name():
    assert importlib.import_module("engine.block_manager").BlockManager is BlockManager


def test_deallocate_api():
    assert callable(getattr(BlockManager,"deallocate",None))


def test_slot_mapping():
    m = BlockManager(8,4)
    s = Sequence(list(range(10)),4)
    m.allocate(s)
    assert m.get_slot_mapping(s,3,10) == list(range(3,10))
    # Force a noncontiguous page table through ordinary allocation/recycling.
    a,b,c = Sequence([1],4), Sequence([2],4), Sequence(list(range(6)),4)
    m.allocate(a)
    m.allocate(b)
    release(m,a)
    m.allocate(c)
    c.append_tokens(10)
    c.append_tokens(11)
    c.append_tokens(12)
    m.allocate(c)
    assert c.block_table == [5,6,7]
    assert m.get_slot_mapping(c,3,9) == [23,24,25,26,27,28]
    release(m,s)
    d = Sequence(list(range(10)),4)
    m.allocate(d)
    assert d.block_table == [3,0,1]
    assert m.get_slot_mapping(d,2,10) == [14,15,0,1,2,3,4,5]


def check_ref_pool(manager, seqs):
    from collections import Counter
    counts = Counter(b for s in seqs for b in s.block_table)
    free = list(manager.free_block_ids)
    assert len(free) == len(set(free))
    assert set(free) == {b.block_id for b in manager.blocks if b.ref_count == 0}
    assert manager.used_block_ids == set(counts)
    assert set(free).isdisjoint(manager.used_block_ids)
    assert set(free) | manager.used_block_ids == set(range(manager.num_blocks))
    for i,b in enumerate(manager.blocks):
        assert b.block_id == i
        assert b.ref_count == counts[i]
    for key,bid in manager.hash_to_block_id.items():
        assert manager.blocks[bid].cache_key == key


def test_ref_count_shared_lifecycle():
    m = BlockManager(4,4)
    a,b = Sequence([1,2,3,4],4), Sequence([1,2,3,4],4)
    m.allocate(a)
    bid = a.block_table[0]
    # Simulate a successfully computed full block; publishing is not implemented yet.
    m.blocks[bid].cache_key = b"shared"
    m.hash_to_block_id[b"shared"] = bid
    a.num_computed_tokens = 4
    m._acquire_block(bid)
    b.block_table.append(bid)
    b.num_computed_tokens = 4
    assert m.blocks[bid].ref_count == 2
    assert m.num_free_blocks == 3
    check_ref_pool(m,[a,b])
    m.deallocate(a)
    assert m.blocks[bid].ref_count == 1
    assert bid not in m.free_block_ids
    assert m.hash_to_block_id[b"shared"] == bid
    check_ref_pool(m,[a,b])
    m.deallocate(b)
    assert m.blocks[bid].ref_count == 0
    assert bid in m.free_block_ids
    assert m.hash_to_block_id[b"shared"] == bid
    assert m.blocks[bid].cache_key == b"shared"
    check_ref_pool(m,[a,b])
    m._acquire_block(bid)
    a.block_table.append(bid)
    assert m.blocks[bid].ref_count == 1
    assert bid not in m.free_block_ids
    check_ref_pool(m,[a,b])


def test_evict_old_cache():
    m = BlockManager(1,4)
    a,b = Sequence([1,2,3,4],4), Sequence([5,6,7,8],4)
    m.allocate(a)
    m.blocks[0].cache_key = b"old"
    m.hash_to_block_id[b"old"] = 0
    m.deallocate(a)
    assert m.hash_to_block_id[b"old"] == 0
    m.allocate(b)
    assert b.block_table == [0]
    assert m.blocks[0].cache_key is None
    assert b"old" not in m.hash_to_block_id
    check_ref_pool(m,[a,b])


def test_evict_duplicate_key_preserves_canonical():
    m = BlockManager(2,4)
    a,b,c = [Sequence([1,2,3,4],4) for _ in range(3)]
    m.allocate(a)
    m.allocate(b)
    m.blocks[0].cache_key = m.blocks[1].cache_key = b"same"
    m.hash_to_block_id[b"same"] = 1
    m.deallocate(a)
    m.allocate(c)
    assert c.block_table == [0]
    assert m.blocks[0].cache_key is None
    assert m.hash_to_block_id[b"same"] == 1
    check_ref_pool(m,[a,b,c])


def test_release_unowned_rejected():
    m = BlockManager(1,4)
    with pytest.raises(AssertionError):
        m._release_block(0)
    check_ref_pool(m,[])


def test_slot_mapping_invalid_bounds():
    m = BlockManager(4,4)
    s = Sequence(list(range(6)),4)
    m.allocate(s)
    for start,end in [(-1,1),(4,2),(6,8),(0,9)]:
        with pytest.raises(AssertionError):
            m.get_slot_mapping(s,start,end)
    assert m.get_slot_mapping(s,6,6) == []
