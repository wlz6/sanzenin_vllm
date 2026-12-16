import subprocess
import sys

import pytest

from engine.block_manager import BlockManager
from engine.scheduler import Scheduler
from engine.sequence import SamplingParams, Sequence, SequenceStatus
from tests.test_llm_engine import make_engine
from tests.test_model_runner import FakeModel

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize(
    "field,value",
    [
        ("temperature", float("nan")),
        ("temperature", float("inf")),
        ("temperature", -1),
        ("temperature", True),
        ("temperature", "1"),
        ("temperature", 1e100),
        ("max_tokens", 0),
        ("max_tokens", 1.0),
        ("max_tokens", True),
        ("top_p", 0),
        ("top_p", float("nan")),
        ("top_p", 1.2),
        ("top_p", False),
        ("top_k", 0),
        ("top_k", -2),
        ("top_k", 2**63),
        ("top_k", 1.0),
        ("ignore_eos", 1),
    ],
)
def test_invalid_sampling_rejected_on_construction_and_submission(field, value):
    with pytest.raises((TypeError, ValueError)):
        SamplingParams(**{field: value})
    params = SamplingParams()
    setattr(params, field, value)
    engine = make_engine()
    with pytest.raises((TypeError, ValueError)):
        engine.generate([[1], [2]], params)
    assert engine.is_finished()


@pytest.mark.parametrize(
    "args", [(0, 8, 8), (1, False, 8), (1, 1, 1), (2, 4, 9), (1.0, 4, 8)]
)
def test_invalid_scheduler(args):
    with pytest.raises((ValueError, TypeError)):
        Scheduler(BlockManager(2, 4), *args, set())


def test_optimized_validation():
    subprocess.run(
        [
            sys.executable,
            "-O",
            "-c",
            """
from engine.block_manager import BlockManager
from engine.scheduler import Scheduler
from engine.sequence import Sequence, SamplingParams
for fn in (lambda: Sequence([], 4), lambda: Sequence([True], 4),
           lambda: SamplingParams(temperature=float('nan')),
           lambda: Scheduler(BlockManager(2, 4), 2, 0, 8, set())):
    try:
        fn()
    except (TypeError, ValueError):
        continue
    raise RuntimeError('missing validation')
""",
        ],
        check=True,
    )


def test_tuple_prompt_and_atomic_submission(monkeypatch):
    engine = make_engine()
    engine.model_runner.model = FakeModel()
    assert engine.generate([(1, 2)], SamplingParams(temperature=0, max_tokens=2)) == [
        [2, 2]
    ]
    original = engine.scheduler.add

    def fail_second(seq):
        if engine.scheduler.waiting:
            raise RuntimeError("submission")
        original(seq)

    monkeypatch.setattr(engine.scheduler, "add", fail_second)
    with pytest.raises(RuntimeError, match="submission"):
        engine.generate([[1], [2]])
    assert engine.is_finished()


def test_cancel_running_and_queued_preserves_committed_pages():
    engine = make_engine(max_num_seqs=1)
    engine.model_runner.model = FakeModel()
    first = engine.add_request([1, 2, 3, 4, 5])
    second = engine.add_request([2])
    requests = list(engine.scheduler.waiting)
    engine.step()
    assert engine.cancel_request(second)
    assert engine.cancel_request(first)
    assert not engine.cancel_request(first)
    assert all(seq.status is SequenceStatus.CANCELLED for seq in requests)
    assert engine.is_finished()
    assert engine.block_manager.num_free_blocks == 8
    assert len(engine.block_manager.find_cached_blocks(requests[0])) == 1


@pytest.mark.parametrize(
    "stage", ["forward", "sampler", "postprocess", "publish", "cuda"]
)
def test_failure_releases_every_request_and_rolls_back_prefix(monkeypatch, stage):
    engine = make_engine(max_num_seqs=2, max_num_batched_tokens=8)
    engine.model_runner.model = FakeModel()
    manager = engine.block_manager
    params = SamplingParams(temperature=0, max_tokens=1)
    prompts = [[1, 2, 3, 4], [1, 2, 3, 4], [5]]
    for prompt in prompts:
        engine.add_request(prompt, params)
    requests = list(engine.scheduler.waiting)

    def fail(*args, **kwargs):
        raise RuntimeError(
            "CUDA error: device-side assert" if stage == "cuda" else stage
        )

    with monkeypatch.context() as patch:
        if stage in ("forward", "cuda"):
            patch.setattr(FakeModel, "__call__", fail)
        elif stage == "sampler":
            patch.setattr(engine.model_runner, "sampler", fail)
        else:
            owner, name = (
                (engine.scheduler, "postprocess")
                if stage == "postprocess"
                else (manager, "cache_computed_blocks")
            )
            original = getattr(owner, name)

            def partial(*args, **kwargs):
                original(*args, **kwargs)
                fail()

            patch.setattr(owner, name, partial)
        with pytest.raises(
            RuntimeError, match="CUDA error" if stage == "cuda" else stage
        ):
            engine.step()
    assert engine.is_finished()
    assert [seq.token_ids for seq in requests] == prompts
    assert all(
        seq.status is SequenceStatus.FAILED and not seq.block_table for seq in requests
    )
    assert all(b.cache_key is None and b.ref_count == 0 for b in manager.blocks)
    assert not manager.hash_to_block_id and not manager.used_block_ids
    assert manager.num_free_blocks == manager.num_blocks
    if stage == "cuda":
        assert engine.failed
        with pytest.raises(RuntimeError, match="Rebuild"):
            engine.add_request([1])
    else:
        assert engine.generate([(1, 2, 3, 4, 5)], params) == [[5]]


def test_duplicate_prefix_survives_recycling_selected_page():
    manager = BlockManager(2, 4)
    first, second = (Sequence([1] * 4, 4) for _ in range(2))
    for seq in (first, second):
        manager.allocate(seq)
        seq.num_computed_tokens = 4
        manager.cache_computed_blocks(seq, 0)
    query = Sequence([1] * 5, 4)
    assert manager.find_cached_blocks(query) == [1]
    manager.deallocate(second)
    assert manager.find_cached_blocks(query) == [0]  # prefer in-use copy
    manager.deallocate(first)
    selected = manager.find_cached_blocks(query)[0]
    replacement = Sequence([2], 4)
    manager.allocate(replacement)
    assert replacement.block_table == [selected]
    assert manager.find_cached_blocks(query) == [1 - selected]
    manager.allocate(Sequence([3], 4))
    assert manager.find_cached_blocks(query) == []
    assert not manager._copies


def test_unpublished_page_is_never_shared():
    manager = BlockManager(3, 4)
    writer = Sequence([2] * 5, 4)
    reader = Sequence([2] * 5, 4)
    manager.allocate(writer, 4)
    assert not manager.allocate_with_prefix(reader, writer.block_table, 5)
    assert not reader.block_table
    assert manager.blocks[writer.block_table[0]].ref_count == 1
