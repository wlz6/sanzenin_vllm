import pytest

from engine.block_manager import BlockManager
from engine.scheduler import ScheduleItem, ScheduleOutput, Scheduler
from engine.sequence import SamplingParams, Sequence, SequenceStatus

pytestmark = pytest.mark.cpu


def make_scheduler(
    *,
    num_blocks=8,
    block_size=4,
    max_num_seqs=2,
    max_num_batched_tokens=8,
    max_model_len=16,
    eos_token_ids=frozenset({999}),
):
    manager = BlockManager(num_blocks, block_size)
    scheduler = Scheduler(
        manager,
        max_num_seqs,
        max_num_batched_tokens,
        max_model_len,
        set(eos_token_ids),
    )
    return scheduler, manager


def add(scheduler, tokens, *, max_tokens=8, **params):
    seq = Sequence(
        list(tokens),
        scheduler.block_manager.block_size,
        SamplingParams(max_tokens=max_tokens, **params),
    )
    scheduler.add(seq)
    return seq


def test_add_rejects_invalid_requests():
    scheduler, _ = make_scheduler(max_model_len=8)
    with pytest.raises(ValueError, match="prompt is too long"):
        scheduler.add(Sequence(list(range(8)), 4))
    with pytest.raises(ValueError):
        scheduler.add(Sequence([1, 2], 2))

    seq = add(scheduler, [1, 2, 3])
    assert list(scheduler.waiting) == [seq]
    with pytest.raises(ValueError):
        scheduler.add(seq)


def test_chunked_prefill_and_decode_flow():
    scheduler, manager = make_scheduler(
        max_num_batched_tokens=5,
        max_model_len=12,
    )
    seq = add(scheduler, range(9), max_tokens=2)

    output = scheduler.schedule()
    item = output.items[0]
    assert (item.start, item.end) == (0, 5)
    assert not item.should_sample and not item.is_decode
    assert output.num_tokens == 5 and not output.is_decode_only
    assert len(seq.block_table) == 2
    assert scheduler.postprocess(output, {}) == []
    assert seq.num_computed_tokens == 5

    output = scheduler.schedule()
    item = output.items[0]
    assert (item.start, item.end) == (5, 9)
    assert item.should_sample and not item.is_decode
    assert scheduler.postprocess(output, {seq.seq_id: 7}) == []
    assert seq.num_tokens == 10 and seq.num_computed_tokens == 9
    assert seq.token_ids[-1] == 7

    output = scheduler.schedule()
    item = output.items[0]
    assert (item.start, item.end) == (9, 10)
    assert item.is_decode and output.is_decode_only
    finished = scheduler.postprocess(output, {seq.seq_id: 8})
    assert finished == [seq]
    assert seq.status == SequenceStatus.FINISHED
    assert seq.token_ids[9:] == [7, 8]
    assert manager.num_free_blocks == 8


def test_decode_items_are_scheduled_before_prefill():
    scheduler, _ = make_scheduler(
        max_num_seqs=2,
        max_num_batched_tokens=4,
        max_model_len=16,
    )
    decode_candidate = add(scheduler, [1, 2, 3], max_tokens=5)
    prefill_candidate = add(scheduler, [4, 5], max_tokens=5)

    output = scheduler.schedule()
    assert [item.seq for item in output.items] == [decode_candidate, prefill_candidate]
    assert output.items[0].should_sample and not output.items[0].is_decode
    assert (output.items[1].start, output.items[1].end) == (0, 1)
    assert not output.items[1].should_sample
    assert scheduler.postprocess(output, {decode_candidate.seq_id: 6}) == []

    output = scheduler.schedule()
    assert output.items[0].seq is decode_candidate
    assert output.items[0].is_decode
    assert [item.seq for item in output.items] == [decode_candidate, prefill_candidate]
    finished = scheduler.postprocess(
        output,
        {
            decode_candidate.seq_id: 7,
            prefill_candidate.seq_id: 8,
        },
    )
    assert finished == []


def test_waiting_schedule_reuses_cached_prefix():
    scheduler, manager = make_scheduler(
        max_num_batched_tokens=8,
        max_model_len=16,
    )
    first = add(scheduler, [1, 2, 3, 4, 5, 6, 7, 8], max_tokens=1)
    output = scheduler.schedule()
    assert (output.items[0].start, output.items[0].end) == (0, 8)
    assert scheduler.postprocess(output, {first.seq_id: 9}) == [first]

    cached = manager.find_cached_blocks(Sequence([1, 2, 3, 4, 5, 6, 7, 8, 10], 4))
    assert len(cached) == 2

    second = add(scheduler, [1, 2, 3, 4, 5, 6, 7, 8, 10], max_tokens=1)
    output = scheduler.schedule()
    item = output.items[0]
    assert item.seq is second
    assert (item.start, item.end) == (8, 9)
    assert second.block_table[:2] == cached
    assert [manager.blocks[block_id].ref_count for block_id in cached] == [1, 1]
    assert scheduler.postprocess(output, {second.seq_id: 11}) == [second]
    assert manager.num_free_blocks == 8


def test_preemption_frees_blocks_and_resumes_waiting():
    scheduler, manager = make_scheduler(
        num_blocks=3,
        max_num_seqs=2,
        max_num_batched_tokens=8,
        max_model_len=12,
    )
    first = add(scheduler, [1, 2, 3, 4], max_tokens=6)
    second = add(scheduler, [5, 6, 7, 8], max_tokens=2)

    output = scheduler.schedule()
    assert [item.seq for item in output.items] == [first, second]
    assert scheduler.postprocess(
        output, {first.seq_id: 10, second.seq_id: 11}
    ) == []
    assert manager.num_free_blocks == 1

    output = scheduler.schedule()
    assert [item.seq for item in output.items] == [first]
    assert output.items[0].is_decode
    assert manager.num_free_blocks == 0
    assert scheduler.postprocess(output, {first.seq_id: 12}) == []

    for token in (13, 14, 15):
        output = scheduler.schedule()
        assert [item.seq for item in output.items] == [first]
        assert scheduler.postprocess(output, {first.seq_id: token}) == []

    output = scheduler.schedule()
    assert [item.seq for item in output.items] == [first]
    assert second.status == SequenceStatus.WAITING
    assert second.block_table == []
    assert second.num_computed_tokens == 0
    assert second in scheduler.waiting
    assert scheduler.postprocess(output, {first.seq_id: 16}) == [first]

    output = scheduler.schedule()
    assert [item.seq for item in output.items] == [second]
    assert output.items[0].should_sample
    finished = scheduler.postprocess(output, {second.seq_id: 17})
    assert finished == [second]
    assert second.token_ids[-2:] == [11, 17]
    assert manager.num_free_blocks == 3


def test_postprocess_eos_ignore_eos_and_max_model_len():
    scheduler, manager = make_scheduler(
        num_blocks=4,
        max_num_batched_tokens=8,
        max_model_len=5,
        eos_token_ids={99},
    )
    seq = add(scheduler, [1, 2], max_tokens=10)
    output = scheduler.schedule()
    assert scheduler.postprocess(output, {seq.seq_id: 99}) == [seq]
    assert seq.status == SequenceStatus.FINISHED
    assert manager.num_free_blocks == 4

    seq = add(scheduler, [1, 2], max_tokens=10, ignore_eos=True)
    output = scheduler.schedule()
    assert scheduler.postprocess(output, {seq.seq_id: 99}) == []
    assert seq.status == SequenceStatus.RUNNING
    output = scheduler.schedule()
    assert scheduler.postprocess(output, {seq.seq_id: 1}) == []
    output = scheduler.schedule()
    finished = scheduler.postprocess(output, {seq.seq_id: 2})
    assert finished == [seq]
    assert seq.num_tokens == 5
    assert manager.num_free_blocks == 4


def test_schedule_item_and_output_properties():
    seq = Sequence([1, 2, 3], 4)
    chunk = ScheduleItem(seq, 0, 2)
    assert chunk.num_tokens == 2
    assert not chunk.should_sample and not chunk.is_decode

    prefill = ScheduleItem(seq, 0, 3)
    assert prefill.should_sample and not prefill.is_decode

    seq.append_tokens(4)
    decode = ScheduleItem(seq, 3, 4)
    assert decode.is_decode and decode.should_sample
    assert ScheduleOutput([decode]).is_decode_only
    assert not ScheduleOutput([]).is_decode_only
    assert ScheduleOutput([decode, prefill]).num_tokens == 4
