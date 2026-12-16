import pytest
import torch

from engine.block_manager import BlockManager
from engine.model_runner import ModelRunner
from engine.scheduler import ScheduleItem, ScheduleOutput
from engine.sequence import SamplingParams, Sequence

pytestmark = pytest.mark.cpu


class FakeKVCache:
    def __init__(self, block_size=4, num_blocks=8):
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.cache = torch.empty(2, 2, num_blocks, block_size, 2, 4)


class FakeLMHead:
    _org_vocab_size = 10


class FakeModel:
    def __init__(self):
        self.lm_head = FakeLMHead()
        self.calls = []

    def __call__(self, input_ids, positions, *, kv_cache=None, context=None):
        self.calls.append((input_ids, positions, context))
        return torch.stack((input_ids.float(), positions.float()), dim=-1)

    def compute_logits(self, hidden_states, token_indices=None):
        if token_indices is not None:
            hidden_states = hidden_states[token_indices]
        logits = torch.full((hidden_states.shape[0], 10), -10.0)
        for row, token in enumerate(hidden_states[:, 0].long().tolist()):
            logits[row, token % 10] = 10.0
        return logits


def make_runner():
    manager = BlockManager(8, 4)
    cache = FakeKVCache(4, 8)
    model = FakeModel()
    return ModelRunner(model, cache, manager), manager, model


def test_prepare_block_tables_pads_with_minus_one():
    runner, manager, _ = make_runner()
    first = Sequence(list(range(8)), 4)
    second = Sequence([1, 2], 4)
    manager.allocate(first, 8)
    manager.allocate(second, 2)
    output = ScheduleOutput(
        [ScheduleItem(first, 0, 8), ScheduleItem(second, 0, 2)]
    )
    tables = runner._prepare_block_tables(output)
    assert tables.dtype == torch.int32
    assert tables.tolist() == [
        first.block_table,
        [second.block_table[0], -1],
    ]


def test_prepare_batch_mixed_prefill_and_decode():
    runner, manager, _ = make_runner()
    decode = Sequence([1, 2, 3], 4)
    decode.append_tokens(4)
    manager.allocate(decode, 4)
    decode.num_computed_tokens = 3
    prefill = Sequence([5, 6, 7], 4)
    manager.allocate(prefill, 3)

    output = ScheduleOutput(
        [ScheduleItem(decode, 3, 4), ScheduleItem(prefill, 0, 3)]
    )
    input_ids, positions, context, token_indices = runner._prepare_batch(output)

    assert input_ids.tolist() == [4, 5, 6, 7]
    assert positions.tolist() == [3, 0, 1, 2]
    assert context.is_prefill is True
    assert context.cu_seqlens_q.tolist() == [0, 1, 4]
    assert context.cu_seqlens_k.tolist() == [0, 4, 7]
    assert context.context_lens.tolist() == [4, 3]
    assert context.max_seqlen_q == 3
    assert context.max_seqlen_k == 4
    assert token_indices.tolist() == [0, 3]
    assert context.block_tables.tolist() == [
        [decode.block_table[0]],
        [prefill.block_table[0]],
    ]
    expected_slots = [decode.block_table[0] * 4 + 3]
    expected_slots += [prefill.block_table[0] * 4 + offset for offset in range(3)]
    assert context.slot_mapping.tolist() == expected_slots


def test_prepare_batch_decode_only_uses_decode_mode():
    runner, manager, _ = make_runner()
    first = Sequence([1, 2, 3], 4)
    first.append_tokens(4)
    manager.allocate(first, 4)
    first.num_computed_tokens = 3
    second = Sequence([5, 6, 7], 4)
    second.append_tokens(8)
    manager.allocate(second, 4)
    second.num_computed_tokens = 3

    output = ScheduleOutput(
        [ScheduleItem(first, 3, 4), ScheduleItem(second, 3, 4)]
    )
    input_ids, positions, context, token_indices = runner._prepare_batch(output)

    assert input_ids.tolist() == [4, 8]
    assert positions.tolist() == [3, 3]
    assert context.is_prefill is False
    assert context.cu_seqlens_q.tolist() == [0, 1, 2]
    assert context.cu_seqlens_k.tolist() == [0, 4, 8]
    assert context.context_lens.tolist() == [4, 4]
    assert context.max_seqlen_q == 1
    assert context.max_seqlen_k == 4
    assert token_indices.tolist() == [0, 1]


def test_prepare_sampling_options_and_defaults():
    runner, manager, _ = make_runner()
    first = Sequence([1, 2], 4, SamplingParams(temperature=0.0, max_tokens=3))
    manager.allocate(first, 2)
    second = Sequence(
        [3, 4],
        4,
        SamplingParams(temperature=0.5, max_tokens=3, top_k=2, top_p=0.9),
    )
    manager.allocate(second, 2)
    chunk = Sequence([5, 6, 7, 8], 4)
    manager.allocate(chunk, 2)

    output = ScheduleOutput(
        [
            ScheduleItem(first, 0, 2),
            ScheduleItem(second, 0, 2),
            ScheduleItem(chunk, 0, 2),
        ]
    )
    seq_ids, temperatures, top_ks, top_ps = runner._prepare_sampling(output)
    assert seq_ids == [first.seq_id, second.seq_id]
    assert temperatures.tolist() == [0.0, 0.5]
    assert top_ks.tolist() == [-1, 2]
    torch.testing.assert_close(
        top_ps, torch.tensor([1.0, 0.9]), atol=1e-6, rtol=0
    )

    default = Sequence([1, 2], 4, SamplingParams(temperature=0.0, max_tokens=3))
    manager.allocate(default, 2)
    output = ScheduleOutput([ScheduleItem(default, 0, 2)])
    _, _, top_ks, top_ps = runner._prepare_sampling(output)
    assert top_ks is None
    assert top_ps is None


def test_run_samples_and_returns_tokens():
    runner, manager, model = make_runner()
    first = Sequence([1, 2, 3], 4, SamplingParams(temperature=0.0, max_tokens=2))
    manager.allocate(first, 3)
    second = Sequence([5, 6], 4, SamplingParams(temperature=0.0, max_tokens=2))
    manager.allocate(second, 2)

    output = ScheduleOutput(
        [ScheduleItem(first, 0, 3), ScheduleItem(second, 0, 2)]
    )
    sampled = runner.run(output)
    assert sampled == {first.seq_id: 3, second.seq_id: 6}
    assert len(model.calls) == 1
    input_ids, positions, context = model.calls[0]
    assert input_ids.tolist() == [1, 2, 3, 5, 6]
    assert positions.tolist() == [0, 1, 2, 0, 1]
    assert context.is_prefill is True


def test_run_chunked_prefill_without_sampling_returns_empty():
    runner, manager, model = make_runner()
    seq = Sequence(list(range(8)), 4)
    manager.allocate(seq, 4)
    output = ScheduleOutput([ScheduleItem(seq, 0, 4)])
    assert runner.run(output) == {}
    assert len(model.calls) == 1
    assert model.calls[0][2].is_prefill is True
