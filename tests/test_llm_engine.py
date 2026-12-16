import pytest
import torch

from engine.llm_engine import LLMEngine
from engine.sequence import SamplingParams

pytestmark = pytest.mark.cpu


class FakeRotary:
    def __init__(self, capacity=16):
        self._cos_cache = torch.empty(capacity, 1)


class FakeAttention:
    def __init__(self, kv_heads=2, head_dim=4, capacity=16):
        self._local_num_kv_heads = kv_heads
        self._head_dim = head_dim
        self.rotary_emb = FakeRotary(capacity)


class FakeLayer:
    def __init__(self, kv_heads=2, head_dim=4, capacity=16):
        self.self_attn = FakeAttention(kv_heads, head_dim, capacity)


class FakeEmbed:
    def __init__(self, dtype=torch.float32):
        self.weight = torch.empty(10, 4, dtype=dtype)


class FakeInner:
    def __init__(self, num_layers=2, kv_heads=2, head_dim=4, capacity=16, dtype=torch.float32):
        self.layers = [
            FakeLayer(kv_heads, head_dim, capacity) for _ in range(num_layers)
        ]
        self.embed_tokens = FakeEmbed(dtype)


class FakeLMHead:
    _org_vocab_size = 10


class FakeModel:
    def __init__(self, **kwargs):
        self.model = FakeInner(**kwargs)
        self.lm_head = FakeLMHead()


class FakeKVCache:
    def __init__(
        self,
        num_layers=2,
        num_blocks=8,
        block_size=4,
        num_kv_heads=2,
        head_dim=4,
        dtype=torch.float32,
    ):
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.cache = torch.empty(
            2, num_layers, num_blocks, block_size, num_kv_heads, head_dim, dtype=dtype
        )


def make_engine(
    *,
    max_num_seqs=2,
    max_num_batched_tokens=4,
    max_model_len=10,
    eos_token_ids={9},
    model_kwargs=None,
    cache_kwargs=None,
):
    model = FakeModel(**(model_kwargs or {}))
    cache = FakeKVCache(**(cache_kwargs or {}))
    return LLMEngine(
        model,
        cache,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        max_model_len=max_model_len,
        eos_token_ids=eos_token_ids,
    )


def test_engine_validates_model_and_cache():
    engine = make_engine()
    assert engine.is_finished()
    assert engine.block_size == 4

    with pytest.raises(ValueError, match="layer count"):
        make_engine(cache_kwargs={"num_layers": 1})
    with pytest.raises(ValueError, match="head shape"):
        make_engine(cache_kwargs={"num_kv_heads": 1})
    with pytest.raises(ValueError, match="RoPE capacity"):
        make_engine(model_kwargs={"capacity": 8}, max_model_len=10)
    with pytest.raises(ValueError, match="device and dtype"):
        make_engine(cache_kwargs={"dtype": torch.float16})


def test_add_request_validates_prompt():
    engine = make_engine(max_model_len=8)
    with pytest.raises(ValueError, match="Empty prompt"):
        engine.add_request([])
    with pytest.raises(ValueError, match="too long"):
        engine.add_request(list(range(8)))
    for prompt in ([-1], [10], [True], [1.0]):
        with pytest.raises(ValueError, match="outside the vocabulary"):
            engine.add_request(prompt)

    seq_id = engine.add_request([1, 2])
    assert isinstance(seq_id, int)
    assert not engine.is_finished()
    assert engine.scheduler.waiting[0].token_ids == [1, 2]


def test_generate_with_stub_runner_returns_in_order():
    engine = make_engine(
        max_num_seqs=2,
        max_num_batched_tokens=4,
        max_model_len=12,
        eos_token_ids={9},
    )

    def fake_run(output):
        sampled = {}
        for item in output.items:
            if not item.should_sample:
                continue
            seq = item.seq
            generated = seq.num_tokens - seq.num_prompt_tokens
            if seq.token_ids[0] == 5:
                token = 9
            else:
                token = (seq.token_ids[0] + generated) % 10
            sampled[seq.seq_id] = token
        return sampled

    engine.model_runner.run = fake_run
    outputs = engine.generate(
        [[1, 2], [5, 6], [7, 7, 7, 7, 7]],
        SamplingParams(temperature=0.0, max_tokens=3),
    )
    assert outputs == [[1, 2, 3], [9], [7, 8, 9]]
    assert engine.is_finished()
    assert engine.block_manager.num_free_blocks == engine.block_manager.num_blocks


def test_generate_rejects_invalid_batch_atomically():
    engine = make_engine(max_model_len=8)
    with pytest.raises(ValueError, match="Empty prompt"):
        engine.generate([[1, 2], []])
    assert engine.is_finished()
    with pytest.raises(ValueError, match="outside the vocabulary"):
        engine.generate([[1, 2], [10]])
    assert engine.is_finished()


def test_generate_rejects_unfinished_engine_and_step_drains():
    engine = make_engine(max_model_len=8)
    engine.add_request([1, 2], SamplingParams(temperature=0.0, max_tokens=1))
    with pytest.raises(RuntimeError, match="unfinished"):
        engine.generate([[3, 4]])

    engine.model_runner.run = lambda output: {
        item.seq.seq_id: 1 for item in output.items if item.should_sample
    }
    while not engine.is_finished():
        engine.step()
    assert engine.is_finished()
