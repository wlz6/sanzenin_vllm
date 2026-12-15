from layers import embedding
from layers import linear
import pytest
import torch
import torch.nn.functional as F

from tests.reference import assert_fp32_close

pytestmark = [pytest.mark.cpu, pytest.mark.tp_sim]


@pytest.fixture(params=[0, 1], ids=["rank0", "rank1"])
def tp_rank(request, monkeypatch):
    for module in (linear, embedding):
        monkeypatch.setattr(module, "get_tp_rank", lambda: request.param)
        monkeypatch.setattr(module, "get_tp_size", lambda: 2)
    return request.param


@pytest.mark.parametrize("kind", ["column", "merged", "qkv"])
def test_column_weight_shards(tp_rank, rng, kind):
    if kind == "column":
        sizes = [4]
        layer = linear.ColumnParallelLinear(3, sizes[0], bias=True)
    elif kind == "merged":
        sizes = [4, 6]
        layer = linear.MergedColumnParallelLinear(3, sizes, bias=True)
    else:
        sizes = [16, 8, 8]
        layer = linear.QKVColumnParallelLinear(3, 4, 2, 4, bias=True)

    weight = torch.randn((sum(sizes), 3), generator=rng)
    bias = torch.randn(sum(sizes), generator=rng)
    layer.load_state_dict({"weight": weight, "bias": bias})
    expected_weight = torch.cat([part.chunk(2)[tp_rank] for part in weight.split(sizes)])
    expected_bias = torch.cat([part.chunk(2)[tp_rank] for part in bias.split(sizes)])
    torch.testing.assert_close(layer.weight, expected_weight, rtol=0, atol=0)
    torch.testing.assert_close(layer.bias, expected_bias, rtol=0, atol=0)
    x = torch.randn((2, 3), generator=rng)
    full_output = F.linear(x, weight, bias)
    output_parts = full_output.split(sizes, dim=-1)
    expected = torch.cat([part.chunk(2, dim=-1)[tp_rank] for part in output_parts], dim=-1)
    assert_fp32_close(layer(x), expected)


def test_row_weight_shard_and_replicated_bias(tp_rank, rng):
    layer = linear.RowParallelLinear(4, 2, bias=True)
    weight = torch.randn((2, 4), generator=rng)
    bias = torch.randn(2, generator=rng)
    layer.load_state_dict({"weight": weight, "bias": bias})
    torch.testing.assert_close(layer.weight, weight.chunk(2, dim=1)[tp_rank], rtol=0, atol=0)
    torch.testing.assert_close(layer.bias, bias, rtol=0, atol=0)


def test_invalid_tp_sizes(tp_rank):
    with pytest.raises(ValueError, match="output_size .* must be divisible"):
        linear.MergedColumnParallelLinear(3, [4, 3])
    with pytest.raises(ValueError, match="num_kv_heads .* must be divisible"):
        linear.QKVColumnParallelLinear(3, 4, 1, 4)
    with pytest.raises(RuntimeError, match="is not divisible by world_size"):
        linear.ColumnParallelLinear(3, 5).load_state_dict({"weight": torch.zeros(5, 3)})


def test_vocab_shard_padding(tp_rank):
    weight = torch.arange(15, dtype=torch.float32).reshape(5, 3)
    vocab = embedding.VocabParallelEmbedding(5, 3)
    head = embedding.ParallelLMHead(5, 3)
    vocab.load_state_dict({"weight": weight})
    head.load_state_dict({"weight": weight})
    padded = F.pad(weight, (0, 0, 0, 1)).chunk(2)[tp_rank]
    torch.testing.assert_close(vocab.weight, padded, rtol=0, atol=0)
    torch.testing.assert_close(head.weight, padded, rtol=0, atol=0)
    x = torch.tensor([[1.0, 2.0, 3.0]])
    logits = head(x)
    real_rows = 3 if tp_rank == 0 else 2
    assert_fp32_close(logits[..., :real_rows], F.linear(x, padded[:real_rows]))
    if tp_rank == 1:
        assert torch.isneginf(logits[..., 2]).all()
