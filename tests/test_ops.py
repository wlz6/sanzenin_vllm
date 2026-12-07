import pytest
import torch
import torch.nn.functional as F
from activation import SiluAndMul
from embedding import LMHead, ParallelLMHead, VocabEmbedding, VocabParallelEmbedding
from linear import Linear
from norm import RMSNorm
from rotary import RotaryEmbedding, apply_rotary_pos_emb

from tests.reference import (
    assert_fp32_close,
    rms_norm_reference,
    rope_angles,
    rope_reference,
)


@pytest.fixture(params=[torch.float32, torch.float16, torch.bfloat16], ids=["fp32", "fp16", "bf16"])
def dtype(request, device):
    if device.type == "cuda" and request.param == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("当前 CUDA GPU 不支持 BF16")
    return request.param


@pytest.mark.parametrize(("shape", "bias"), [((1, 3), True), ((2, 3, 3), False)])
def test_linear(device, dtype, rng, shape, bias):
    layer = Linear(3, 2, bias=bias)
    weights = {
        name: torch.randn(param.shape, generator=rng).to(device, dtype)
        for name, param in layer.state_dict().items()
    }
    for name, weight in weights.items():
        setattr(layer, name, torch.empty_like(weight))
    layer.load_state_dict(weights.copy())
    x = torch.randn(shape, generator=rng).to(device, dtype)
    bias_ref = weights["bias"].float() if bias else None
    out = layer(x)
    assert out.dtype == dtype
    assert_fp32_close(out, F.linear(x.float(), weights["weight"].float(), bias_ref))


@pytest.mark.parametrize("shape", [(1, 8), (2, 3, 17)])
def test_rms_norm(device, dtype, rng, shape):
    eps = 1e-6
    layer = RMSNorm(shape[-1], eps=eps)
    weight = (torch.rand(shape[-1], generator=rng) + 0.5).to(device, dtype)
    layer.weight = torch.empty_like(weight)
    layer.load_state_dict({"weight": weight})
    x = torch.randn(shape, generator=rng).to(device, dtype)
    x.reshape(-1, shape[-1])[0].zero_()
    out = layer(x)
    assert out.dtype == dtype
    assert_fp32_close(out, rms_norm_reference(x, weight, eps))


@pytest.mark.xfail(raises=AssertionError, reason="RMSNorm squares FP16 inputs before promoting to FP32")
def test_rms_norm_large_fp16(device):
    layer = RMSNorm(4)
    layer.weight = torch.ones(4, device=device, dtype=torch.float16)
    x = torch.tensor([[512.0, -384.0, 256.0, 1024.0]], device=device, dtype=torch.float16)
    assert_fp32_close(layer(x), rms_norm_reference(x, layer.weight, 1e-6))


@pytest.mark.parametrize("head_dim", [16, 64])
def test_rope(device, dtype, rng, head_dim):
    base = 1e6
    rope = RotaryEmbedding(head_dim, max_position_embeddings=64, base=base)
    rope.set_device(device)
    positions = torch.tensor([0, 7, 7, 63], device=device)
    angles = rope_angles(positions, head_dim, base)
    angles_by_half = torch.cat((angles, angles), dim=-1)[:, None]
    cos, sin = rope(positions)
    torch.testing.assert_close(cos, angles_by_half.cos())
    torch.testing.assert_close(sin, angles_by_half.sin())
    q = torch.randn((4, 4, head_dim), generator=rng).to(device, dtype)
    k = torch.randn((4, 2, head_dim), generator=rng).to(device, dtype)
    rotated_q, rotated_k = apply_rotary_pos_emb(q, k, cos, sin)
    assert_fp32_close(rotated_q, rope_reference(q, angles))
    assert_fp32_close(rotated_k, rope_reference(k, angles))


@pytest.mark.parametrize(("embedding_type", "head_type"), [
    (VocabEmbedding, LMHead), (VocabParallelEmbedding, ParallelLMHead),
], ids=["dense", "tp-size-one"])
def test_embedding_and_lm_head(device, dtype, rng, embedding_type, head_type):
    weight = torch.randn((7, 5), generator=rng).to(device, dtype)
    embedding, head = embedding_type(7, 5), head_type(7, 5)
    embedding.weight, head.weight = torch.empty_like(weight), torch.empty_like(weight)
    embedding.load_state_dict({"weight": weight})
    head.load_state_dict({"weight": weight})
    ids = torch.tensor([[0, 4, 6], [6, 0, 1]], device=device).t()
    hidden = embedding(ids)
    torch.testing.assert_close(hidden, weight[ids], rtol=0, atol=0)
    logits = head(hidden)
    assert logits.dtype == dtype
    assert_fp32_close(logits, F.linear(hidden.float(), weight.float()))


@pytest.mark.parametrize("shape", [(1, 2), (2, 3, 34)])
def test_silu_and_mul(device, dtype, rng, shape):
    x = torch.randn(shape, generator=rng).to(device, dtype)
    gate, up = x.float().chunk(2, dim=-1)
    out = SiluAndMul()(x)
    assert out.dtype == dtype
    assert_fp32_close(out, gate * gate.sigmoid() * up)
