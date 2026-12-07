import pytest
import torch
import torch.nn.functional as F
from attention import Qwen3Attention

from tests.reference import (
    assert_fp32_close,
    causal_gqa_reference,
    rms_norm_reference,
    rope_angles,
    rope_reference,
)


def make_attention(device, rng, kv_heads, dtype=torch.float32):
    layer = Qwen3Attention(128, 8, kv_heads, 64, head_dim=16, qkv_bias=True)
    for op in (layer.qkv_proj, layer.q_norm, layer.k_norm, layer.o_proj):
        weights = {}
        for name, weight in op.state_dict().items():
            weights[name] = (torch.randn(weight.shape, generator=rng) * 0.1).to(device, dtype)
            setattr(op, name, torch.empty_like(weights[name]))
        op.load_state_dict(weights)
    layer.rotary_emb.set_device(device)
    return layer


def attention_reference(layer, x, positions, kv_heads):
    weights = {name: weight.float() for name, weight in layer.state_dict().items()}
    qkv = F.linear(x.float(), weights["qkv_proj.weight"], weights["qkv_proj.bias"])
    q, k, v = qkv.split([128, kv_heads * 16, kv_heads * 16], dim=-1)
    q = rms_norm_reference(q.reshape(-1, 8, 16), weights["q_norm.weight"], 1e-6)
    k = rms_norm_reference(k.reshape(-1, kv_heads, 16), weights["k_norm.weight"], 1e-6)
    angles = rope_angles(positions, 16, 1e6)
    o = causal_gqa_reference(
        rope_reference(q, angles), rope_reference(k, angles), v.reshape(-1, kv_heads, 16)
    )
    return F.linear(o.reshape(-1, 128), weights["o_proj.weight"])


@pytest.mark.parametrize(("kv_heads", "num_tokens"), [(4, 12), (8, 12), (1, 12), (4, 1)])
def test_qwen3_attention_without_cache(device, rng, kv_heads, num_tokens):
    layer = make_attention(device, rng, kv_heads)
    x = torch.randn((num_tokens, 128), generator=rng).to(device)
    positions = torch.arange(5, 5 + num_tokens, device=device)
    out = layer(x, positions)
    assert out.shape == x.shape and out.dtype == x.dtype
    assert_fp32_close(out, attention_reference(layer, x, positions, kv_heads))


def test_qwen3_attention_uses_relative_positions(device, rng):
    layer = make_attention(device, rng, 4)
    x = torch.randn((6, 128), generator=rng).to(device)
    positions = torch.arange(6, device=device)
    spaced = positions * 3
    out = layer(x, positions)
    shifted_out = layer(x, positions + 3)
    spaced_out = layer(x, spaced)

    assert_fp32_close(shifted_out, out)
    assert_fp32_close(spaced_out, attention_reference(layer, x, spaced, 4))
    assert (spaced_out - out).abs().max().item() > 1e-4


@pytest.mark.cuda
@pytest.mark.xfail(
    raises=pytest.RaisesExc(RuntimeError, match="Expected query, key, and value to have the same dtype"),
    reason="RoPE promotes Q/K to FP32 while V stays in FP16/BF16",
)
def test_qwen3_attention_low_precision_without_cache(rng, cuda_dtype):
    device = torch.device("cuda:0")
    layer = make_attention(device, rng, 4, cuda_dtype)
    x = torch.randn((12, 128), generator=rng).to(device, cuda_dtype)
    positions = torch.arange(12, device=device)
    out = layer(x, positions)
    assert out.dtype == x.dtype
    assert_fp32_close(out, attention_reference(layer, x, positions, 4))
