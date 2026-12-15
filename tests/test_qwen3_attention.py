import pytest
import torch
import torch.nn.functional as F
from layers.attention import Qwen3Attention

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
def test_qwen3_attention_low_precision_without_cache(rng, cuda_dtype):
    device = torch.device("cuda:0")
    layer = make_attention(device, rng, 4, cuda_dtype)
    x = torch.randn((12, 128), generator=rng).to(device, cuda_dtype)
    positions = torch.arange(12, device=device)
    out = layer(x, positions)
    assert out.dtype == x.dtype
    assert_fp32_close(out, attention_reference(layer, x, positions, 4))


@pytest.mark.cuda
@pytest.mark.parametrize("head_dim", [64, 128])
def test_qwen3_attention_paged(rng, cuda_dtype, head_dim):
    from layers.kv_cache import KVCache
    from utils.context import Context

    device = torch.device("cuda:0")
    dtype = cuda_dtype
    hidden, heads, kv_heads, page_size = 128, 8, 2, 16
    layer = Qwen3Attention(
        hidden, heads, kv_heads, 64, head_dim=head_dim,
        qkv_bias=True, layer_id=1,
    )
    for op in (layer.qkv_proj, layer.q_norm, layer.k_norm, layer.o_proj):
        weights = {}
        for name, weight in op.state_dict().items():
            value = (torch.ones(weight.shape) if op in (layer.q_norm, layer.k_norm)
                     else torch.randn(weight.shape, generator=rng) * 0.02)
            weights[name] = value.to(device, dtype)
            setattr(op, name, torch.empty_like(weights[name]))
        op.load_state_dict(weights)
    layer.rotary_emb.set_device(device)

    lengths = [35, 20]
    xs = [torch.randn((n, hidden), generator=rng).to(device, dtype) for n in lengths]
    ps = [torch.arange(n, device=device) for n in lengths]
    refs = [layer(x, pos) for x, pos in zip(xs, ps)]
    # Independent FP32 reference from the same rounded weights.
    weights = {name: w.float() for name, w in layer.state_dict().items()}
    ref32 = []
    for x, pos in zip(xs, ps):
        qkv = F.linear(x.float(), weights["qkv_proj.weight"], weights["qkv_proj.bias"])
        q, k, v = qkv.split([heads * head_dim, kv_heads * head_dim, kv_heads * head_dim], dim=-1)
        q = rms_norm_reference(q.reshape(-1, heads, head_dim), weights["q_norm.weight"], 1e-6)
        k = rms_norm_reference(k.reshape(-1, kv_heads, head_dim), weights["k_norm.weight"], 1e-6)
        angles = rope_angles(pos, head_dim, 1e6)
        o = causal_gqa_reference(rope_reference(q, angles), rope_reference(k, angles),
                                 v.reshape(-1, kv_heads, head_dim))
        ref32.append(F.linear(o.reshape(-1, heads * head_dim), weights["o_proj.weight"]))

    cache = KVCache(2, 12, page_size, kv_heads, head_dim, dtype, device)
    cache.cache.zero_()
    pages = [[5, 1, 9], [2, 8, 0]]
    def tensor(data):
        return torch.tensor(data, device=device, dtype=torch.int32)
    def slots(i, start, end):
        return [pages[i][j // page_size] * page_size + j % page_size
                for j in range(start, end)]

    rounds = [
        ("prefill", [0, 0], [17, 5], True),
        ("decode", [17, 5], [18, 6], False),
        ("chunked_prefill", [18, 6], [34, 19], True),
        ("decode2", [34, 19], [35, 20], False),
    ]
    atol, rtol = (0.003, 0.02) if dtype == torch.float16 else (0.02, 0.05)
    for name, starts, ends, is_prefill in rounds:
        ctx = Context()
        ctx.is_prefill = is_prefill
        ctx.block_tables = tensor(pages)
        ctx.slot_mapping = tensor(sum([slots(i, a, b) for i, (a, b) in enumerate(zip(starts, ends))], []))
        ctx.context_lens = tensor(ends)
        ctx.max_seqlen_k = max(ends)
        lens = [b - a for a, b in zip(starts, ends)]
        ctx.max_seqlen_q = max(lens)
        ctx.cu_seqlens_q = tensor([0, lens[0], sum(lens)])
        ctx.cu_seqlens_k = tensor([0, ends[0], sum(ends)])
        pack = lambda values: torch.cat([values[i][a:b] for i, (a,b) in enumerate(zip(starts, ends))])
        before = cache.cache.clone()
        out = layer(pack(xs), pack(ps), kv_cache=cache, context=ctx)
        expected = pack(refs)
        expected32 = pack(ref32)
        torch.testing.assert_close(out, expected, atol=atol, rtol=rtol)
        torch.testing.assert_close(out.float(), expected32, atol=atol, rtol=rtol)
        assert out.dtype == dtype and out.shape == (sum(lens), hidden)
        # Check all untouched slots (including prior tokens) and other layers.
        unchanged = torch.ones(cache.num_blocks * page_size, device=device, dtype=torch.bool)
        unchanged[ctx.slot_mapping.long()] = False
        actual = cache.cache[:, 1].reshape(2, -1, kv_heads, head_dim)
        prev = before[:, 1].reshape_as(actual)
        assert torch.equal(actual[:, unchanged], prev[:, unchanged])
        assert torch.equal(cache.cache[:, 0], before[:, 0])
        # Verify stored K/V exactly against the current projection + RoPE.
        from layers.rotary import apply_rotary_pos_emb
        qkv = layer.qkv_proj(pack(xs))
        q, k, v = qkv.split([heads*head_dim, kv_heads*head_dim, kv_heads*head_dim], dim=-1)
        q = layer.q_norm(q.reshape(-1, heads, head_dim))
        k = layer.k_norm(k.reshape(-1, kv_heads, head_dim))
        v = v.reshape(-1, kv_heads, head_dim)
        cos, sin = layer.rotary_emb(pack(ps))
        _, k = apply_rotary_pos_emb(q, k, cos, sin)
        assert torch.equal(actual[0, ctx.slot_mapping.long()], k.to(dtype))
        assert torch.equal(actual[1, ctx.slot_mapping.long()], v)
        print(f"{dtype} D={head_dim} {name} sdpa_max={(out.float()-expected.float()).abs().max().item():.8f} fp32_max={(out.float()-expected32).abs().max().item():.8f}")
