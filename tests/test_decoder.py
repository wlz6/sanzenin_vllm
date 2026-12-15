import pytest
import torch
import torch.nn.functional as F
from layers.decoder import Qwen3DecoderLayer
from layers.kv_cache import KVCache
from utils.context import Context
from tests.reference import rms_norm_reference, rope_angles, rope_reference, causal_gqa_reference


def make_layer(device, dtype, rng, layer_id, d):
    h, i, nh, nk = 128, 192, 4, 2
    layer = Qwen3DecoderLayer(h, i, nh, nk, 64, layer_id=layer_id,
                             head_dim=d, qkv_bias=True)
    weights = {}
    for name, param in layer.state_dict().items():
        value = (torch.ones(param.shape) if "norm.weight" in name else
                 torch.randn(param.shape, generator=rng) * 0.025)
        weights[name] = value.to(device, dtype)
        obj = layer
        *path, attr = name.split(".")
        for key in path:
            obj = getattr(obj, key)
        setattr(obj, attr, torch.empty_like(weights[name]))
    keys = set(weights)
    layer.load_state_dict(weights.copy())
    assert set(layer.state_dict()) == keys
    for key, value in layer.state_dict().items():
        assert torch.equal(value, weights[key])
    layer.self_attn.rotary_emb.set_device(device)
    return layer


def reference(layer, x, positions, d):
    w = {name: v.float() for name, v in layer.state_dict().items()}
    x = x.float()
    z = rms_norm_reference(x, w["input_layernorm.weight"], 1e-6)
    qkv = F.linear(z, w["self_attn.qkv_proj.weight"], w["self_attn.qkv_proj.bias"])
    q,k,v = qkv.split([4*d,2*d,2*d], dim=-1)
    q = rms_norm_reference(q.reshape(-1,4,d), w["self_attn.q_norm.weight"], 1e-6)
    k = rms_norm_reference(k.reshape(-1,2,d), w["self_attn.k_norm.weight"], 1e-6)
    angles = rope_angles(positions,d,1e6)
    a = causal_gqa_reference(rope_reference(q,angles),rope_reference(k,angles),v.reshape(-1,2,d))
    x = x + F.linear(a.reshape(-1,4*d),w["self_attn.o_proj.weight"])
    z = rms_norm_reference(x,w["post_attention_layernorm.weight"],1e-6)
    wg,wu = w["mlp.gate_up_proj.weight"].chunk(2,dim=0)
    return x + F.linear(F.silu(F.linear(z,wg))*F.linear(z,wu),w["mlp.down_proj.weight"])


@pytest.mark.parametrize("tokens", [1,17])
def test_decoder_fp32(device,rng,tokens):
    layer=make_layer(device,torch.float32,rng,0,64)
    x=torch.randn((tokens,128),generator=rng).to(device)
    positions=torch.arange(tokens,device=device)
    before=x.clone()
    out=layer(x,positions)
    ref=reference(layer,x,positions,64)
    assert out.shape==x.shape and out.dtype==x.dtype
    assert torch.equal(x,before)
    torch.testing.assert_close(out,ref,atol=3e-6,rtol=2e-5)
    print(f"fp32 {device} T={tokens} max={(out-ref).abs().max().item():.8f}")


@pytest.mark.cuda
@pytest.mark.parametrize("d",[64,128])
def test_decoder_two_layers_paged(rng,cuda_dtype,d):
    device=torch.device("cuda:0")
    dtype=cuda_dtype
    layers=[make_layer(device,dtype,rng,j,d) for j in range(2)]
    lengths=[35,20]
    xs=[(torch.randn((n,128),generator=rng)*0.3).to(device,dtype) for n in lengths]
    ps=[torch.arange(n,device=device) for n in lengths]
    refs=[]
    refs32=[]
    for x,pos in zip(xs,ps):
        a,b=x,x.float()
        for layer in layers:
            a=layer(a,pos)
            b=reference(layer,b,pos,d)
        refs.append(a)
        refs32.append(b)
    cache=KVCache(2,12,16,2,d,dtype,device)
    cache.cache.zero_()
    pages=[[5,1,9],[2,8,0]]
    def it(x): return torch.tensor(x,device=device,dtype=torch.int32)
    rounds=[("prefill",[0,0],[17,5],True),("decode",[17,5],[18,6],False),
            ("chunk",[18,6],[34,19],True),("decode2",[34,19],[35,20],False)]
    atol,rtol=(0.004,0.015) if dtype==torch.float16 else (0.025,0.05)
    for name,starts,ends,prefill in rounds:
        lens=[b-a for a,b in zip(starts,ends)]
        slots=[pages[i][j//16]*16+j%16 for i,(a,b) in enumerate(zip(starts,ends)) for j in range(a,b)]
        ctx=Context()
        ctx.is_prefill=prefill
        ctx.slot_mapping=it(slots)
        ctx.block_tables=it(pages)
        ctx.context_lens=it(ends)
        ctx.max_seqlen_k=max(ends)
        ctx.max_seqlen_q=max(lens)
        ctx.cu_seqlens_q=it([0,lens[0],sum(lens)])
        ctx.cu_seqlens_k=it([0,ends[0],sum(ends)])
        def pack(values):
            return torch.cat([values[i][a:b] for i,(a,b) in enumerate(zip(starts,ends))])
        x,pos=pack(xs),pack(ps)
        for j,layer in enumerate(layers):
            before=cache.cache.clone()
            input_before=x.clone()
            x=layer(x,pos,kv_cache=cache,context=ctx)
            assert torch.equal(cache.cache[:,1-j],before[:,1-j])
            untouched=torch.ones(12*16,device=device,dtype=torch.bool)
            untouched[ctx.slot_mapping.long()]=False
            curr=cache.cache[:,j].reshape(2,-1,2,d)
            old=before[:,j].reshape_as(curr)
            assert torch.equal(curr[:,untouched],old[:,untouched])
            assert not torch.equal(curr[:,ctx.slot_mapping.long()],old[:,ctx.slot_mapping.long()])
            assert x.shape==input_before.shape and x.dtype==dtype
        expected,expected32=pack(refs),pack(refs32)
        torch.testing.assert_close(x,expected,atol=atol,rtol=rtol)
        torch.testing.assert_close(x.float(),expected32,atol=atol,rtol=rtol)
        print(f"{dtype} D={d} {name} sdpa_max={(x.float()-expected.float()).abs().max().item():.8f} fp32_max={(x.float()-expected32).abs().max().item():.8f}")


@pytest.mark.cpu
def test_decoder_residual_identity(rng):
    layer=make_layer(torch.device("cpu"),torch.float32,rng,0,64)
    layer.self_attn.o_proj.weight.zero_()
    layer.mlp.down_proj.weight.zero_()
    x=torch.randn((5,128),generator=rng)
    torch.testing.assert_close(layer(x,torch.arange(5)),x,atol=0,rtol=0)
