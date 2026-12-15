import pytest
import torch
import torch.nn.functional as F
from layers import linear
from layers.mlp import Qwen3MLP


def weights(rng, h, i, device, dtype):
    return [(torch.randn(shape, generator=rng) * 0.1).to(device, dtype)
            for shape in [(i,h), (i,h), (h,i)]]


def load(layer, g, u, d, device, dtype):
    for op in (layer.gate_up_proj, layer.down_proj):
        op.weight = op.weight.to(device, dtype)
    layer.load_state_dict({
        "gate_up_proj.weight": torch.cat([g,u], dim=0),
        "down_proj.weight": d,
    })


@pytest.mark.parametrize("tokens,h,i", [(1,64,192), (17,128,384), (64,256,768)])
def test_mlp_fp32(device, rng, tokens, h, i):
    g,u,d = weights(rng,h,i,device,torch.float32)
    x = torch.randn((tokens,h), generator=rng).to(device)
    layer = Qwen3MLP(h,i)
    load(layer,g,u,d,device,x.dtype)
    expected = F.linear(F.silu(F.linear(x,g))*F.linear(x,u),d)
    out = layer(x)
    assert out.shape == x.shape and out.dtype == x.dtype
    torch.testing.assert_close(out,expected,atol=2e-5,rtol=2e-5)
    print(f"fp32 {device} T={tokens} H={h} I={i} max={(out-expected).abs().max().item():.8f}")


@pytest.mark.cuda
@pytest.mark.parametrize("tokens,h,i", [(1,64,192), (17,128,384), (64,256,768)])
def test_mlp_low_precision(rng,cuda_dtype,tokens,h,i):
    device = torch.device("cuda:0")
    dtype = cuda_dtype
    g,u,d = weights(rng,h,i,device,dtype)
    x = (torch.randn((tokens,h),generator=rng)*0.3).to(device,dtype)
    layer = Qwen3MLP(h,i)
    load(layer,g,u,d,device,dtype)
    out = layer(x)
    separate = F.linear(F.silu(F.linear(x,g))*F.linear(x,u),d)
    ref = F.linear(F.silu(F.linear(x.float(),g.float()))*F.linear(x.float(),u.float()),d.float())
    atol,rtol = (0.002,0.01) if dtype==torch.float16 else (0.015,0.035)
    assert out.shape==x.shape and out.dtype==dtype
    torch.testing.assert_close(out,separate,atol=atol,rtol=rtol)
    torch.testing.assert_close(out.float(),ref,atol=atol,rtol=rtol)
    print(f"{dtype} T={tokens} H={h} I={i} separate_max={(out.float()-separate.float()).abs().max().item():.8f} fp32_max={(out.float()-ref).abs().max().item():.8f}")


@pytest.mark.cpu
@pytest.mark.tp_sim
@pytest.mark.parametrize("tp",[2,4])
def test_mlp_tp_partial_sums(rng,monkeypatch,tp):
    device=torch.device("cpu")
    h,i=64,192
    g,u,d=weights(rng,h,i,device,torch.float32)
    x=torch.randn((7,h),generator=rng)
    expected=F.linear(F.silu(F.linear(x,g))*F.linear(x,u),d)
    parts=[]
    monkeypatch.setattr(linear,"get_tp_size",lambda:tp)
    # Capture the pre-collective result. This is a simulated TP test, not NCCL.
    calls=[]
    monkeypatch.setattr(linear,"tp_all_reduce",lambda x: calls.append(x) or x)
    for rank in range(tp):
        monkeypatch.setattr(linear,"get_tp_rank",lambda:rank)
        layer=Qwen3MLP(h,i)
        load(layer,g,u,d,device,torch.float32)
        local_g,local_u=g.chunk(tp)[rank],u.chunk(tp)[rank]
        local_d=d.chunk(tp,dim=1)[rank]
        torch.testing.assert_close(layer.gate_up_proj.weight,torch.cat([local_g,local_u]),rtol=0,atol=0)
        torch.testing.assert_close(layer.down_proj.weight,local_d,rtol=0,atol=0)
        local_expected=F.linear(F.silu(F.linear(x,local_g))*F.linear(x,local_u),local_d)
        local=layer(x)
        torch.testing.assert_close(local,local_expected,atol=1e-5,rtol=1e-5)
        assert calls[-1] is local
        parts.append(local)
    assert len(calls)==tp
    total=torch.stack(parts).sum(0)
    torch.testing.assert_close(total,expected,atol=1e-5,rtol=1e-5)
    print(f"TP={tp} summed_max={(total-expected).abs().max().item():.8f}")


@pytest.mark.cpu
@pytest.mark.tp_sim
def test_mlp_invalid_tp(monkeypatch):
    monkeypatch.setattr(linear,"get_tp_size",lambda:4)
    with pytest.raises(ValueError,match="must be divisible"):
        Qwen3MLP(64,190)
