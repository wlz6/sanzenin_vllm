import pytest
import torch
import torch.nn.functional as F
from models.qwen3 import Qwen3ForCausalLM
from layers.kv_cache import KVCache
from utils.context import Context
from tests.reference import rms_norm_reference
from tests.test_decoder import reference as decoder_ref

def make(device,dtype,rng,tied,d=64):
    old=torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        with torch.device(device):
            m=Qwen3ForCausalLM(129,128,192,3,4,2,64,head_dim=d,qkv_bias=True,tie_word_embeddings=tied)
    finally:
        torch.set_default_dtype(old)
    assert (m.lm_head.weight is m.model.embed_tokens.weight)==tied
    w={k:(torch.ones(v.shape) if "norm.weight" in k else torch.randn(v.shape,generator=rng)*0.025).to(device,dtype) for k,v in m.state_dict().items()}
    if tied: w["lm_head.weight"]=w["model.embed_tokens.weight"]
    m.load_state_dict(w.copy())
    assert set(m.state_dict())==set(w)
    for k,v in m.state_dict().items(): assert torch.equal(v,w[k])
    assert (m.lm_head.weight.data_ptr()==m.model.embed_tokens.weight.data_ptr())==tied
    for i,l in enumerate(m.model.layers):
        assert l.self_attn.layer_id==i
        l.self_attn.rotary_emb.set_device(device)
    return m

def ref(m,ids,pos,d):
    x=F.embedding(ids,m.model.embed_tokens.weight.float())
    for l in m.model.layers: x=decoder_ref(l,x,pos,d)
    x=rms_norm_reference(x,m.model.norm.weight,1e-6)
    return x,F.linear(x,m.lm_head.weight.float())

@pytest.mark.parametrize("tied",[False,True])
def test_model_fp32(device,rng,tied):
    m=make(device,torch.float32,rng,tied)
    ids=torch.randint(129,(17,),generator=rng).to(device)
    pos=torch.arange(17,device=device)
    h=m(ids,pos)
    r,y=ref(m,ids,pos,64)
    z=m.compute_logits(h)
    assert h.shape==(17,128) and z.shape==(17,129)
    torch.testing.assert_close(h,r,atol=2e-5,rtol=2e-5)
    torch.testing.assert_close(z,y,atol=2e-5,rtol=2e-5)
    ix=torch.tensor([16,2,8,2],device=device)
    torch.testing.assert_close(m.compute_logits(h,ix),z[ix],atol=2e-5,rtol=2e-5)
    assert m.compute_logits(h,ix[:0]).shape==(0,129)
    print(f"FP32 {device} tied={tied} hidden={(h-r).abs().max().item():.8f} logits={(z-y).abs().max().item():.8f}")

@pytest.mark.cuda
@pytest.mark.parametrize("d",[64,128])
def test_model_paged(rng,cuda_dtype,d):
    dev=torch.device("cuda:0")
    m=make(dev,cuda_dtype,rng,True,d)
    ids=[torch.randint(129,(n,),generator=rng).to(dev) for n in [35,20]]
    ps=[torch.arange(len(x),device=dev) for x in ids]
    dense=[m(x,p) for x,p in zip(ids,ps)]
    refs=[ref(m,x,p,d) for x,p in zip(ids,ps)]
    cache=KVCache(3,12,16,2,d,cuda_dtype,dev)
    cache.cache.zero_()
    pages=[[5,1,9],[2,8,0]]
    def it(x): return torch.tensor(x,device=dev,dtype=torch.int32)
    atol,rtol=(0.012,0.025) if cuda_dtype==torch.float16 else (0.09,0.08)
    for name,a,b,prefill in [("prefill",[0,0],[17,5],True),("decode",[17,5],[18,6],False),("chunk",[18,6],[34,19],True),("decode2",[34,19],[35,20],False)]:
        lens=[y-x for x,y in zip(a,b)]
        slots=[pages[i][j//16]*16+j%16 for i,(x,y) in enumerate(zip(a,b)) for j in range(x,y)]
        c=Context()
        c.is_prefill=prefill
        c.slot_mapping=it(slots)
        c.block_tables=it(pages)
        c.context_lens=it(b)
        c.max_seqlen_k=max(b)
        c.max_seqlen_q=max(lens)
        c.cu_seqlens_q=it([0,lens[0],sum(lens)])
        c.cu_seqlens_k=it([0,b[0],sum(b)])
        def pack(v): return torch.cat([v[i][x:y] for i,(x,y) in enumerate(zip(a,b))])
        before=cache.cache.clone()
        h=m(pack(ids),pack(ps),kv_cache=cache,context=c)
        ix=torch.tensor([lens[0]-1,sum(lens)-1],device=dev)
        z=m.compute_logits(h,ix)
        r=pack([v[0] for v in refs])
        y=pack([v[1] for v in refs])[ix]
        assert h.shape==(sum(lens),128) and z.shape==(2,129)
        assert h.dtype==z.dtype==cuda_dtype
        torch.testing.assert_close(h,pack(dense),atol=atol,rtol=rtol)
        torch.testing.assert_close(h.float(),r,atol=atol,rtol=rtol)
        torch.testing.assert_close(z.float(),y,atol=atol,rtol=rtol)
        torch.testing.assert_close(z,m.compute_logits(h)[ix],atol=atol,rtol=rtol)
        mask=torch.ones(192,device=dev,dtype=torch.bool)
        mask[c.slot_mapping.long()]=False
        curr=cache.cache.reshape(2,3,-1,2,d)
        old=before.reshape_as(curr)
        assert torch.equal(curr[:,:,mask],old[:,:,mask])
        for j in range(3): assert not torch.equal(curr[:,j,c.slot_mapping.long()],old[:,j,c.slot_mapping.long()])
        print(f"{cuda_dtype} D={d} {name} hidden={(h.float()-r).abs().max().item():.8f} logits={(z.float()-y).abs().max().item():.8f}")
