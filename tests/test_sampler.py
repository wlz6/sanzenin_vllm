import pytest
import torch
import layers.sampler as sampler_module
from layers.sampler import Sampler, tp_all_gather_logits

@pytest.mark.parametrize("dtype",[torch.float32,torch.float16,torch.bfloat16])
def test_greedy(device,dtype):
    logits=torch.tensor([[1,5,2,3],[3,2,4,1]],device=device,dtype=dtype)
    original=logits.clone()
    out=Sampler()(logits,torch.zeros(2,device=device))
    assert out.dtype==torch.long
    assert out.shape==(2,)
    assert out.tolist()==[1,2]
    assert torch.equal(logits,original)

@pytest.mark.parametrize("temperature",[0.5,1.0,2.0])
def test_random_distribution(device,temperature):
    torch.manual_seed(2026)
    n=24000
    logits=torch.tensor([0.,1.,2.,-float("inf")],device=device)
    out=Sampler()(logits.expand(n,-1),torch.full((n,),temperature,device=device))
    actual=out.bincount(minlength=4).float()/n
    expected=(logits/temperature).softmax(-1)
    assert torch.allclose(actual,expected,atol=0.018,rtol=0)
    assert actual[-1]==0
    print(f"{device} T={temperature} observed={actual.tolist()} expected={expected.tolist()}")

def test_mixed_batch(device):
    torch.manual_seed(17)
    logits=torch.tensor([[1.,5.,2.],[1.,2.,3.],[-float("inf"),3.,-float("inf")],[3.,1.,2.]],device=device)
    out=Sampler()(logits,torch.tensor([0.,0.7,1.,0.],device=device))
    assert out.shape==(4,)
    assert out[0].item()==1 and out[2].item()==1 and out[3].item()==0
    assert 0<=out[1].item()<3

def test_tiny_temperature(device):
    logits=torch.tensor([[10000.,9999.,-float("inf")]],device=device)
    out=Sampler()(logits,torch.tensor([1.e-10],device=device))
    assert out.tolist()==[0]

@pytest.mark.parametrize("vocab_size",[4,5])
def test_single_rank_gather(device,vocab_size):
    local=torch.arange(10,device=device).reshape(2,5)
    out=tp_all_gather_logits(local,vocab_size)
    assert torch.equal(out,local[:,:vocab_size])

@pytest.mark.cpu
def test_gather_rank_order(monkeypatch):
    a=torch.tensor([[1.,2.,3.],[4.,5.,6.]])
    b=torch.tensor([[7.,8.,-float("inf")],[9.,10.,-float("inf")]])
    monkeypatch.setattr(sampler_module,"get_tp_size",lambda:2)
    def fake_gather(outputs,local,group=None):
        assert len(outputs)==2
        outputs[0].copy_(a)
        outputs[1].copy_(b)
    monkeypatch.setattr(sampler_module.dist,"all_gather",fake_gather)
    assert torch.equal(tp_all_gather_logits(a,5),torch.cat([a,b],dim=-1)[:,:5])


@pytest.mark.parametrize("dtype",[torch.float32,torch.float16,torch.bfloat16])
def test_top_k_mapping(device,dtype):
    logits=torch.tensor([[0.,1.,4.,2.],[1.,4.,0.,2.]],device=device,dtype=dtype)
    out=Sampler()(logits,torch.ones(2,device=device),top_ks=torch.ones(2,device=device,dtype=torch.long))
    assert out.tolist()==[2,1]

@pytest.mark.parametrize("k,p,expected",[
    (2,1.0,[0.,0.4,0.,0.6]),
    (-1,0.7,[0.,0.4,0.,0.6]),
    (2,0.5,[0.,0.,0.,1.]),
    (-1,1.0,[0.1,0.3,0.15,0.45]),
    (-1,0.01,[0.,0.,0.,1.]),
])
def test_filtered_distribution(device,k,p,expected):
    torch.manual_seed(2026)
    n=24000
    logits=torch.tensor([0.1,0.3,0.15,0.45],device=device).log().expand(n,-1)
    out=Sampler()(logits,torch.ones(n,device=device),
                  top_ks=torch.full((n,),k,device=device,dtype=torch.long),
                  top_ps=torch.full((n,),p,device=device))
    actual=out.bincount(minlength=4).float()/n
    target=torch.tensor(expected,device=device)
    assert torch.allclose(actual,target,atol=0.018,rtol=0)
    assert (actual[target==0]==0).all()
    print(f"{device} k={k} p={p} observed={actual.tolist()}")

def test_top_p_boundary(device):
    # Equal top logits have exact probability 0.5 each.
    logits=torch.tensor([[-float("inf"),0.,-float("inf"),0.]],device=device).expand(1024,-1)
    out=Sampler()(logits,torch.ones(1024,device=device),top_ps=torch.full((1024,),0.5,device=device))
    assert out.unique().numel()==1
    assert out[0].item() in (1,3)

def test_filter_mixed_batch(device):
    logits=torch.tensor([[0.,1.,4.,2.],[1.,4.,0.,2.],[0.,2.,1.,4.],[4.,0.,2.,1.]],device=device)
    out=Sampler()(logits,torch.tensor([0.,1.,1.,1.],device=device),
                  top_ks=torch.tensor([-1,1,-1,2],device=device),
                  top_ps=torch.tensor([1.,1.,0.01,1.],device=device))
    assert out[:3].tolist()==[2,1,3]
    assert out[3].item() in (0,2)

def test_top_p_only(device):
    logits=torch.tensor([[0.,1.,4.,2.]],device=device)
    out=Sampler()(logits,torch.ones(1,device=device),top_ps=torch.tensor([0.1],device=device))
    assert out.tolist()==[2]

@pytest.mark.cpu
def test_gather_noncontiguous(monkeypatch):
    a=torch.arange(12).reshape(3,4).t()
    assert not a.is_contiguous()
    monkeypatch.setattr(sampler_module,"get_tp_size",lambda:2)
    def fake_gather(outputs,local,group=None):
        assert local.is_contiguous()
        assert all(t.is_contiguous() for t in outputs)
        outputs[0].copy_(a)
        outputs[1].copy_(a+20)
    monkeypatch.setattr(sampler_module.dist,"all_gather",fake_gather)
    assert torch.equal(tp_all_gather_logits(a,5),torch.cat([a,a+20],-1)[:,:5])
