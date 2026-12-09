import pytest
import torch
from safetensors.torch import save_file
from transformers import Qwen3Config
from utils.weight_loader import build_model, read_weights, merge_weights

def test_read_weights(tmp_path):
    a,b=torch.arange(4),torch.arange(6)
    save_file({"a":a},str(tmp_path/"model-00001-of-00002.safetensors"))
    save_file({"b":b},str(tmp_path/"model-00002-of-00002.safetensors"))
    w=read_weights(str(tmp_path))
    assert isinstance(w,dict)
    assert set(w)=={"a","b"}
    assert torch.equal(w["a"],a) and torch.equal(w["b"],b)
    assert all(v.device.type=="cpu" for v in w.values())

@pytest.mark.parametrize("tied",[False,True])
@pytest.mark.parametrize("bias",[False,True])
def test_merge_weights(tied,bias):
    w={}
    attn="model.layers.0.self_attn"
    mlp="model.layers.0.mlp"
    q,k,v=[torch.full((n,3),val) for n,val in [(4,1.),(2,2.),(2,3.)]]
    for name,t in zip(("q","k","v"),(q,k,v)):
        w[f"{attn}.{name}_proj.weight"]=t
        if bias:w[f"{attn}.{name}_proj.bias"]=t[:,0].clone()
    g,u=torch.ones(5,3),torch.full((5,3),2.)
    w[f"{mlp}.gate_proj.weight"]=g
    w[f"{mlp}.up_proj.weight"]=u
    w["model.embed_tokens.weight"]=torch.ones(7,3)
    if not tied:w["lm_head.weight"]=torch.zeros(7,3)
    w=merge_weights(w,1,tied)
    assert torch.equal(w[f"{attn}.qkv_proj.weight"],torch.cat([q,k,v]))
    assert torch.equal(w[f"{mlp}.gate_up_proj.weight"],torch.cat([g,u]))
    if bias:assert torch.equal(w[f"{attn}.qkv_proj.bias"],torch.cat([q[:,0],k[:,0],v[:,0]]))
    assert not any(f".{n}_proj." in key for key in w for n in ("q","k","v","gate","up"))
    assert (w["lm_head.weight"] is w["model.embed_tokens.weight"])==tied

def test_build_model(tmp_path,device):
    cfg=Qwen3Config(vocab_size=129,hidden_size=128,intermediate_size=192,num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,head_dim=64,max_position_embeddings=64,tie_word_embeddings=True,rope_theta=1000000.)
    cfg.save_pretrained(tmp_path)
    old=torch.get_default_dtype()
    try:
        m=build_model(str(tmp_path),torch.device(device),torch.bfloat16,32)
        assert all(v.dtype==torch.bfloat16 and v.device==torch.device(device) for v in m.state_dict().values())
        assert m.lm_head.weight is m.model.embed_tokens.weight
        assert len(m.model.layers)==1
    finally:
        assert torch.get_default_dtype()==old
