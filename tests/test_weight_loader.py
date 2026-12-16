import pytest
import torch
from safetensors.torch import save_file
from transformers import Qwen3Config
from utils.weight_loader import build_model, read_weights, merge_weights


@pytest.mark.cpu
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
@pytest.mark.cpu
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


@pytest.mark.cpu
def test_read_weights_rejects_duplicate_keys(tmp_path):
    save_file({"a": torch.zeros(1)}, str(tmp_path / "model-00001-of-00002.safetensors"))
    save_file({"a": torch.ones(1)}, str(tmp_path / "model-00002-of-00002.safetensors"))
    with pytest.raises(ValueError, match="Duplicate checkpoint keys"):
        read_weights(str(tmp_path))


@pytest.mark.cpu
def test_build_model_rejects_unsupported_configs(monkeypatch):
    from types import SimpleNamespace
    import utils.weight_loader as loader

    base = dict(
        model_type="qwen3",
        max_position_embeddings=64,
        use_sliding_window=False,
        sliding_window=None,
        hidden_act="silu",
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    )

    def config(**overrides):
        return SimpleNamespace(**{**base, **overrides})

    monkeypatch.setattr(loader.AutoConfig, "from_pretrained", lambda *a, **k: config(model_type="qwen2"))
    with pytest.raises(ValueError, match="Only dense Qwen3"):
        build_model("unused", torch.device("cpu"), torch.float32, 32)

    for max_model_len in (1, 65):
        monkeypatch.setattr(
            loader.AutoConfig, "from_pretrained", lambda *a, **k: config()
        )
        with pytest.raises(ValueError, match="outside the model context limit"):
            build_model("unused", torch.device("cpu"), torch.float32, max_model_len)

    monkeypatch.setattr(
        loader.AutoConfig,
        "from_pretrained",
        lambda *a, **k: config(sliding_window=4),
    )
    with pytest.raises(NotImplementedError, match="Sliding-window"):
        build_model("unused", torch.device("cpu"), torch.float32, 32)

    monkeypatch.setattr(
        loader.AutoConfig,
        "from_pretrained",
        lambda *a, **k: config(hidden_act="gelu"),
    )
    with pytest.raises(NotImplementedError, match="SiLU"):
        build_model("unused", torch.device("cpu"), torch.float32, 32)

    monkeypatch.setattr(
        loader.AutoConfig,
        "from_pretrained",
        lambda *a, **k: config(
            rope_parameters={"rope_type": "yarn", "rope_theta": 10000.0}
        ),
    )
    with pytest.raises(NotImplementedError, match="default RoPE"):
        build_model("unused", torch.device("cpu"), torch.float32, 32)

    monkeypatch.setattr(
        loader.AutoConfig,
        "from_pretrained",
        lambda *a, **k: config(rope_parameters=None, rope_scaling={"type": "linear"}),
    )
    with pytest.raises(NotImplementedError, match="default RoPE"):
        build_model("unused", torch.device("cpu"), torch.float32, 32)


@pytest.mark.cpu
@pytest.mark.parametrize("tied", [False, True])
def test_load_model_matches_hf(tmp_path, tied):
    from transformers import Qwen3ForCausalLM
    from utils.weight_loader import load_model

    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        max_position_embeddings=64,
        attention_bias=False,
        tie_word_embeddings=tied,
    )
    torch.manual_seed(0)
    hf = Qwen3ForCausalLM(cfg).eval()
    hf.save_pretrained(tmp_path)
    model = load_model(str(tmp_path), torch.device("cpu"), torch.float32, 32)
    ids = torch.randint(0, 64, (6,))
    positions = torch.arange(6)
    with torch.inference_mode():
        logits = model.compute_logits(model(ids, positions))
        reference = hf(input_ids=ids[None], position_ids=positions[None]).logits[0]
    torch.testing.assert_close(logits, reference, atol=2e-5, rtol=2e-5)
