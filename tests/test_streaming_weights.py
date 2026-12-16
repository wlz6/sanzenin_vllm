import json

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import (
    Qwen3Config,
    Qwen3ForCausalLM,
    Qwen3MoeConfig,
    Qwen3MoeForCausalLM,
)

import utils.weight_loader as loader
from layers import attention, embedding, linear
from layers.rotary import RotaryEmbedding
from models.qwen3 import Qwen3Model


def tiny_config():
    return {
        "vocab_size": 35,
        "hidden_size": 32,
        "intermediate_size": 48,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "max_position_embeddings": 32,
        "attention_bias": True,
        "tie_word_embeddings": False,
    }


def dense_checkpoint(path, *, sharded=True):
    torch.manual_seed(17)
    model = Qwen3ForCausalLM(Qwen3Config(**tiny_config())).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("bias"):
                param.uniform_(-0.1, 0.1)
    model.save_pretrained(path, max_shard_size="8KB" if sharded else "1GB")
    return model


def test_indexed_nonzero_attention_bias_and_shared_rope(tmp_path, monkeypatch, device):
    hf = dense_checkpoint(tmp_path)
    assert (tmp_path / "model.safetensors.index.json").is_file()
    for name in ("read_weights", "merge_weights"):
        monkeypatch.setattr(loader, name, lambda *a, **kw: pytest.fail("eager load"))
    model = loader.load_model(str(tmp_path), device, torch.float32, 32)
    tables = [layer.self_attn.rotary_emb for layer in model.model.layers]
    fresh = RotaryEmbedding(8, 32, hf.config.rope_parameters["rope_theta"])
    for name in ("_cos_cache", "_sin_cache"):
        assert len({getattr(t, name).data_ptr() for t in tables}) == 1
        torch.testing.assert_close(getattr(tables[0], name).cpu(), getattr(fresh, name))
    ids = torch.tensor([2, 4, 5, 7, 23])
    with torch.inference_mode():
        expected = hf(ids[None]).logits[0]
        actual = model.compute_logits(
            model(ids.to(device), torch.arange(5, device=device))
        )
    torch.testing.assert_close(actual.cpu(), expected, atol=2e-5, rtol=2e-5)


@pytest.mark.cpu
def test_rope_model_lifetime_and_config_isolation():
    a = Qwen3Model(35, 32, 48, 2, 4, 2, 32, rope_theta=100)
    b = Qwen3Model(35, 32, 48, 2, 4, 2, 32, rope_theta=200)
    first = a.layers[0].self_attn.rotary_emb
    second = b.layers[0].self_attn.rotary_emb
    assert first is a.layers[1].self_attn.rotary_emb
    assert first is not second
    assert not torch.equal(first._cos_cache, second._cos_cache)
    with pytest.raises(ValueError, match="Shared RoPE"):
        attention.Qwen3Attention(32, 4, 2, 32, rope_theta=200, rotary_emb=first)


@pytest.mark.cpu
@pytest.mark.tp_sim
@pytest.mark.parametrize("rank", [0, 1])
def test_streamed_tp_matches_full_reference(tmp_path, monkeypatch, rank):
    hf = dense_checkpoint(tmp_path)
    for module in (linear, embedding, attention):
        monkeypatch.setattr(module, "get_tp_size", lambda: 2)
        if hasattr(module, "get_tp_rank"):
            monkeypatch.setattr(module, "get_tp_rank", lambda: rank)
    model = loader.load_model(str(tmp_path), torch.device("cpu"), torch.float32, 32)
    full = loader.merge_weights(dict(hf.state_dict()), 2, False)
    baseline = loader.build_model(str(tmp_path), torch.device("cpu"), torch.float32, 32)
    baseline.load_state_dict(full)
    for key, expected in baseline.state_dict().items():
        assert torch.equal(model.state_dict()[key], expected), key


@pytest.mark.cpu
@pytest.mark.parametrize(
    "bad_key", ["missing", "extra", "embed", "q", "o", "tie", "index", "duplicate"]
)
def test_malformed_checkpoint(tmp_path, bad_key):
    hf = dense_checkpoint(tmp_path, sharded=False)
    file = tmp_path / "model.safetensors"
    weights = load_file(file)
    embed = "model.embed_tokens.weight"
    if bad_key == "missing":
        del weights["model.layers.0.self_attn.o_proj.bias"]
    elif bad_key == "extra":
        weights["unexpected"] = torch.ones(1)
    elif bad_key == "embed":
        weights[embed] = torch.zeros(36, 32)
    elif bad_key in ("q", "o"):
        weights[f"model.layers.0.self_attn.{bad_key}_proj.weight"] = torch.zeros(32, 1)
    elif bad_key == "tie":
        hf.config.tie_word_embeddings = True
        hf.config.save_pretrained(tmp_path)
        weights["lm_head.weight"] = weights[embed].clone()
        weights["lm_head.weight"][-1, 0] += 0.00001
    elif bad_key == "index":
        index = {"weight_map": {"wrong": file.name}}
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    elif bad_key == "duplicate":
        save_file({embed: weights[embed]}, tmp_path / "other.safetensors")
    if bad_key not in ("index", "duplicate"):
        save_file(weights, tmp_path / "new.safetensors")
        (tmp_path / "new.safetensors").replace(file)
    with pytest.raises(
        ValueError, match="Missing|Unexpected|Shape mismatch|differ|index|Duplicate"
    ):
        loader.load_model(str(tmp_path), torch.device("cpu"), torch.bfloat16, 32)


@pytest.mark.cpu
def test_hf_moe_expert_partition_and_logits(tmp_path):
    cfg = Qwen3MoeConfig(
        **tiny_config(), moe_intermediate_size=16, num_experts=4, num_experts_per_tok=2
    )
    torch.manual_seed(19)
    model = Qwen3MoeForCausalLM(cfg).eval()
    model.save_pretrained(tmp_path, max_shard_size="12KB")
    replica = Qwen3MoeForCausalLM(cfg).eval()
    loader.load_moe_weights(
        str(tmp_path), replica.state_dict(), num_experts=4, expert_ids=list(range(4))
    )
    ids = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        torch.testing.assert_close(
            model(ids).logits, replica(ids).logits, atol=0, rtol=0
        )
    for rank in (0, 1):
        local = {}
        expected = {}
        for key, param in model.state_dict().items():
            value = param
            if key.endswith("experts.gate_up_proj"):
                gate, up = param[[3, 1]].chunk(2, dim=1)
                value = torch.cat([x.chunk(2, dim=1)[rank] for x in (gate, up)], dim=1)
            elif key.endswith("experts.down_proj"):
                value = param[[3, 1]].chunk(2, dim=2)[rank]
            local[key] = torch.empty_like(value)
            expected[key] = value
        loader.load_moe_weights(
            str(tmp_path),
            local,
            num_experts=4,
            expert_ids=[3, 1],
            tp_rank=rank,
            tp_size=2,
        )
        for key, tensor in local.items():
            assert torch.equal(tensor, expected[key]), key
