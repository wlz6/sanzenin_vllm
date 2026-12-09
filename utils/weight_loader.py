from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoConfig

from models.qwen3 import Qwen3ForCausalLM


def build_model(
    model_path: str,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    max_model_len: int = 4096,
) -> Qwen3ForCausalLM:

    config = AutoConfig.from_pretrained(model_path)

    rope_parameters = getattr(config, "rope_parameters", None)
    if rope_parameters is not None:
        if rope_parameters.get("rope_type", "default") != "default":
            raise NotImplementedError("Only default RoPE is supported")
        rope_theta = rope_parameters["rope_theta"]
    else:
        if getattr(config, "rope_scaling", None) is not None:
            raise NotImplementedError("Only default RoPE is supported")
        rope_theta = config.rope_theta

    old_dtype = torch.get_default_dtype()

    try:
        torch.set_default_dtype(dtype)

        with torch.device(device):  # 进入with作用域后自动或其建立的device
            model = Qwen3ForCausalLM(
                vocab_size=config.vocab_size,
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                num_hidden_layers=config.num_hidden_layers,
                num_heads=config.num_attention_heads,
                num_kv_heads=config.num_key_value_heads,
                max_position_embeddings=min(
                    config.max_position_embeddings,
                    max_model_len,
                ),
                head_dim=config.head_dim,
                rms_norm_eps=config.rms_norm_eps,
                rope_theta=rope_theta,
                qkv_bias=config.attention_bias,
                tie_word_embeddings=config.tie_word_embeddings,
            )

    finally:
        # 无论如何甚至return finally后面的内容一定会执行
        torch.set_default_dtype(old_dtype)

    return model


def read_weights(
    model_path: str,
) -> dict[str, torch.Tensor]:
    weights = {}
    files = sorted(Path(model_path).glob("*.safetensors"))  # 找到权重文件路径

    if not files:
        raise FileNotFoundError(model_path)

    for file in files:
        weights.update(
            load_file(str(file), device="cpu")
        )  # 在cpu上准备完整权重,再让weight_loader切分

    return weights


def merge_weights(
    weights: dict[str, torch.Tensor],
    num_layers: int,
    tie_word_embeddings: bool,
) -> dict[str, torch.Tensor]:

    for i in range(num_layers):
        # 1. 合并 QKV
        prefix = f"model.layers.{i}.self_attn"

        for suffix in ("weight", "bias"):
            q_key = f"{prefix}.q_proj.{suffix}"

            if q_key not in weights:
                continue

            q = weights.pop(q_key)
            k = weights.pop(f"{prefix}.k_proj.{suffix}")
            v = weights.pop(f"{prefix}.v_proj.{suffix}")

            weights[f"{prefix}.qkv_proj.{suffix}"] = torch.cat(
                [q, k, v], dim=0
            )  # 这里按照dim0合并是因为linear的存储为[output_size,intput_size]

        # 2. 合并 Gate / Up
        prefix = f"model.layers.{i}.mlp"

        gate = weights.pop(f"{prefix}.gate_proj.weight")
        up = weights.pop(f"{prefix}.up_proj.weight")

        weights[f"{prefix}.gate_up_proj.weight"] = torch.cat([gate, up], dim=0)

    # 3. 处理共享权重
    if tie_word_embeddings:
        embedding = weights["model.embed_tokens.weight"]

        if "lm_head.weight" in weights:
            if not torch.equal(weights["lm_head.weight"], embedding):
                raise ValueError("Tied embedding weights differ")

        weights["lm_head.weight"] = embedding

    return weights


def load_model(
    model_path: str,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    max_model_len: int = 4096,
) -> Qwen3ForCausalLM:

    model = build_model(
        model_path,
        device,
        dtype,
        max_model_len,
    )

    weights = read_weights(model_path)

    weights = merge_weights(
        weights,
        num_layers=len(model.model.layers),
        tie_word_embeddings=model._tie_word_embeddings,
    )

    model.load_state_dict(weights)

    return model
