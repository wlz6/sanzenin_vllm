import json
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoConfig

from layers.embedding import ParallelLMHead, VocabParallelEmbedding
from layers.linear import (
    MergedColumnParallelLinear,
    QKVColumnParallelLinear,
    RowParallelLinear,
)
from models.qwen3 import Qwen3ForCausalLM


def build_model(
    model_path: str,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    max_model_len: int = 4096,
) -> Qwen3ForCausalLM:

    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    if config.model_type != "qwen3":
        raise ValueError(f"Only dense Qwen3 is supported, got {config.model_type}")
    if not 1 < max_model_len <= config.max_position_embeddings:
        raise ValueError("max_model_len is outside the model context limit")
    if (
        getattr(config, "use_sliding_window", False)
        or getattr(config, "sliding_window", None) is not None
    ):
        raise NotImplementedError("Sliding-window attention is not supported")
    if config.hidden_act != "silu":
        raise NotImplementedError("Only SiLU MLP is supported")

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
                o_bias=config.attention_bias,
                tie_word_embeddings=config.tie_word_embeddings,
            )

    finally:
        # 无论如何甚至return finally后面的内容一定会执行
        torch.set_default_dtype(old_dtype)

    return model


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate checkpoint keys: {key}")
        result[key] = value
    return result


def _checkpoint_files(model_path: str) -> dict[str, Path]:
    """Validate the index against actual shard headers before reading any data."""
    root = Path(model_path)
    indexes = list(root.glob("*.safetensors.index.json"))
    if len(indexes) > 1:
        raise ValueError("Multiple safetensors indexes")
    if indexes:
        index = json.loads(indexes[0].read_text(), object_pairs_hook=_unique_keys)
        weight_map = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("Invalid safetensors weight_map")
        for filename in weight_map.values():
            if (
                not isinstance(filename, str)
                or Path(filename).name != filename
                or not filename.endswith(".safetensors")
            ):
                raise ValueError(f"Invalid shard name: {filename}")
        files = sorted({root / name for name in weight_map.values()})
    else:
        files = sorted(root.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(model_path)
    result = {}
    for path in files:
        with safe_open(path, framework="pt", device="cpu") as shard:
            for key in shard.keys():  # noqa: SIM118 - safe_open is not iterable
                if key in result:
                    raise ValueError(f"Duplicate checkpoint keys: {key}")
                result[key] = path
    if indexes and {k: path.name for k, path in result.items()} != weight_map:
        raise ValueError("Safetensors index does not match shard keys")
    return result


def read_weights(model_path: str) -> dict[str, torch.Tensor]:
    """Eager compatibility helper. The inference loader streams directly into buffers."""
    weights = {}
    for path in dict.fromkeys(_checkpoint_files(model_path).values()):
        with safe_open(path, framework="pt", device="cpu") as shard:
            for key in shard.keys():  # noqa: SIM118 - safe_open is not iterable
                weights[key] = shard.get_tensor(key)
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

        if "lm_head.weight" in weights and not torch.equal(
            weights["lm_head.weight"], embedding
        ):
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

    _stream_weights(model_path, _dense_shards(model), model._tie_word_embeddings)
    return model


@dataclass(frozen=True)
class _Shard:
    shape: tuple[int, ...]  # full checkpoint shape, including non-local dimensions
    target: torch.Tensor | None
    index: tuple[slice, ...] = (slice(None),)


def _tp_shard(target: torch.Tensor, dim: int, rank: int, size: int) -> _Shard:
    shape = list(target.shape)
    width = shape[dim]
    shape[dim] *= size
    index = [slice(None)] * target.ndim
    index[dim] = slice(rank * width, (rank + 1) * width)
    return _Shard(tuple(shape), target, tuple(index))


def _dense_shards(model: Qwen3ForCausalLM) -> dict[str, _Shard]:
    plan = {}
    for key, layer, param in model.named_weights():
        if isinstance(layer, (VocabParallelEmbedding, ParallelLMHead)):
            start = layer._vocab_start_index
            rows = max(0, min(layer._org_vocab_size - start, param.size(0)))
            param[rows:].zero_()
            plan[key] = _Shard(
                (layer._org_vocab_size, param.size(1)),
                param[:rows],
                (slice(start, start + rows),),
            )
        elif isinstance(layer, MergedColumnParallelLinear):
            prefix, _, suffix = key.rsplit(".", 2)
            names = (
                ("q", "k", "v")
                if isinstance(layer, QKVColumnParallelLinear)
                else ("gate", "up")
            )
            parts = param.split(layer._local_output_sizes, dim=0)
            for name, target in zip(names, parts, strict=True):
                plan[f"{prefix}.{name}_proj.{suffix}"] = _tp_shard(
                    target, 0, layer._tp_rank, layer._tp_size
                )
        elif isinstance(layer, RowParallelLinear) and key.endswith(".weight"):
            plan[key] = _tp_shard(param, 1, layer._tp_rank, layer._tp_size)
        else:
            plan[key] = _Shard(tuple(param.shape), param)
    return plan


def _check_tied(files: dict[str, Path], spec: _Shard) -> None:
    # Compare original values before any dtype conversion. Bound the working set
    # even for checkpoints that serialize both copies of the vocabulary.
    shape = spec.shape
    embed, head = "model.embed_tokens.weight", "lm_head.weight"
    with (
        safe_open(files[embed], framework="pt") as a,
        safe_open(files[head], framework="pt") as b,
    ):
        left, right = a.get_slice(embed), b.get_slice(head)
        if tuple(left.get_shape()) != shape or tuple(right.get_shape()) != shape:
            raise ValueError("Shape mismatch for tied embedding")
        first, end, _ = spec.index[0].indices(shape[0])
        for start in range(first, end, 1024):
            rows = slice(start, min(start + 1024, end))
            if not torch.equal(left[rows], right[rows]):
                raise ValueError("Tied embedding weights differ")


@torch.no_grad()
def _stream_weights(model_path: str, plan: dict[str, _Shard], tied: bool) -> None:
    files = _checkpoint_files(model_path)
    if tied:
        head = plan.pop("lm_head.weight")
        if "lm_head.weight" in files:
            if "model.embed_tokens.weight" not in files:
                raise ValueError("Missing key: model.embed_tokens.weight")
            _check_tied(files, head)
            del files["lm_head.weight"]
    missing = plan.keys() - files.keys()
    extra = files.keys() - plan.keys()
    if missing or extra:
        raise ValueError(
            f"Missing keys: {sorted(missing)}. Unexpected keys: {sorted(extra)}"
        )

    # Close mappings between layers, even when one file contains the whole
    # checkpoint. Otherwise resident mmap pages can grow with model size.
    by_layer: dict[tuple[Path, str], list[str]] = {}
    for key, path in files.items():
        layer = ".".join(key.split(".", 3)[:3])
        by_layer.setdefault((path, layer), []).append(key)
    for (path, _), keys in by_layer.items():
        with safe_open(path, framework="pt", device="cpu") as shard:
            for key in keys:
                spec = plan[key]
                source = shard.get_slice(key)
                shape = tuple(source.get_shape())
                if shape != spec.shape:
                    raise ValueError(
                        f"Shape mismatch for {key}: expected {spec.shape}, got {shape}"
                    )
                if spec.target is not None and spec.target.numel():
                    spec.target.copy_(source[spec.index])


def load_moe_weights(
    model_path: str,
    parameters: dict[str, torch.Tensor],
    *,
    num_experts: int,
    expert_ids: list[int],
    tp_rank: int = 0,
    tp_size: int = 1,
    tie_word_embeddings: bool = False,
) -> None:
    """Stream HF per-expert Qwen3-MoE files into local stacked expert buffers.

    parameters uses HF state_dict names. Expert rows follow expert_ids order,
    with intermediate channels sharded across TP. Other weights are replicated.
    This is a weight adapter independent of routing and execution.
    """
    if not 0 <= tp_rank < tp_size or num_experts <= 0:
        raise ValueError("Invalid parallel layout")
    local = {expert: i for i, expert in enumerate(expert_ids)}
    if len(local) != len(expert_ids) or any(e not in range(num_experts) for e in local):
        raise ValueError("Invalid expert_ids")
    if (
        tie_word_embeddings
        and parameters["lm_head.weight"].data_ptr()
        != parameters["model.embed_tokens.weight"].data_ptr()
    ):
        raise ValueError("Tied embedding buffers must share storage")
    plan = {}
    for key, param in parameters.items():
        if ".experts." not in key:
            plan[key] = _Shard(tuple(param.shape), param)
            continue
        prefix, projection = key.rsplit(".", 1)
        if param.ndim != 3 or param.size(0) != len(local):
            raise ValueError(f"Invalid local expert shape for {key}")
        if projection == "gate_up_proj" and param.size(1) % 2 == 0:
            parts = zip(("gate", "up"), param.chunk(2, dim=1), strict=True)
            dim = 0
        elif projection == "down_proj":
            parts = [("down", param)]
            dim = 1
        else:
            raise ValueError(f"Unsupported expert layout: {key}")
        for name, part in parts:
            shape = list(part.shape[1:])
            shape[dim] *= tp_size
            for expert in range(num_experts):
                source = f"{prefix}.{expert}.{name}_proj.weight"
                if expert in local:
                    plan[source] = _tp_shard(part[local[expert]], dim, tp_rank, tp_size)
                else:
                    plan[source] = _Shard(tuple(shape), None)
    _stream_weights(model_path, plan, tie_word_embeddings)
