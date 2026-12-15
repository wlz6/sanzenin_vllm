"""High-level text generation and checkpoint loading for dense Qwen3."""
from __future__ import annotations

from math import ceil
from pathlib import Path

import torch
import torch.distributed as dist
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoTokenizer, GenerationConfig

from engine.llm_engine import LLMEngine
from engine.sequence import SamplingParams
from layers.kv_cache import KVCache
from utils.distributed import get_tp_group, get_tp_size
from utils.weight_loader import load_model


def resolve_model_path(model: str, *, revision: str | None = None,
                       local_files_only: bool = False) -> str:
    path = Path(model).expanduser()
    if path.is_dir():
        return str(path.resolve())
    if path.is_absolute() or model.startswith(("./", "../", "~")):
        raise FileNotFoundError(path)
    return snapshot_download(
        repo_id=model, revision=revision, local_files_only=local_files_only,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"],
    )


def kv_block_bytes(num_layers: int, block_size: int, local_kv_heads: int,
                   head_dim: int, dtype: torch.dtype) -> int:
    if min(num_layers, block_size, local_kv_heads, head_dim) <= 0:
        raise ValueError("KV dimensions must be positive")
    return 2 * num_layers * block_size * local_kv_heads * head_dim * torch.empty((), dtype=dtype).element_size()


def plan_num_blocks(*, free_bytes: int, total_bytes: int, block_bytes: int,
                    memory_utilization: float, reserve_bytes: int,
                    block_size: int, max_model_len: int, max_num_seqs: int,
                    num_blocks: int | None = None) -> int:
    """Conservative post-weight-load budget; cap automatic allocation by workload."""
    if not 0 < memory_utilization <= 1 or reserve_bytes < 0:
        raise ValueError("Invalid memory budget")
    if not 0 <= free_bytes <= total_bytes or min(block_bytes, block_size, max_model_len, max_num_seqs) <= 0:
        raise ValueError("Invalid memory or workload dimensions")
    usable = max(0, min(free_bytes - reserve_bytes,
                        int(total_bytes * memory_utilization) - (total_bytes - free_bytes)))
    available = usable // block_bytes
    minimum = ceil(max_model_len / block_size)
    desired = max_num_seqs * minimum if num_blocks is None else num_blocks
    if num_blocks is not None and num_blocks > available:
        raise ValueError(f"Requested {num_blocks} KV blocks, only {available} fit memory budget")
    result = min(desired, available)
    if result < minimum:
        raise ValueError(f"KV budget fits {result} blocks, need {minimum} for one max-length request")
    return result


def _eos_ids(config, tokenizer, path: str) -> set[int]:
    try:
        generation_config = GenerationConfig.from_pretrained(path, local_files_only=True)
        eos = generation_config.eos_token_id
    except OSError:
        eos = config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id
    if eos is None:
        return set()
    return {eos} if isinstance(eos, int) else set(eos)


class LLM:
    """Offline synchronous frontend. All TP ranks must call with identical inputs."""

    def __init__(self, engine: LLMEngine, tokenizer, model_path: str):
        self.engine = engine
        self.tokenizer = tokenizer
        self.model_path = model_path

    @classmethod
    def from_pretrained(
        cls, model: str = "Qwen/Qwen3-0.6B", *,
        device: torch.device | str = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        max_model_len: int = 2048,
        max_num_seqs: int = 4,
        max_num_batched_tokens: int = 512,
        block_size: int = 16,
        memory_utilization: float = 0.85,
        reserve_bytes: int = 1024**3,
        num_blocks: int | None = None,
        revision: str | None = None,
        local_files_only: bool = False,
    ) -> LLM:
        device = torch.device(device)
        if device.type != "cuda" or not torch.cuda.is_available():
            raise ValueError("Paged inference requires CUDA")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        if dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("Paged inference supports FP16 and BF16")
        if min(max_num_seqs, max_num_batched_tokens, block_size) <= 0:
            raise ValueError("Invalid scheduler or block dimensions")
        if not 0 < memory_utilization <= 1 or reserve_bytes < 0:
            raise ValueError("Invalid memory budget")
        path = resolve_model_path(model, revision=revision, local_files_only=local_files_only)
        config = AutoConfig.from_pretrained(path, local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        tp = get_tp_size()
        if config.model_type != "qwen3":
            raise ValueError("Only dense Qwen3 checkpoints are supported")
        if config.num_key_value_heads % tp or config.num_attention_heads % tp or config.intermediate_size % tp:
            raise ValueError("Model heads and intermediate size must divide TP size")
        with torch.cuda.device(device):
            if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
                raise ValueError("Current GPU does not support BF16")
            model_obj = load_model(path, device, dtype, max_model_len)
            # The budget is measured after weights and RoPE buffers are allocated.
            torch.cuda.empty_cache()
            free, total = torch.cuda.mem_get_info(device)
            local_heads = config.num_key_value_heads // tp
            block_bytes = kv_block_bytes(config.num_hidden_layers, block_size, local_heads, config.head_dim, dtype)
            # All ranks need the same pool size. Reduce the available byte budget before
            # validating explicit/automatic capacities to avoid rank-local divergence.
            usable = max(0, min(free - reserve_bytes,
                                 int(total * memory_utilization) - (total - free)))
            if tp > 1:
                shared = torch.tensor([usable], dtype=torch.long, device=device)
                dist.all_reduce(shared, op=dist.ReduceOp.MIN, group=get_tp_group())
                usable = int(shared.item())
            blocks = plan_num_blocks(
                free_bytes=usable, total_bytes=usable, block_bytes=block_bytes,
                memory_utilization=1., reserve_bytes=0, block_size=block_size,
                max_model_len=max_model_len, max_num_seqs=max_num_seqs, num_blocks=num_blocks,
            )
            cache = KVCache(config.num_hidden_layers, blocks, block_size, local_heads,
                            config.head_dim, dtype, device)
        engine = LLMEngine(model_obj, cache, max_num_seqs=max_num_seqs,
                           max_num_batched_tokens=max_num_batched_tokens,
                           max_model_len=max_model_len, eos_token_ids=_eos_ids(config, tokenizer, path))
        return cls(engine, tokenizer, path)

    def encode(self, prompt: str) -> list[int]:
        return list(self.tokenizer.encode(prompt, add_special_tokens=False))

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool = True) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)

    def generate(self, prompts: list[str], sampling_params: SamplingParams | None = None) -> list[str]:
        return [self.decode(ids) for ids in self.engine.generate(
            [self.encode(prompt) for prompt in prompts], sampling_params)]

    def chat(self, conversations: list[list[dict[str, str]]],
             sampling_params: SamplingParams | None = None, *, enable_thinking: bool = False) -> list[str]:
        prompts = [self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking,
        ) for messages in conversations]
        return self.generate(prompts, sampling_params)
