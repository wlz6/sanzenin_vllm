"""Local checkpoint loading, RoPE, prefix cache and torchrun TP microbenchmarks."""

import argparse
import resource
import time
from statistics import median

import torch
import torch.distributed as dist

from engine.block_manager import BlockManager
from engine.sequence import Sequence
from layers.rotary import RotaryEmbedding
from layers.sampler import tp_all_gather_logits, tp_greedy_tokens


def weights(path, eager):
    from utils.weight_loader import build_model, load_model, merge_weights, read_weights

    device = torch.device("cuda:0")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    if eager:
        model = build_model(path, device, torch.bfloat16, 2048)
        checkpoint = merge_weights(
            read_weights(path), len(model.model.layers), model._tie_word_embeddings
        )
        model.load_state_dict(checkpoint)
    else:
        model = load_model(path, device, torch.bfloat16, 2048)
    torch.cuda.synchronize()
    print(
        f"load={time.perf_counter() - start:.3f}s peak_rss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.1f}MiB "
        f"peak_gpu={torch.cuda.max_memory_allocated() / 2**20:.1f}MiB"
    )


def rope():
    with torch.device("cuda"):
        start = torch.cuda.memory_allocated()
        tables = [RotaryEmbedding(128, 40960) for _ in range(48)]
        all_layers = torch.cuda.memory_allocated() - start
        del tables[1:]
        single = torch.cuda.memory_allocated() - start
        print(
            f"48 tables={all_layers / 2**20}MiB shared={single / 2**20}MiB saved={(all_layers - single) / 2**20}MiB"
        )


def cache():
    manager = BlockManager(16384, 16)
    prompts = [list(range(i, i + 17)) for i in range(256)]
    hits = 0
    steps = 20000
    start = time.perf_counter()
    for i in range(steps):
        seq = Sequence(prompts[i % len(prompts)], 16)
        cached = manager.find_cached_blocks(seq)
        hits += bool(cached)
        if not manager.allocate_with_prefix(seq, cached, 17):
            raise RuntimeError("Insufficient blocks")
        old = seq.num_computed_tokens
        seq.num_computed_tokens = 17
        manager.cache_computed_blocks(seq, old)
        manager.deallocate(seq)
    elapsed = time.perf_counter() - start
    print(
        f"prefix hits={hits}/{steps} ({hits / steps:.2%}) CPU={elapsed / steps * 1e6:.2f}us/request"
    )


@torch.inference_mode()
def sampling(backend):
    import os

    if backend == "nccl":
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(backend)
    try:
        rank, size = dist.get_rank(), dist.get_world_size()
        device = torch.device("cuda" if backend == "nccl" else "cpu")
        batch, vocab = 16, 151935
        width = (vocab + size - 1) // size
        torch.manual_seed(rank)
        local = torch.randn(batch, width, dtype=torch.float32, device=device)
        for mode in ("full", "greedy"):
            durations = []
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
                start_memory = torch.cuda.memory_allocated()
            for i in range(60):
                dist.barrier()
                if device.type == "cuda":
                    torch.cuda.synchronize()
                start = time.perf_counter()
                if mode == "full":
                    logits = tp_all_gather_logits(local, vocab)
                    tokens = logits.argmax(-1) if rank == 0 else None
                    del logits
                    payload = local.numel() * local.element_size()
                else:
                    tokens = tp_greedy_tokens(local, vocab)
                    payload = batch * (local.element_size() + 8)
                if tokens is None:
                    tokens = torch.empty(batch, device=device, dtype=torch.long)
                dist.broadcast(tokens, src=0)
                tokens = tokens.tolist()
                if i >= 10:
                    durations.append(time.perf_counter() - start)
            if mode == "full":
                reference = tokens
            elif tokens != reference:
                raise RuntimeError("Distributed greedy mismatch")
            peak = (
                torch.cuda.max_memory_allocated() - start_memory
                if device.type == "cuda"
                else None
            )
            if rank == 0:
                print(
                    f"{mode} local_payload={payload}B broadcast={batch * 8}B "
                    f"median={median(durations) * 1e6:.1f}us peak_gpu_delta={peak}"
                )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode", choices=("weights", "eager", "rope", "cache", "gloo", "nccl")
    )
    parser.add_argument("--path")
    args = parser.parse_args()
    if args.mode in ("weights", "eager"):
        if not args.path:
            parser.error("provide --path to a local Qwen3 checkpoint")
        weights(args.path, args.mode == "eager")
    elif args.mode == "rope":
        rope()
    elif args.mode == "cache":
        cache()
    else:
        sampling(args.mode)
