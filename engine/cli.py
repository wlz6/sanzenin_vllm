"""Run a checkpoint on one GPU or under torchrun with replicated TP schedulers."""
import argparse

import torch

from engine.llm import LLM
from engine.sequence import SamplingParams
from utils.distributed import destroy_distributed, get_tp_rank, init_distributed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--revision")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--prompt", action="append", required=True)
    parser.add_argument("--chat", action="store_true")
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--dtype", choices=["fp16", "bf16"], default="bf16")
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--max-num-seqs", type=int, default=4)
    parser.add_argument("--max-num-batched-tokens", type=int, default=512)
    parser.add_argument("--memory-utilization", type=float, default=.85)
    parser.add_argument("--num-blocks", type=int)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--top-p", type=float, default=1.)
    args = parser.parse_args()
    device = init_distributed()
    try:
        llm = LLM.from_pretrained(
            args.model, device=device, dtype={"fp16": torch.float16, "bf16": torch.bfloat16}[args.dtype],
            revision=args.revision, local_files_only=args.local_files_only,
            max_model_len=args.max_model_len, max_num_seqs=args.max_num_seqs,
            max_num_batched_tokens=args.max_num_batched_tokens,
            memory_utilization=args.memory_utilization, num_blocks=args.num_blocks)
        params = SamplingParams(temperature=args.temperature, max_tokens=args.max_tokens,
                                top_k=args.top_k, top_p=args.top_p)
        if args.chat:
            results = llm.chat([[{"role": "user", "content": p}] for p in args.prompt],
                               params, enable_thinking=args.thinking)
        else:
            results = llm.generate(args.prompt, params)
        if get_tp_rank() == 0:
            print(f"KV blocks: {llm.engine.block_manager.num_blocks}")
            for prompt, result in zip(args.prompt, results, strict=True):
                print(f"Prompt: {prompt}\nCompletion: {result}\n")
    finally:
        destroy_distributed()


if __name__ == "__main__":
    main()
