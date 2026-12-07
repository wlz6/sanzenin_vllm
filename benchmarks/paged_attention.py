import argparse
from functools import partial
from statistics import median, quantiles

import torch
import torch.nn.functional as F

from kernels.paged_attention import paged_decode_attention, paged_prefill_attention
from tests.reference import assert_fp32_close, causal_gqa_reference, pack_kv_pages


def measure_ms(run, warmup, samples, iterations):
    for _ in range(warmup):
        run()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(samples):
        start.record()
        for _ in range(iterations):
            run()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) / iterations)
    deciles = quantiles(times, n=10, method="inclusive")
    return median(times), deciles[0], deciles[-1]


def benchmark_case(mode, batch_size, query_len, kv_len, dtype, args):
    q_heads, kv_heads, head_dim, page_size = 8, 2, 64, 16
    generator = torch.Generator(device="cuda").manual_seed(0)
    q = torch.randn((batch_size, query_len, q_heads, head_dim), device="cuda", dtype=dtype, generator=generator)
    k = torch.randn((batch_size, kv_len, kv_heads, head_dim), device="cuda", dtype=dtype, generator=generator)
    v = torch.randn(k.shape, device="cuda", dtype=dtype, generator=generator)
    k_cache, v_cache, blocks = pack_kv_pages(list(k), list(v), page_size)
    flat_q = q.flatten(0, 1)
    if mode == "decode":
        lengths = torch.full((batch_size,), kv_len, dtype=torch.int32, device="cuda")
        paged = partial(paged_decode_attention, flat_q, k_cache, v_cache, lengths, blocks, kv_len)
    else:
        offsets = torch.arange(batch_size + 1, dtype=torch.int32, device="cuda")
        paged = partial(
            paged_prefill_attention, flat_q, k_cache, v_cache,
            offsets * query_len, offsets * kv_len, blocks, query_len,
        )

    # PyTorch SDPA 接收预先组织好的 dense Q/K/V，计时不含构建分页或展开 GQA。
    group_size = q_heads // kv_heads
    q_dense = q.transpose(1, 2).contiguous()
    k_dense = k.repeat_interleave(group_size, dim=2).transpose(1, 2).contiguous()
    v_dense = v.repeat_interleave(group_size, dim=2).transpose(1, 2).contiguous()
    mask = None
    if mode == "chunked-prefill":
        query_pos = torch.arange(kv_len - query_len, kv_len, device="cuda")
        key_pos = torch.arange(kv_len, device="cuda")
        mask = key_pos[None, :] <= query_pos[:, None]
    dense = partial(F.scaled_dot_product_attention, q_dense, k_dense, v_dense,
                    attn_mask=mask, is_causal=mode == "prefill")

    expected = torch.cat([causal_gqa_reference(qi, ki, vi) for qi, ki, vi in zip(q, k, v, strict=True)])
    paged_out = paged()
    dense_out = dense().transpose(1, 2).reshape(flat_q.shape)
    dtype_name = "fp16" if dtype == torch.float16 else "bf16"
    print(f"{mode} {dtype_name} batch={batch_size} q={query_len} kv={kv_len}")
    for name, run, out in [("Triton paged", paged, paged_out), ("PyTorch dense SDPA", dense, dense_out)]:
        assert_fp32_close(out, expected)
        error = (out.float() - expected).abs()
        p50, p10, p90 = measure_ms(run, args.warmup, args.samples, args.iterations)
        print(f"  {name:<18} median {p50:.4f} ms  p10–p90 [{p10:.4f}, {p90:.4f}] ms"
              f"  FP32 abs error max {error.max().item():.3e}, mean {error.mean().item():.3e}")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description="Paged attention versus dense PyTorch SDPA on one GPU")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=30)
    args = parser.parse_args()
    if args.warmup < 1 or args.samples < 2 or args.iterations < 1:
        parser.error("warmup and iterations must be positive, samples must be at least two")
    if not torch.cuda.is_available():
        parser.error("requires a visible CUDA GPU")

    print(f"{torch.cuda.get_device_name()} | PyTorch {torch.__version__} | heads=8/2 dim=64 page=16")
    print(f"CUDA Event warmup={args.warmup} samples={args.samples} calls/sample={args.iterations}")
    for dtype in (torch.float16, torch.bfloat16):
        if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            print("Skipping BF16 because the CUDA GPU does not support it")
            continue
        benchmark_case("prefill", 2, 256, 256, dtype, args)
        benchmark_case("chunked-prefill", 2, 128, 1024, dtype, args)
        benchmark_case("decode", 4, 1, 512, dtype, args)
        benchmark_case("decode", 4, 1, 2048, dtype, args)


if __name__ == "__main__":
    main()
