import torch
import triton
import triton.language as tl

from layers import kv_cache


@triton.jit
def paged_prefill_attention_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    o_ptr,
    cu_seqlens_q_ptr,
    cu_seqlens_k_ptr,
    block_tables_ptr,
    q_stride_t,
    q_stride_h,
    q_stride_d,
    o_stride_t,
    o_stride_h,
    o_stride_d,
    block_table_stride,
    scale,
    NUM_KV_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,  # num_head/num_kv_heads 多少个Q共享一个KV
    HEAD_DIM: tl.constexpr,
    CACHE_BLOCK_SIZE: tl.constexpr,  # 一个CacheBlock能存多少token
    BLOCK_M: tl.constexpr,  # 一个Program 计算的Q上限
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)  # 负责第几个token块
    pid_h = tl.program_id(1)  # 负责第几个query head
    pid_b = tl.program_id(2)  # 负责第几个请求
    KV_TOKEN_STRIDE: tl.constexpr = NUM_KV_HEADS * HEAD_DIM
    q_start = tl.load(cu_seqlens_q_ptr + pid_b)
    q_end = tl.load(cu_seqlens_q_ptr + pid_b + 1)

    k_start = tl.load(cu_seqlens_k_ptr + pid_b)
    k_end = tl.load(cu_seqlens_k_ptr + pid_b + 1)
    seq_len_q = q_end - q_start  # 左闭右开
    seq_len_k = k_end - k_start
    if BLOCK_M * pid_m < seq_len_q:
        prefix_len = seq_len_k - seq_len_q
        kv_head_id = pid_h // GROUP_SIZE
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        global_m = offs_m + q_start
        q_positions = prefix_len + offs_m  # 在完整序列中的逻辑位置
        q_offsets = (
            global_m[:, None].to(tl.int64) * q_stride_t  # token 起始位置,列向量
            + pid_h * q_stride_h  # head所在位置
            + offs_d[None, :] * q_stride_d  # 行向量
        )
        q = tl.load(q_ptr + q_offsets, mask=offs_m[:, None] < seq_len_q, other=0)

        max = tl.full((BLOCK_M,), -float("inf"), tl.float32)
        sum = tl.zeros((BLOCK_M,), tl.float32)
        acc = tl.zeros((BLOCK_M, HEAD_DIM), tl.float32)  # 寄存器

        end_n = tl.minimum(seq_len_k, prefix_len + (pid_m + 1) * BLOCK_M)

        for start_n in range(0, end_n, BLOCK_N):  # 每次读取一个token块
            offs_n = start_n + tl.arange(0, BLOCK_N)  # 要搬的token编号
            logical_block_ids = offs_n // CACHE_BLOCK_SIZE
            block_offsets = offs_n % CACHE_BLOCK_SIZE
            # table的shape [batch_size(请求数),max_num_blocks(请求最多使用了几个块)]
            physical_block_ids = tl.load(
                block_tables_ptr
                + pid_b * block_table_stride  # 第几个请求
                + logical_block_ids,  # 找到在这个请求中的具体编号
                mask=offs_n < seq_len_k,
                other=0,
            )
            slots = (
                physical_block_ids.to(tl.int64) * CACHE_BLOCK_SIZE + block_offsets
            )  # 在整个KV Cache中的位置
            # k cache shape [num_blocks,num_tokens,num_kv_heads,head_dim]
            kv_offsets = (
                slots[:, None] * KV_TOKEN_STRIDE
                + kv_head_id * HEAD_DIM
                + offs_d[None, :]
            )
            k = tl.load(
                k_cache_ptr + kv_offsets, mask=offs_n[:, None] < seq_len_k, other=0
            )
            v = tl.load(
                v_cache_ptr + kv_offsets, mask=offs_n[:, None] < seq_len_k, other=0
            )
            scores = tl.dot(q, tl.trans(k)) * scale
            mask = (q_positions[:, None] >= offs_n[None, :]) & (
                offs_n[None, :] < seq_len_k
            )
            scores = tl.where(mask, scores, -float("inf"))
            m_new = tl.maximum(max, tl.max(scores, axis=1))

            # [BLOCK_M, BLOCK_N]
            p = tl.exp(scores - m_new[:, None])
            alpha = tl.exp(max - m_new)
            sum = sum * alpha + tl.sum(p, axis=1)  # 沿列求和
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            max = m_new
        o = acc / sum[:, None]
        o_offsets = (
            global_m[:, None].to(tl.int64) * o_stride_t
            + pid_h * o_stride_h
            + offs_d[None, :] * o_stride_d
        )
        tl.store(
            o_ptr + o_offsets,
            o,
            mask=offs_m[:, None] < seq_len_q,
        )


def paged_prefill_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    block_tables: torch.Tensor,
    max_seqlen_q: int,
) -> torch.Tensor:
    # q shape: [num_tokens,num_heads,head_dim]
    num_tokens = q.shape[0]
    num_heads = q.shape[1]
    head_dim = q.shape[2]

    # cache shape: [num_blocks,cache_block_size,num_kv_heads,head_dim]
    cache_block_size = k_cache.shape[1]
    num_kv_heads = k_cache.shape[2]

    batch_size = cu_seqlens_q.numel() - 1
    assert num_heads % num_kv_heads == 0

    assert k_cache.shape == v_cache.shape

    assert k_cache.shape[3] == head_dim

    assert head_dim in (64, 128)

    assert k_cache.is_contiguous()
    assert v_cache.is_contiguous()
    assert block_tables.is_contiguous()

    assert cu_seqlens_q.is_contiguous()
    assert cu_seqlens_k.is_contiguous()

    group_size = num_heads // num_kv_heads
    scale = head_dim**-0.5

    BLOCK_M = 32
    BLOCK_N = 32
    NUM_WARPS = 4

    o = torch.empty(
        q.shape,
        dtype=q.dtype,
        device=q.device,
    )
    if num_tokens == 0:
        return o

    grid = (triton.cdiv(max_seqlen_q, BLOCK_M), num_heads, batch_size)

    paged_prefill_attention_kernel[grid](
        q,
        k_cache,
        v_cache,
        o,
        cu_seqlens_q,
        cu_seqlens_k,
        block_tables,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        o.stride(0),
        o.stride(1),
        o.stride(2),
        block_tables.stride(0),
        scale,
        num_kv_heads,
        group_size,
        head_dim,
        cache_block_size,
        BLOCK_M,
        BLOCK_N,
        num_warps=NUM_WARPS,  # pyright: ignore[reportCallIssue]
    )
    return o


@triton.jit
def paged_decode_reduce_kernel(
    partial_m_ptr,
    partial_l_ptr,
    partial_acc_ptr,
    o_ptr,
    o_stride_t,
    o_stride_h,
    o_stride_d,
    NUM_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)

    offs_s = tl.arange(0, BLOCK_S)
    offs_d = tl.arange(0, HEAD_DIM)

    partial_offset = (pid_b.to(tl.int64) * NUM_HEADS + pid_h) * NUM_SPLITS + offs_s

    max = tl.load(
        partial_m_ptr + partial_offset, mask=offs_s < NUM_SPLITS, other=-float("inf")
    )  # shape : [BLOCK_S]

    sum = tl.load(partial_l_ptr + partial_offset, mask=offs_s < NUM_SPLITS, other=0.0)

    m_new = tl.max(max, axis=0)
    m_new = tl.where(m_new == -float("inf"), 0.0, m_new)  # 防止溢出

    alpha = tl.exp(max - m_new)
    global_sum = tl.sum(sum * alpha, axis=0)
    acc_offsets = partial_offset[:, None] * HEAD_DIM + offs_d[None, :]

    acc = tl.load(
        partial_acc_ptr + acc_offsets, mask=offs_s[:, None] < NUM_SPLITS, other=0
    )

    global_acc = tl.sum(acc * alpha[:, None], axis=0)

    denomanator = tl.where(global_sum > 0, global_sum, 1.0)

    o = global_acc / denomanator

    o_offsets = (
        pid_b.to(tl.int64) * o_stride_t + pid_h * o_stride_h + offs_d * o_stride_d
    )
    tl.store(o_ptr + o_offsets, o)


@triton.jit
def paged_decode_split_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    partial_m_ptr,
    partial_l_ptr,
    partial_acc_ptr,
    context_lens_ptr,
    block_tables_ptr,
    q_stride_t,
    q_stride_h,
    q_stride_d,
    block_table_stride,
    scale,
    NUM_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    CACHE_BLOCK_SIZE: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    SPLIT_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):

    pid_b = tl.program_id(0)  # 负责第几个batch
    pid_h = tl.program_id(1)  # 负责第几个query head
    pid_s = tl.program_id(2)
    KV_TOKEN_STRIDE: tl.constexpr = NUM_KV_HEADS * HEAD_DIM

    kv_head_id = pid_h // GROUP_SIZE

    seq_len_k = tl.load(context_lens_ptr + pid_b)
    split_start = pid_s * SPLIT_SIZE
    split_end = tl.minimum(split_start + SPLIT_SIZE, seq_len_k)

    offs_d = tl.arange(0, HEAD_DIM)

    max = tl.full((), -float("inf"), tl.float32)  # 标量
    sum = tl.full((), 0.0, tl.float32)
    acc = tl.zeros((HEAD_DIM,), tl.float32)

    if split_start < split_end:
        q_offsets = (
            pid_b.to(tl.int64) * q_stride_t + pid_h * q_stride_h + offs_d * q_stride_d
        )  # q shape: [num_tokens,num_heads,head_dim]
        q = tl.load(q_ptr + q_offsets).to(tl.float32)

        for start_n in range(split_start, split_end, BLOCK_N):  # 每次读取一个token块
            offs_n = start_n + tl.arange(0, BLOCK_N)  # 要搬的token编号
            logical_block_ids = offs_n // CACHE_BLOCK_SIZE
            block_offsets = offs_n % CACHE_BLOCK_SIZE
            physical_block_ids = tl.load(
                block_tables_ptr
                + pid_b * block_table_stride  # 第几个请求
                + logical_block_ids,  # 找到在这个请求中的具体编号
                mask=offs_n < split_end,
                other=0,
            )
            slots = (
                physical_block_ids.to(tl.int64) * CACHE_BLOCK_SIZE + block_offsets
            )  # 在整个KV Cache中的位置
            # k cache shape [num_blocks,num_tokens,num_kv_heads,head_dim]
            kv_offsets = (
                slots[:, None] * KV_TOKEN_STRIDE
                + kv_head_id * HEAD_DIM
                + offs_d[None, :]
            )
            k = tl.load(
                k_cache_ptr + kv_offsets, mask=offs_n[:, None] < split_end, other=0
            ).to(tl.float32)
            v = tl.load(
                v_cache_ptr + kv_offsets, mask=offs_n[:, None] < split_end, other=0
            ).to(tl.float32)
            # 这里program中的k shape:[BLOCK_N,head_dim] q shape:[head_dim]
            scores = tl.sum(k * q[None, :], axis=1) * scale  # 对列进行求和
            scores = tl.where(
                offs_n < split_end,
                scores,
                -float("inf"),  # decode 不需要casual mask
            )  # scores: [BLOCK_N]

            m_new = tl.maximum(max, tl.max(scores, axis=0))

            p = tl.exp(scores - m_new)  # p shape:[BLOCK_N]
            alpha = tl.exp(max - m_new)
            sum = sum * alpha + tl.sum(p, axis=0)
            # v shape: [BLOCK_N,head_dim]
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            max = m_new

            # 这里partial_m shape:[batch_size,num_heads,num_splits]
    partial_offset = (pid_b.to(tl.int64) * NUM_HEADS + pid_h) * NUM_SPLITS + pid_s
    # acc shape: [batch_size,num_heads,num_splits,head_dim]
    acc_offset = partial_offset * HEAD_DIM + offs_d
    tl.store(partial_m_ptr + partial_offset, max)
    tl.store(partial_l_ptr + partial_offset, sum)
    tl.store(partial_acc_ptr + acc_offset, acc)


def paged_decode_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_seqlen_k: int,
) -> torch.Tensor:

    batch_size, num_heads, head_dim = q.shape

    cache_block_size = k_cache.shape[1]
    num_kv_heads = k_cache.shape[2]

    assert num_heads % num_kv_heads == 0
    assert k_cache.shape == v_cache.shape
    assert k_cache.shape[3] == head_dim
    assert head_dim in (64, 128)

    assert k_cache.is_contiguous()
    assert v_cache.is_contiguous()
    assert block_tables.is_contiguous()
    assert context_lens.is_contiguous()

    assert context_lens.shape == (batch_size,)
    assert block_tables.shape[0] == batch_size

    assert q.dtype == k_cache.dtype == v_cache.dtype
    assert q.dtype in (torch.float16, torch.bfloat16)

    group_size = num_heads // num_kv_heads
    scale = head_dim**-0.5

    SPLIT_SZIE = 512
    BLOCK_N = 32
    NUM_WARPS = 4

    NUM_SPLITS: int = max(1, triton.cdiv(max_seqlen_k, SPLIT_SZIE))  # pyright: ignore[reportAssignmentType]
    BLOCK_S = triton.next_power_of_2(NUM_SPLITS)

    o = torch.empty(q.shape, dtype=q.dtype, device=q.device)

    if batch_size == 0:
        return o
    partial_shape = (batch_size, num_heads, NUM_SPLITS)
    partial_m = torch.empty(partial_shape, dtype=torch.float32, device=q.device)
    partial_l = torch.empty_like(partial_m)

    partial_acc = torch.empty(
        (*partial_shape, head_dim), dtype=torch.float32, device=q.device
    )

    grid = (
        batch_size,
        num_heads,
        NUM_SPLITS,
    )

    paged_decode_split_kernel[grid](
        q,
        k_cache,
        v_cache,
        partial_m,
        partial_l,
        partial_acc,
        context_lens,
        block_tables,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        block_tables.stride(0),
        scale,
        num_heads,
        num_kv_heads,
        group_size,
        head_dim,
        cache_block_size,
        NUM_SPLITS,
        SPLIT_SZIE,
        BLOCK_N,
        num_warps=NUM_WARPS,  # pyright: ignore[reportCallIssue]
    )
    grid = (batch_size, num_heads)
    paged_decode_reduce_kernel[grid](
        partial_m,
        partial_l,
        partial_acc,
        o,
        o.stride(0),
        o.stride(1),
        o.stride(2),
        num_heads,
        NUM_SPLITS,
        head_dim,
        BLOCK_S,
        num_warps=NUM_WARPS,  # pyright: ignore[reportCallIssue]
    )
    return o
