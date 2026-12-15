import torch
import triton
import triton.language as tl


@triton.jit
def store_kvcache_kernel(
    k_ptr,
    v_ptr,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    k_stride,
    v_stride,
    CAPACITY: tl.constexpr,
    D: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    token_id = tl.program_id(0)
    slot = tl.load(slot_mapping_ptr + token_id)
    offsets = tl.arange(0, BLOCK_SIZE)  # 要求为2的幂
    mask = (offsets < D) & (slot >= 0) & (slot < CAPACITY)
    cache_offsets = offsets + slot.to(tl.int64) * D
    k_offsets = token_id * k_stride + offsets
    v_offsets = token_id * v_stride + offsets
    key = tl.load(k_ptr + k_offsets, mask=mask)
    value = tl.load(v_ptr + v_offsets, mask=mask)
    tl.store(k_cache_ptr + cache_offsets, key, mask=mask)
    tl.store(v_cache_ptr + cache_offsets, value, mask=mask)


class KVCache:
    def __init__(
        self,
        num_layers: int,
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ):
        if min(num_layers, num_blocks, block_size, num_kv_heads, head_dim) <= 0:
            raise ValueError("KV cache dimensions must be positive")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim

        self.cache = torch.empty(
            2,
            num_layers,
            num_blocks,
            block_size,
            num_kv_heads,
            head_dim,
            dtype=dtype,
            device=device,
        )

    def get_k_cache(self, layer_id):
        return self.cache[0][layer_id]

    def get_v_cache(self, layer_id):
        return self.cache[1][layer_id]  # return view 类似于引用

    def store(
        self, layer_id, k: torch.Tensor, v: torch.Tensor, slot_mapping
    ):  # 这里k,v的形状:[num_tokens,num_kv_heads,head_dim]
        if not 0 <= layer_id < self.cache.shape[1]:
            raise IndexError("Invalid KV cache layer")
        if k.ndim != 3 or k.shape != v.shape or k.shape[1:] != (self.num_kv_heads, self.head_dim):
            raise ValueError("Invalid K/V shape")
        if k.device != self.cache.device or v.device != self.cache.device or slot_mapping.device != self.cache.device:
            raise ValueError("K/V and slot mapping must be on cache device")
        if k.dtype != self.cache.dtype or v.dtype != self.cache.dtype:
            raise ValueError("K/V dtype must match cache")
        if slot_mapping.ndim != 1 or slot_mapping.numel() != k.shape[0] or slot_mapping.dtype not in (torch.int32, torch.int64):
            raise ValueError("Invalid slot mapping")
        # Preserve the fast path for fused QKV slices with contiguous inner dimensions.
        if k.stride(-1) != 1 or k.stride(-2) != self.head_dim:
            k = k.contiguous()
        if v.stride(-1) != 1 or v.stride(-2) != self.head_dim:
            v = v.contiguous()
        slot_mapping = slot_mapping.contiguous()
        num_tokens = k.shape[0]
        if num_tokens == 0:
            return
        D = self.head_dim * self.num_kv_heads
        BLOCK_SIZE = triton.next_power_of_2(D)
        grid = (num_tokens,)
        k_cache = self.get_k_cache(layer_id)
        v_cache = self.get_v_cache(layer_id)
        store_kvcache_kernel[grid](
            k,
            v,
            k_cache,
            v_cache,
            slot_mapping,
            k.stride(0),
            v.stride(0),
            self.num_blocks * self.block_size,
            D,  # pyright: ignore[reportArgumentType]
            BLOCK_SIZE,
        )
