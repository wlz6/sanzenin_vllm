import torch


def assert_fp32_close(actual, expected):
    rtol, atol = {
        torch.float32: (1e-5, 2e-6),
        torch.float16: (3e-3, 2e-3),
        torch.bfloat16: (1.5e-2, 1.2e-2),
    }[actual.dtype]
    assert expected.dtype == torch.float32
    torch.testing.assert_close(actual.float(), expected, rtol=rtol, atol=atol)


def rms_norm_reference(x, weight, eps):
    x = x.float()
    return x / (x.square().mean(dim=-1, keepdim=True) + eps).sqrt() * weight.float()


def rope_angles(positions, dim, base):
    exponents = torch.arange(dim // 2, device=positions.device, dtype=torch.float32)
    return positions.float()[:, None] / base ** (exponents * (2 / dim))


def rope_reference(x, angles):
    real, imag = x.float().chunk(2, dim=-1)
    rotated = torch.complex(real, imag) * torch.polar(torch.ones_like(angles), angles)[:, None]
    return torch.cat((rotated.real, rotated.imag), dim=-1)


def causal_gqa_reference(q, k, v):
    """Dense FP32 reference for one request. Queries occupy the suffix of K/V."""
    if k.size(0) == 0:
        return torch.zeros_like(q, dtype=torch.float32)
    group_size = q.size(1) // k.size(1)
    qh = q.float().transpose(0, 1)
    kh = k.float().repeat_interleave(group_size, dim=1).transpose(0, 1)
    vh = v.float().repeat_interleave(group_size, dim=1).transpose(0, 1)
    scores = qh @ kh.transpose(-1, -2) * q.size(-1) ** -0.5
    key_pos = torch.arange(k.size(0), device=q.device)
    query_pos = torch.arange(k.size(0) - q.size(0), k.size(0), device=q.device)
    scores.masked_fill_(key_pos[None, :] > query_pos[:, None], -torch.inf)
    return (scores.softmax(dim=-1) @ vh).transpose(0, 1)


def pack_kv_pages(keys, values, page_size):
    """Place dense requests into shuffled physical pages for kernel-only tests."""
    page_counts = [(k.size(0) + page_size - 1) // page_size for k in keys]
    num_pages = sum(page_counts) + 2
    page_order = torch.randperm(num_pages, generator=torch.Generator().manual_seed(42))
    blocks = torch.full((len(keys), max(page_counts)), -1, dtype=torch.int32)
    shape = (num_pages, page_size, *keys[0].shape[1:])
    k_cache = keys[0].new_full(shape, 19)
    v_cache = values[0].new_full(shape, 23)
    start = 0
    for i, (k, v, num_request_pages) in enumerate(zip(keys, values, page_counts, strict=True)):
        pages = page_order[start : start + num_request_pages]
        blocks[i, :num_request_pages] = pages
        for physical_page, k_part, v_part in zip(pages.tolist(), k.split(page_size), v.split(page_size)):
            k_cache[physical_page, :k_part.size(0)] = k_part
            v_cache[physical_page, :v_part.size(0)] = v_part
        start += num_request_pages
    return k_cache, v_cache, blocks.to(k_cache.device)
