import torch
import torch.distributed as dist
import torch.nn.functional as F

from layers.base import StateLessOP
from utils.distributed import get_tp_group, get_tp_rank, get_tp_size


class Sampler(StateLessOP):
    def __init__(self) -> None:
        super().__init__()

    def forward(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        top_ks: torch.Tensor | None = None,
        top_ps: torch.Tensor | None = None,
    ) -> torch.Tensor:
        logits = logits.float()  # shape [batch_size,vocab_size]
        greedy_tokens = logits.argmax(dim=-1)  # 获得最大值下标
        greedy_mask = temperatures == 0
        safe_temperatures = torch.where(
            greedy_mask, 1.0, temperatures
        )  # 防止除以0 temperature为0为贪心
        logits = logits - logits.amax(dim=-1, keepdim=True)
        logits = logits / safe_temperatures[:, None]

        sorted_indices = None  # 每个位置原来的下标

        if top_ks is not None or top_ps is not None:
            logits, sorted_indices = torch.sort(logits, dim=-1, descending=True)

        if top_ks is not None:
            vocab_size = logits.size(-1)  # -1是不截断

            top_ks = torch.where(top_ks == -1, vocab_size, top_ks)
            positions = torch.arange(vocab_size, device=logits.device)
            top_k_mask = positions[None, :] >= top_ks[:, None]
            logits = logits.masked_fill(top_k_mask, -float("inf"))

        probs = F.softmax(logits, dim=-1)
        if top_ps is not None:
            cumulative_probs = probs.cumsum(dim=-1)  # 前缀和

            previous_probs = torch.cat(
                [
                    torch.zeros_like(probs[:, :1]),
                    cumulative_probs[:, :-1],
                ],
                dim=-1,
            )

            top_p_mask = (previous_probs >= top_ps[:, None]) & (top_ps[:, None] < 1.0)

            probs = probs.masked_fill(top_p_mask, 0.0)

            probs = probs / probs.sum(
                dim=-1,
                keepdim=True,
            )
        noise = torch.empty_like(probs).exponential_(
            1.0
        )  # 每个元素为指数分布随机数,等价于softmax随机选择
        sampled_tokens = (probs / noise.clamp_min_(1e-10)).argmax(dim=-1)

        # Map sorted positions back to the original vocabulary token IDs.
        if sorted_indices is not None:
            sampled_tokens = sorted_indices.gather(
                dim=-1,
                index=sampled_tokens[:, None],
            ).squeeze(-1)  # 查表找原来下标,要求shape一致

        return torch.where(greedy_mask, greedy_tokens, sampled_tokens)


@torch.inference_mode(False)
def tp_all_gather_logits(
    local_logits: torch.Tensor,
    vocab_size: int,
) -> torch.Tensor:

    tp_size = get_tp_size()
    if tp_size == 1:
        return local_logits[..., :vocab_size]  # 最后一维可能会padding

    local_logits = local_logits.contiguous()
    gathered = [torch.empty_like(local_logits) for _ in range(tp_size)]
    dist.all_gather(
        gathered, local_logits, group=get_tp_group()
    )  # 按顺序将每个进程上的local_logits塞入列表
    logits = torch.cat(gathered, dim=-1)

    return logits[..., :vocab_size]


@torch.inference_mode(False)
def tp_gather_logits(
    local_logits: torch.Tensor, vocab_size: int
) -> torch.Tensor | None:
    """Gather to rank zero where supported. Never probe a live group by failing a collective."""
    group = get_tp_group()
    if get_tp_size() == 1 or dist.get_backend(group) != "gloo":
        return tp_all_gather_logits(local_logits, vocab_size)
    dst = 0 if group is None else dist.get_global_rank(group, 0)
    local = local_logits.contiguous()
    outputs = (
        [torch.empty_like(local) for _ in range(get_tp_size())]
        if get_tp_rank() == 0
        else None
    )
    dist.gather(local, outputs, dst=dst, group=group)
    if outputs is None:
        return None
    return torch.cat(outputs, dim=-1)[..., :vocab_size]


@torch.inference_mode(False)
def tp_greedy_tokens(
    local_logits: torch.Tensor, vocab_size: int
) -> torch.Tensor | None:
    """Gather one score and global ID per row and rank, independent of vocab size."""
    if get_tp_size() == 1:
        return local_logits[..., :vocab_size].argmax(dim=-1)
    batch, width = local_logits.shape
    start = get_tp_rank() * width
    valid = min(width, vocab_size - start)
    if valid > 0:
        scores, ids = local_logits[:, :valid].max(dim=-1)
        ids.add_(start)
    else:
        scores = local_logits.new_full((batch,), -torch.inf)
        ids = torch.full(
            (batch,), vocab_size, dtype=torch.long, device=local_logits.device
        )
    size = get_tp_size()
    values = [torch.empty_like(scores) for _ in range(size)]
    indices = [torch.empty_like(ids) for _ in range(size)]
    dist.all_gather(values, scores, group=get_tp_group())
    dist.all_gather(indices, ids, group=get_tp_group())
    if get_tp_rank() != 0:
        return None
    # max/argmax select the first tied index. Contiguous vocab partitions
    # make this the smallest valid global token, even if all scores are -inf.
    ranks = torch.stack(values).argmax(dim=0, keepdim=True)
    return torch.stack(indices).gather(0, ranks).squeeze(0)
