import os
from contextlib import contextmanager
from contextvars import ContextVar

import torch
import torch.distributed as dist

_TP_GROUP: dist.ProcessGroup | None = None


def init_distributed() -> torch.device:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))  # 默认值单卡 为0
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    torch.cuda.set_device(local_rank)  # 将进程绑定到local_rank这张卡上
    device = torch.device("cuda", local_rank)
    if world_size > 1:
        dist.init_process_group(
            backend="nccl", init_method="env://"
        )  # env://表示从环境变量中获取信息
    return device


def get_tp_group() -> dist.ProcessGroup | None:
    return _TP_GROUP


def get_tp_rank() -> int:
    if not dist.is_initialized():
        return 0
    return dist.get_rank(group=_TP_GROUP)


def get_tp_size() -> int:
    if not dist.is_initialized():
        return 1

    return dist.get_world_size(group=_TP_GROUP)


class _ForwardGuard:
    """A failed rank must join the next *status* vote, never the next data reduction."""

    def __init__(self, device: torch.device):
        self.flag = torch.zeros(1, dtype=torch.int32, device=device)
        self.computing = True

    def vote(self, failed: bool) -> None:
        # A failed collective or a peer error must not trigger another vote.
        self.computing = False
        if failed:
            self.flag.fill_(1)
        dist.all_reduce(self.flag, op=dist.ReduceOp.MAX, group=_TP_GROUP)
        if self.flag.item() and not failed:
            raise RuntimeError("Forward failed on another TP rank")


_forward_guard: ContextVar[_ForwardGuard | None] = ContextVar(
    "tp_forward_guard", default=None
)


@contextmanager
def tp_forward_guard(device: torch.device):
    """Coordinate local forward errors before each reduction and before sampling."""
    if get_tp_size() == 1:
        yield
        return
    guard = _ForwardGuard(device)
    token = _forward_guard.set(guard)
    try:
        yield
    except BaseException:
        if guard.computing:
            guard.vote(failed=True)
        raise
    else:
        guard.vote(failed=False)
    finally:
        _forward_guard.reset(token)


def tp_all_reduce(x: torch.Tensor) -> torch.Tensor:
    if get_tp_size() > 1:
        guard = _forward_guard.get()
        if guard is not None:
            guard.vote(failed=False)
        dist.all_reduce(x, op=dist.ReduceOp.SUM, group=_TP_GROUP)
        if guard is not None:
            guard.computing = True
    return x


def destroy_distributed() -> None:
    global _TP_GROUP

    if dist.is_initialized():
        dist.destroy_process_group()

    _TP_GROUP = None
