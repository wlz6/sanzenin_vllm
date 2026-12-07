import os
from re import I

import torch
import torch.distributed as dist

_TP_GROUP: dist.ProcessGroup | None = None


def init_distributed() -> torch.device:
    global _TP_GROUP

    local_rank = int(os.environ.get("LOCAL_RANK", 0))  # 默认值单卡 为0
    world_size = int(os.environ.get("WORLD_SIZE", 1))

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


def tp_all_reduce(x: torch.Tensor) -> torch.Tensor:
    if get_tp_size() > 1:
        dist.all_reduce(
            x, op=dist.ReduceOp.SUM, group=_TP_GROUP
        )  # 原地操作,所有进程持有的x都会变成规约后的结果
    return x


def destroy_distributed() -> None:
    global _TP_GROUP

    if dist.is_initialized():
        dist.destroy_process_group()

    _TP_GROUP = None
