"""A local exception and a peer entering a TP reduction must meet at the same vote."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from utils.distributed import tp_all_reduce, tp_forward_guard


@torch.inference_mode()
def _check_guard(rank, init_method):
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=init_method,
        timeout=timedelta(seconds=15),
    )
    try:
        for failing_rank in (0, 1):
            message = (
                "injected"
                if rank == failing_rank
                else "Forward failed on another TP rank"
            )
            for index in range(5):
                with (
                    pytest.raises(RuntimeError, match=message),
                    tp_forward_guard(torch.device("cpu")),
                ):
                    for layer in range(4):
                        if rank == failing_rank and layer == index:
                            raise RuntimeError("injected before reduction")
                        result = tp_all_reduce(torch.ones(12))
                        assert torch.equal(result, torch.full_like(result, 2))
                    if rank == failing_rank and index == 4:
                        raise RuntimeError("injected before sampling")
    finally:
        dist.destroy_process_group()


@pytest.mark.cpu
def test_forward_guard_coordinates_both_ranks(tmp_path):
    mp.spawn(_check_guard, args=((tmp_path / "rdzv").as_uri(),), nprocs=2)
