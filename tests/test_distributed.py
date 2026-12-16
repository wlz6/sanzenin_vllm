from contextlib import contextmanager
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from layers.embedding import VocabParallelEmbedding
from layers.linear import ColumnParallelLinear, RowParallelLinear, get_tp_rank, get_tp_size
from utils.distributed import init_distributed

from tests.reference import assert_fp32_close


@contextmanager
def nccl_group(rank, world_size, init_method):
    with torch.cuda.device(rank):
        dist.init_process_group(
            "nccl", rank=rank, world_size=world_size, init_method=init_method,
            timeout=timedelta(seconds=45),
        )
        try:
            assert dist.get_backend() == "nccl"
            assert get_tp_rank() == rank
            assert get_tp_size() == world_size
            assert torch.cuda.current_device() == rank
            yield
        finally:
            dist.destroy_process_group()


def check_all_reduce(rank, world_size):
    value = torch.tensor([rank + 1.0], device="cuda")
    assert value.device.index == rank
    dist.all_reduce(value, op=dist.ReduceOp.SUM)
    expected = torch.full_like(value, world_size * (world_size + 1) / 2)
    torch.testing.assert_close(value, expected, rtol=0, atol=0)


def check_tp_forward(rank, world_size, dtype):
    generator = torch.Generator().manual_seed(0)
    x = torch.randn((3, 8), generator=generator).to("cuda", dtype)
    weight = torch.randn((6, 8), generator=generator).to("cuda", dtype)
    bias = torch.randn(6, generator=generator).to("cuda", dtype)
    expected = F.linear(x.float(), weight.float(), bias.float())

    column = ColumnParallelLinear(8, 6, bias=True)
    row = RowParallelLinear(8, 6, bias=True)
    for layer in (column, row):
        layer.weight = torch.empty_like(layer.weight, device="cuda", dtype=dtype)
        layer.bias = torch.empty_like(layer.bias, device="cuda", dtype=dtype)
        layer.load_state_dict({"weight": weight, "bias": bias})

    local_out = column(x)
    column_outputs = [torch.empty_like(local_out) for _ in range(world_size)]
    dist.all_gather(column_outputs, local_out)
    assert_fp32_close(torch.cat(column_outputs, dim=-1), expected)
    assert_fp32_close(row(x.chunk(world_size, dim=-1)[rank]), expected)

    embedding = VocabParallelEmbedding(5, 8)
    embedding.weight = torch.empty_like(embedding.weight, device="cuda", dtype=dtype)
    embedding.load_state_dict({"weight": weight[:5]})
    ids = torch.tensor([0, 3, 4, 1], device="cuda")
    torch.testing.assert_close(embedding(ids), weight[ids], rtol=0, atol=0)


def nccl_worker(rank, world_size, init_method, dtype):
    with nccl_group(rank, world_size, init_method):
        check_all_reduce(rank, world_size)
        if dtype is not None:
            check_tp_forward(rank, world_size, dtype)


@pytest.fixture
def nccl_init_method(tmp_path):
    if not dist.is_nccl_available():
        pytest.skip("PyTorch 未提供 NCCL")
    return (tmp_path / "rendezvous").as_uri()


@pytest.mark.cuda
def test_nccl_single_gpu(nccl_init_method):
    mp.spawn(nccl_worker, args=(1, nccl_init_method, None), nprocs=1, join=True)


@pytest.mark.distributed
def test_nccl_two_gpu(nccl_init_method):
    mp.spawn(nccl_worker, args=(2, nccl_init_method, None), nprocs=2, join=True)


@pytest.mark.distributed
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_nccl_tp_matches_dense(nccl_init_method, dtype):
    if dtype == torch.bfloat16:
        for rank in range(2):
            with torch.cuda.device(rank):
                if not torch.cuda.is_bf16_supported():
                    pytest.skip(f"CUDA GPU {rank} 不支持 BF16")
    mp.spawn(nccl_worker, args=(2, nccl_init_method, dtype), nprocs=2, join=True)


@pytest.mark.cpu
def test_init_distributed_single_process(monkeypatch):
    calls = []
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setattr(torch.cuda, "set_device", lambda index: calls.append(("set_device", index)))
    monkeypatch.setattr(
        dist,
        "init_process_group",
        lambda *args, **kwargs: calls.append(("init", args, kwargs)),
    )
    device = init_distributed()
    assert device == torch.device("cuda", 1)
    assert calls == [("set_device", 1)]


@pytest.mark.cpu
def test_init_distributed_initializes_process_group(monkeypatch):
    calls = []
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setattr(torch.cuda, "set_device", lambda index: calls.append(("set_device", index)))
    monkeypatch.setattr(
        dist,
        "init_process_group",
        lambda *args, **kwargs: calls.append(("init", args, kwargs)),
    )
    device = init_distributed()
    assert device == torch.device("cuda", 0)
    assert calls == [
        ("set_device", 0),
        ("init", (), {"backend": "nccl", "init_method": "env://"}),
    ]
