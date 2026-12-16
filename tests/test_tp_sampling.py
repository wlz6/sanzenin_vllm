from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from engine.sequence import SamplingParams, SequenceStatus
from layers.sampler import tp_all_gather_logits, tp_gather_logits, tp_greedy_tokens
from tests.test_llm_engine import make_engine
from tests.test_model_runner import FakeModel


class PartitionedModel(FakeModel):
    def compute_logits(self, hidden_states, token_indices=None):
        full = super().compute_logits(hidden_states, token_indices)
        return full.chunk(2, dim=-1)[dist.get_rank()]


def _check_sampling(rank, backend, init_method):
    if backend == "nccl":
        torch.cuda.set_device(rank)
    device = torch.device("cpu" if backend == "gloo" else f"cuda:{rank}")
    dist.init_process_group(
        backend,
        init_method=init_method,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        with torch.inference_mode():
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                full = torch.tensor(
                    [
                        [0, 3, 1, 3, 3, 50],
                        [0, 1, 0, 2, 4, 99],
                        [-torch.inf] * 6,
                    ],
                    device=device,
                    dtype=dtype,
                )
                local = full.chunk(2, dim=-1)[rank]
                for vocab_size in (5, 3, 2):
                    baseline = tp_all_gather_logits(local, vocab_size)
                    actual = tp_greedy_tokens(local, vocab_size)
                    gathered = tp_gather_logits(local, vocab_size)
                    if rank == 0:
                        assert torch.equal(actual, baseline.argmax(dim=-1))
                        assert torch.equal(gathered, baseline)
                    elif backend == "gloo":
                        assert gathered is None
        if backend == "gloo":
            engine = make_engine(max_num_batched_tokens=8)
            engine.model_runner.model = PartitionedModel()
            params = SamplingParams(temperature=0, max_tokens=2)
            assert engine.generate([[1, 2], [4, 7]], params) == [[2, 2], [7, 7]]
            engine.add_request([1, 2], SamplingParams(temperature=0, max_tokens=1))
            engine.add_request([3, 8], SamplingParams(top_k=1, max_tokens=1))
            assert [s.last_token for s in engine.step()] == [2, 8]
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _check_failure(rank, init_method, stage):
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=15),
    )
    try:
        engine = make_engine(max_num_batched_tokens=8)
        engine.model_runner.model = PartitionedModel()
        engine.add_request([1, 2, 3, 4], SamplingParams(top_k=1, max_tokens=1))
        seq = engine.scheduler.waiting[0]

        def fail(*args):
            raise RuntimeError("injected error")

        if rank == 0:
            if stage == "forward":
                engine.model_runner.run = fail
            elif stage == "sampler":
                engine.model_runner.sampler = fail
            else:
                engine.scheduler.postprocess = fail
        with pytest.raises(
            RuntimeError,
            match="injected|Sampling failed|Postprocessing failed|[Cc]onnection (closed|reset)",
        ):
            engine.step()
        assert engine.failed and engine.is_finished()
        assert seq.status == SequenceStatus.FAILED
        assert engine.block_manager.num_free_blocks == 8
        assert not engine.block_manager.hash_to_block_id
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.cpu
def test_gloo_sampling(tmp_path):
    mp.spawn(_check_sampling, args=("gloo", (tmp_path / "init").as_uri()), nprocs=2)


@pytest.mark.cpu
@pytest.mark.parametrize("stage", ["forward", "sampler", "postprocess"])
def test_gloo_failure(tmp_path, stage):
    mp.spawn(_check_failure, args=((tmp_path / "init").as_uri(), stage), nprocs=2)


@pytest.mark.distributed
def test_nccl_sampling(tmp_path):
    mp.spawn(_check_sampling, args=("nccl", (tmp_path / "init").as_uri()), nprocs=2)


def _tp_bias_forward(rank, path, backend, expected):
    from utils.weight_loader import load_model

    if backend == "nccl":
        torch.cuda.set_device(rank)
    device = torch.device("cuda" if backend == "nccl" else "cpu")
    dist.init_process_group(
        backend,
        init_method=(path / "init").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=45),
    )
    try:
        model = load_model(str(path), device, torch.float32, 32)
        ids = torch.tensor([2, 4, 5, 7, 23], device=device)
        with torch.inference_mode():
            local = model.compute_logits(
                model(ids, torch.arange(len(ids), device=device))
            )
            actual = tp_all_gather_logits(local, model.lm_head._org_vocab_size)
        torch.testing.assert_close(
            actual.cpu(), torch.tensor(expected), atol=2e-5, rtol=2e-5
        )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("gloo", marks=pytest.mark.cpu),
        pytest.param("nccl", marks=pytest.mark.distributed),
    ],
)
def test_tp_indexed_logits_with_bias(tmp_path, backend):
    from tests.test_streaming_weights import dense_checkpoint

    hf = dense_checkpoint(tmp_path)
    with torch.inference_mode():
        expected = hf(torch.tensor([[2, 4, 5, 7, 23]])).logits[0].tolist()
    mp.spawn(_tp_bias_forward, args=(tmp_path, backend, expected), nprocs=2)
