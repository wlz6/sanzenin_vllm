"""Exercise the actual paged engine and error paths on two CUDA ranks."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from engine.llm_engine import LLMEngine
from engine.sequence import SamplingParams, SequenceStatus
from layers.kv_cache import KVCache
from models.qwen3 import Qwen3ForCausalLM


def _engine(device):
    old = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float16)
        with torch.device(device):
            model = Qwen3ForCausalLM(
                129, 128, 192, 2, 4, 2, 64, head_dim=64, qkv_bias=True, o_bias=True
            )
    finally:
        torch.set_default_dtype(old)
    # Identical seeds keep replicated norms and output biases in sync.
    torch.manual_seed(42)
    for key, param in model.state_dict().items():
        if "norm.weight" in key:
            param.fill_(1)
        else:
            param.normal_(std=0.02)
    torch.manual_seed(2026 + dist.get_rank())
    model.lm_head.weight.normal_(std=0.02)
    cache = KVCache(2, 8, 16, 1, 64, torch.float16, device)
    return LLMEngine(
        model,
        cache,
        max_num_seqs=2,
        max_num_batched_tokens=16,
        max_model_len=64,
        eos_token_ids=set(),
    )


def _worker(rank, init_method, stage):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        rank=rank,
        world_size=2,
        init_method=init_method,
        timeout=timedelta(seconds=60),
    )
    try:
        engine = _engine(torch.device("cuda", rank))
        manager = engine.block_manager
        prompts = [list(range(20)), [3, 7, 9]]
        greedy = SamplingParams(temperature=0, max_tokens=3, ignore_eos=True)
        baseline = SamplingParams(temperature=1, top_k=1, max_tokens=3, ignore_eos=True)
        expected = engine.generate(prompts, baseline)
        actual = engine.generate(prompts, greedy)
        assert actual == expected
        assert manager.num_free_blocks == 8
        peer_results = [None, None]
        dist.all_gather_object(peer_results, actual)
        assert peer_results[0] == peer_results[1]
        engine.add_request(list(range(32)), baseline)
        seq = engine.scheduler.waiting[0]
        assert len(manager.find_cached_blocks(seq)) == 1
        committed = dict(manager.hash_to_block_id)

        def fail(*args, **kwargs):
            raise RuntimeError("injected failure")

        if rank == 0:
            if stage == "forward":
                engine.model_runner.model.model.layers[1].forward = fail
            elif stage == "sampler":
                engine.model_runner.sampler = fail
            else:
                original = engine.scheduler.postprocess

                def fail_after_publish(*args):
                    original(*args)
                    fail()

                engine.scheduler.postprocess = fail_after_publish

        with pytest.raises(RuntimeError) as caught:
            engine.step()
        if rank == 0:
            assert "injected failure" in str(caught.value)
        elif stage == "forward":
            assert "Forward failed on another TP rank" in str(caught.value)
        assert engine.failed and engine.is_finished()
        assert seq.status is SequenceStatus.FAILED and not seq.block_table
        assert manager.num_free_blocks == 8 and not manager.used_block_ids
        assert manager.hash_to_block_id == committed
        with pytest.raises(RuntimeError, match="Rebuild"):
            engine.step()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.distributed
@pytest.mark.parametrize("stage", ["sampler", "postprocess", "forward"])
def test_nccl_engine_recovery(tmp_path, stage):
    if not dist.is_nccl_available():
        pytest.skip("NCCL unavailable")
    mp.spawn(_worker, args=((tmp_path / "rdzv").as_uri(), stage), nprocs=2)
