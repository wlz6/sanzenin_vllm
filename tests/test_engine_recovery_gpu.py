import pytest
import torch

from engine.llm_engine import LLMEngine
from engine.sequence import SamplingParams, SequenceStatus
from layers.kv_cache import KVCache
from tests.test_qwen3_model import make


@pytest.mark.cuda
@pytest.mark.parametrize("stage", ["forward", "sampler", "postprocess"])
def test_abort_after_kv_write_keeps_only_committed_prefix(
    stage, cuda_dtype, rng, monkeypatch
):
    device = torch.device("cuda:0")
    model = make(device, cuda_dtype, rng, tied=True)
    cache = KVCache(3, 4, 16, 2, 64, cuda_dtype, device)
    engine = LLMEngine(
        model,
        cache,
        max_num_seqs=1,
        max_num_batched_tokens=16,
        max_model_len=48,
        eos_token_ids=set(),
    )
    tokens = list(range(32))
    params = SamplingParams(temperature=0, max_tokens=1)
    engine.add_request(tokens, params)
    assert engine.step() == []
    seq = engine.scheduler.running[0]
    first_page = seq.block_table[0]

    def fail(*args, **kwargs):
        raise RuntimeError("injected error")

    with monkeypatch.context() as patch:
        if stage == "forward":
            # Layer zero has already written the second page on this stream.
            patch.setattr(model.model.layers[1], "forward", fail)
        elif stage == "sampler":
            patch.setattr(engine.model_runner, "sampler", fail)
        else:
            original = engine.scheduler.postprocess

            def fail_after_commit(*args):
                original(*args)
                fail()

            patch.setattr(engine.scheduler, "postprocess", fail_after_commit)
        with pytest.raises(RuntimeError, match="injected error"):
            engine.step()
    manager = engine.block_manager
    assert seq.status == SequenceStatus.FAILED and engine.is_finished()
    assert manager.num_free_blocks == 4
    assert manager.hash_to_block_id == {manager.compute_hash(tokens[:16]): first_page}
    assert all(b.cache_key is None for b in manager.blocks if b.block_id != first_page)
    actual = engine.generate([tokens], params)
    with torch.inference_mode():
        hidden = model(
            torch.tensor(tokens, device=device),
            torch.arange(len(tokens), device=device),
        )
        expected = model.compute_logits(hidden[-1:]).argmax(-1).tolist()
    assert actual == [expected]
    assert manager.num_free_blocks == 4
