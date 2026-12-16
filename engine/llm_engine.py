import torch
import torch.distributed as dist

from engine.block_manager import BlockManager
from engine.model_runner import ModelRunner
from engine.scheduler import ScheduleOutput, Scheduler
from engine.sequence import SamplingParams, Sequence, require_int
from layers.kv_cache import KVCache
from models.qwen3 import Qwen3ForCausalLM
from utils.distributed import get_tp_group, get_tp_size


class LLMEngine:
    def __init__(
        self,
        model: Qwen3ForCausalLM,
        kv_cache: KVCache,
        *,
        max_num_seqs: int,
        max_num_batched_tokens: int,
        max_model_len: int,
        eos_token_ids: set[int],
    ) -> None:
        self.failed = False
        require_int("max_model_len", max_model_len, 2)
        layers = model.model.layers
        if len(layers) != kv_cache.cache.shape[1]:
            raise ValueError("KV cache layer count does not match model")
        for layer in layers:
            attn = layer.self_attn
            if (kv_cache.num_kv_heads, kv_cache.head_dim) != (
                attn._local_num_kv_heads,
                attn._head_dim,
            ):
                raise ValueError("KV cache head shape does not match local attention")
            if max_model_len > attn.rotary_emb._cos_cache.shape[0]:
                raise ValueError("max_model_len exceeds RoPE capacity")
        weight = model.model.embed_tokens.weight
        if (
            weight.dtype != kv_cache.cache.dtype
            or weight.device != kv_cache.cache.device
        ):
            raise ValueError("KV cache device and dtype must match model")
        self.block_size = kv_cache.block_size

        self.block_manager = BlockManager(
            num_blocks=kv_cache.num_blocks,
            block_size=kv_cache.block_size,
        )

        self.scheduler = Scheduler(
            block_manager=self.block_manager,
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
            max_model_len=max_model_len,
            eos_token_ids=set(eos_token_ids),
        )

        self.model_runner = ModelRunner(
            model=model,
            kv_cache=kv_cache,
            block_manager=self.block_manager,
        )

    def _check_ready(self) -> None:
        if self.failed:
            raise RuntimeError("Engine failed. Rebuild the engine before continuing")

    def _make_request(
        self,
        token_ids: list[int] | tuple[int, ...],
        sampling_params: SamplingParams | None,
    ) -> Sequence:
        seq = Sequence(token_ids, self.block_size, sampling_params)
        if seq.num_tokens >= self.scheduler.max_model_len:
            raise ValueError("Prompt is too long")
        vocab_size = self.model_runner.model.lm_head._org_vocab_size
        if any(token_id >= vocab_size for token_id in seq.token_ids):
            raise ValueError("Token ID is outside the vocabulary")
        return seq

    def add_request(
        self,
        token_ids: list[int] | tuple[int, ...],
        sampling_params: SamplingParams | None = None,
    ) -> int:
        self._check_ready()
        seq = self._make_request(token_ids, sampling_params)
        self.scheduler.add(seq)
        return seq.seq_id

    def cancel_request(self, seq_id: int) -> bool:
        """Cancel a pending request between steps, on every TP rank."""
        self._check_ready()
        require_int("seq_id", seq_id, 0)
        return self.scheduler.cancel(seq_id)

    def _commit(
        self, output: ScheduleOutput, sampled_tokens: dict[int, int]
    ) -> list[Sequence]:
        device = self.model_runner.device
        distributed = get_tp_size() > 1
        if distributed:
            error = torch.zeros(1, device=device, dtype=torch.int32)
        with self.block_manager.publication_batch():
            try:
                vocab_size = self.model_runner.model.lm_head._org_vocab_size
                if any(
                    type(t) is not int or not 0 <= t < vocab_size
                    for t in sampled_tokens.values()
                ):
                    raise RuntimeError("Invalid sampled token")
                finished = self.scheduler.postprocess(output, sampled_tokens)
            except BaseException:
                if distributed:
                    error.fill_(1)
                raise
            finally:
                if distributed:
                    dist.all_reduce(error, op=dist.ReduceOp.MAX, group=get_tp_group())
            if distributed and error.item():
                raise RuntimeError("Postprocessing failed on another TP rank")
        return finished

    def step(self) -> list[Sequence]:
        """A failed step terminates all outstanding requests. No implicit retries."""
        self._check_ready()
        output = None
        lengths = {}
        try:
            output = self.scheduler.schedule()
            if not output.items:
                return []
            sampled_tokens = self.model_runner.run(output)
            lengths = {i.seq: i.end for i in output.items if i.should_sample}
            return self._commit(output, sampled_tokens)
        except BaseException as exc:
            # A device error or a broken collective cannot safely be retried.
            distributed = get_tp_size() > 1
            self.failed = (
                distributed
                or isinstance(
                    exc,
                    (
                        torch.cuda.OutOfMemoryError,
                        getattr(dist, "DistError", ()),
                        getattr(torch, "AcceleratorError", ()),
                    ),
                )
                or any(
                    word in str(exc).lower()
                    for word in ("cuda", "nccl", "cublas", "cudnn")
                )
            )
            self.scheduler.fail_all(output)
            for seq, length in lengths.items():
                del seq.token_ids[length:]
                seq.num_tokens = length
                seq.last_token = seq.token_ids[-1]
            if distributed:
                # A peer may already be blocked in a model collective. Never
                # enter a new collective from this uncoordinated error path.
                group = get_tp_group() or dist.group.WORLD
                if dist.get_backend(group) == "nccl" and hasattr(group, "abort"):
                    group.abort()
                else:
                    dist.destroy_process_group(group)
            raise

    def is_finished(self) -> bool:
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[list[int] | tuple[int, ...]],
        sampling_params: SamplingParams | None = None,
    ) -> list[list[int]]:
        """同步批量生成，按输入顺序返回新生成的 Token IDs。"""
        self._check_ready()
        if not self.is_finished():
            raise RuntimeError("Engine has unfinished requests")
        requests = [self._make_request(prompt, sampling_params) for prompt in prompts]
        try:
            for seq in requests:
                self.scheduler.add(seq)
        except BaseException:
            self.scheduler.fail_all(None)
            raise
        outputs: dict[int, list[int]] = {}
        while not self.is_finished():
            for seq in self.step():
                outputs[seq.seq_id] = seq.token_ids[seq.num_prompt_tokens :]
        return [outputs[seq.seq_id] for seq in requests]
