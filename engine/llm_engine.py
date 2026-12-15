from engine.block_manager import BlockManager
from engine.model_runner import ModelRunner
from engine.scheduler import Scheduler
from engine.sequence import SamplingParams, Sequence
from layers.kv_cache import KVCache
from models.qwen3 import Qwen3ForCausalLM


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
        layers = model.model.layers
        if len(layers) != kv_cache.cache.shape[1]:
            raise ValueError("KV cache layer count does not match model")
        for layer in layers:
            attn = layer.self_attn
            if (kv_cache.num_kv_heads, kv_cache.head_dim) != (attn._local_num_kv_heads, attn._head_dim):
                raise ValueError("KV cache head shape does not match local attention")
            if max_model_len > attn.rotary_emb._cos_cache.shape[0]:
                raise ValueError("max_model_len exceeds RoPE capacity")
        weight = model.model.embed_tokens.weight
        if weight.dtype != kv_cache.cache.dtype or weight.device != kv_cache.cache.device:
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

    def _validate_prompt(self, token_ids: list[int]) -> None:
        if not token_ids:
            raise ValueError("Empty prompt")
        if len(token_ids) >= self.scheduler.max_model_len:
            raise ValueError("Prompt is too long")
        vocab_size = self.model_runner.model.lm_head._org_vocab_size
        if any(type(token_id) is not int or not 0 <= token_id < vocab_size for token_id in token_ids):
            raise ValueError("Token ID is outside the vocabulary")

    def add_request(
        self, token_ids: list[int], sampling_params: SamplingParams | None = None
    ) -> int:  # 返回请求的唯一标识seq_id
        self._validate_prompt(token_ids)
        seq = Sequence(
            token_ids=token_ids,
            block_size=self.block_size,
            sampling_params=sampling_params,
        )
        self.scheduler.add(seq)
        return seq.seq_id

    def step(self) -> list[Sequence]:
        """执行一次推理"""
        output = self.scheduler.schedule()  # 进行一轮调度
        if not output.items:
            return []
        sampled_tokens = self.model_runner.run(output)
        finished = self.scheduler.postprocess(output, sampled_tokens)
        return finished

    def is_finished(self) -> bool:
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[list[int]],
        sampling_params: SamplingParams | None = None,
    ) -> list[list[int]]:
        """同步批量生成，按输入顺序返回新生成的 Token IDs。"""
        if not self.is_finished():
            raise RuntimeError("Engine has unfinished requests")

        # 先验证整批输入，避免非法请求导致部分任务已入队。
        for prompt in prompts:
            self._validate_prompt(prompt)

        seq_ids: list[int] = []
        for prompt in prompts:
            seq_ids.append(self.add_request(prompt, sampling_params))

        outputs: dict[int, list[int]] = {}
        while not self.is_finished():
            for seq in self.step():
                outputs[seq.seq_id] = seq.token_ids[seq.num_prompt_tokens:]

        # 请求可能乱序完成，按提交顺序重建结果。
        return [outputs[seq_id] for seq_id in seq_ids]
