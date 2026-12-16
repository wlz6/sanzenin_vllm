import torch
import torch.distributed as dist

from engine.block_manager import BlockManager
from engine.scheduler import ScheduleOutput
from layers.kv_cache import KVCache
from layers.sampler import Sampler, tp_gather_logits, tp_greedy_tokens
from models.qwen3 import Qwen3ForCausalLM
from utils.context import Context
from utils.distributed import get_tp_group, get_tp_rank, get_tp_size, tp_forward_guard


class ModelRunner:
    def __init__(
        self,
        model: Qwen3ForCausalLM,
        kv_cache: KVCache,
        block_manager: BlockManager,
    ) -> None:

        assert kv_cache.block_size == block_manager.block_size
        assert kv_cache.num_blocks == block_manager.num_blocks

        self.model = model
        self.kv_cache = kv_cache
        self.block_manager = block_manager

        self.device = kv_cache.cache.device
        self.sampler = Sampler()

    def _prepare_block_tables(self, output: ScheduleOutput) -> torch.Tensor:
        assert output.items
        max_num_blocks = max(len(item.seq.block_table) for item in output.items)
        block_tables = []
        for item in output.items:
            table = item.seq.block_table
            padding = max_num_blocks - len(table)
            block_tables.append(table + [-1] * padding)
        return torch.tensor(block_tables, dtype=torch.int32, device=self.device)

    def _prepare_batch(
        self,
        output: ScheduleOutput,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        Context,
        torch.Tensor,
    ]:
        assert output.items

        input_ids: list[int] = []
        positions: list[int] = []
        slot_mapping: list[int] = []

        cu_seqlens_q: list[int] = [0]
        cu_seqlens_k: list[int] = [0]

        context_lens: list[int] = []
        token_indices: list[int] = []

        max_seqlen_q = 0
        max_seqlen_k = 0
        for item in output.items:
            seq = item.seq
            start = item.start
            end = item.end
            input_ids.extend(seq.token_ids[start:end])
            positions.extend(range(item.start, item.end))
            slot_mapping.extend(self.block_manager.get_slot_mapping(seq, start, end))
            q_len = end - start
            k_len = end
            cu_seqlens_q.append(cu_seqlens_q[-1] + q_len)
            cu_seqlens_k.append(cu_seqlens_k[-1] + k_len)
            context_lens.append(k_len)  # decode所需KV长度
            max_seqlen_k = max(max_seqlen_k, k_len)
            max_seqlen_q = max(max_seqlen_q, q_len)
            if item.should_sample:
                token_indices.append(cu_seqlens_q[-1] - 1)  # 左闭右开
        context = Context()

        context.is_prefill = not output.is_decode_only

        context.block_tables = self._prepare_block_tables(output)

        context.slot_mapping = torch.tensor(
            slot_mapping,
            dtype=torch.int32,
            device=self.device,
        )

        context.cu_seqlens_q = torch.tensor(
            cu_seqlens_q,
            dtype=torch.int32,
            device=self.device,
        )

        context.cu_seqlens_k = torch.tensor(
            cu_seqlens_k,
            dtype=torch.int32,
            device=self.device,
        )

        context.context_lens = torch.tensor(
            context_lens,
            dtype=torch.int32,
            device=self.device,
        )

        context.max_seqlen_q = max_seqlen_q
        context.max_seqlen_k = max_seqlen_k
        return (
            torch.tensor(
                input_ids,
                dtype=torch.long,
                device=self.device,
            ),
            torch.tensor(
                positions,
                dtype=torch.long,
                device=self.device,
            ),
            context,
            torch.tensor(
                token_indices,
                dtype=torch.long,
                device=self.device,
            ),
        )

    def _prepare_sampling(
        self,
        output: ScheduleOutput,
    ) -> tuple[
        list[int],
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        seq_ids: list[int] = []
        temperatures: list[float] = []
        top_ks: list[int] = []
        top_ps: list[float] = []

        # 与 _prepare_batch 中的 token_indices 保持相同的请求顺序。
        for item in output.items:
            if not item.should_sample:
                continue

            seq = item.seq
            params = seq.sampling_params
            seq_ids.append(seq.seq_id)
            temperatures.append(params.temperature)
            top_ks.append(params.top_k)
            top_ps.append(params.top_p)

        temperatures_tensor = torch.tensor(
            temperatures,
            dtype=torch.float32,
            device=self.device,
        )

        # 整个 Batch 都不启用截断时，避免 Sampler 对词表进行无用排序。
        top_ks_tensor: torch.Tensor | None = None
        if any(k != -1 for k in top_ks):
            top_ks_tensor = torch.tensor(
                top_ks,
                dtype=torch.long,
                device=self.device,
            )

        top_ps_tensor: torch.Tensor | None = None
        if any(p < 1.0 for p in top_ps):
            top_ps_tensor = torch.tensor(
                top_ps,
                dtype=torch.float32,
                device=self.device,
            )

        return seq_ids, temperatures_tensor, top_ks_tensor, top_ps_tensor

    @torch.inference_mode()
    def run(self, output: ScheduleOutput) -> dict[int, int]:
        if not output.items:
            return {}
        with tp_forward_guard(self.device):
            input_ids, positions, context, token_indices = self._prepare_batch(output)
            hidden_states = self.model(
                input_ids, positions, kv_cache=self.kv_cache, context=context
            )
            if token_indices.numel() == 0:
                # No sampled_tokens.tolist() barrier on a prefill-only step.
                if self.device.type == "cuda":
                    torch.cuda.current_stream(self.device).synchronize()
                return {}
            local_logits = self.model.compute_logits(hidden_states, token_indices)
        vocab_size = self.model.lm_head._org_vocab_size
        distributed = get_tp_size() > 1
        if distributed and all(
            item.seq.sampling_params.temperature == 0
            for item in output.items
            if item.should_sample
        ):
            seq_ids = [item.seq.seq_id for item in output.items if item.should_sample]
            sampled_tokens = tp_greedy_tokens(local_logits, vocab_size)
        else:
            seq_ids, temperatures, top_ks, top_ps = self._prepare_sampling(output)
            logits = tp_gather_logits(local_logits, vocab_size)
            sampled_tokens = None
            if get_tp_rank() == 0:
                try:
                    sampled_tokens = self.sampler(logits, temperatures, top_ks, top_ps)
                except Exception:
                    # Peers are waiting for the token broadcast. Signal failure
                    # before unwinding so they cannot commit this batch.
                    if distributed:
                        self._broadcast(
                            torch.full(
                                (len(seq_ids),),
                                -1,
                                device=self.device,
                                dtype=torch.long,
                            )
                        )
                    raise
        if distributed:
            if sampled_tokens is None:
                sampled_tokens = torch.empty(
                    len(seq_ids), device=self.device, dtype=torch.long
                )
            self._broadcast(sampled_tokens)
        tokens = sampled_tokens.tolist()
        if -1 in tokens:
            raise RuntimeError("Sampling failed on TP rank zero")
        return dict(zip(seq_ids, tokens, strict=True))

    @staticmethod
    def _broadcast(tokens: torch.Tensor) -> None:
        group = get_tp_group()
        src = 0 if group is None else dist.get_global_rank(group, 0)
        dist.broadcast(tokens, src=src, group=group)
