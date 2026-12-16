from collections import deque
from dataclasses import dataclass

from engine.block_manager import BlockManager
from engine.sequence import Sequence, SequenceStatus, require_int


@dataclass
class ScheduleItem:
    seq: Sequence
    start: int
    end: int

    @property
    def num_tokens(self) -> int:
        return self.end - self.start

    @property
    def should_sample(self) -> bool:
        return self.end == self.seq.num_tokens

    @property
    def is_decode(self) -> bool:
        return (
            self.start >= self.seq.num_prompt_tokens
            and self.num_tokens == 1
            and self.should_sample
        )


@dataclass
class ScheduleOutput:
    items: list[ScheduleItem]

    @property
    def num_tokens(self) -> int:
        return sum(item.num_tokens for item in self.items)

    @property
    def is_decode_only(self) -> bool:
        return bool(self.items) and all(
            item.is_decode for item in self.items
        )  # all会判断所有元素是否为true


class Scheduler:
    def __init__(
        self,
        block_manager: BlockManager,
        max_num_seqs: int,  # 最大同时运行请求数
        max_num_batched_tokens: int,  # 每轮最多计算多少token
        max_model_len: int,  # 单个请求的最大总长度
        eos_token_ids: set[int],  # 模型终止token集合
    ) -> None:
        require_int("max_num_seqs", max_num_seqs)
        require_int("max_num_batched_tokens", max_num_batched_tokens)
        require_int("max_model_len", max_model_len, 2)
        if max_model_len > block_manager.num_blocks * block_manager.block_size:
            raise ValueError("max_model_len exceeds KV capacity")
        for token in eos_token_ids:
            require_int("eos_token_id", token, 0)
        self.block_manager = block_manager
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.max_model_len = max_model_len
        self.eos_token_ids = set(eos_token_ids)

        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()

    def add(self, seq: Sequence) -> None:
        if (
            seq.status != SequenceStatus.WAITING
            or seq.num_computed_tokens
            or seq.block_table
        ):
            raise ValueError("Sequence must be waiting without KV blocks")
        if seq.block_size != self.block_manager.block_size:
            raise ValueError("Sequence block_size mismatch")
        if seq in self.waiting:
            raise ValueError("Sequence already queued")
        seq.sampling_params.validate()
        if seq.num_tokens >= self.max_model_len:
            raise ValueError("prompt is too long")
        self.waiting.append(seq)

    def cancel(self, seq_id: int) -> bool:
        for queue in (self.waiting, self.running):
            for seq in queue:
                if seq.seq_id == seq_id:
                    queue.remove(seq)
                    self.block_manager.deallocate(seq)
                    seq.status = SequenceStatus.CANCELLED
                    return True
        return False

    def fail_all(self, output: ScheduleOutput | None) -> None:
        # postprocess may already have removed some finished requests.
        requests = set(self.running) | set(self.waiting)
        if output is not None:
            requests.update(item.seq for item in output.items)
        for seq in requests:
            self.block_manager.deallocate(seq)
            seq.status = SequenceStatus.FAILED
        self.running.clear()
        self.waiting.clear()

    def _get_running_candidates(self) -> list[Sequence]:
        def priority(seq: Sequence) -> int:
            is_decode = (
                seq.num_computed_tokens >= seq.num_prompt_tokens
                and seq.num_tokens - seq.num_computed_tokens == 1
            )
            return 0 if is_decode else 1

        # Decode 优先，同一阶段保持 FIFO 顺序，不修改 running 队列。
        return sorted(self.running, key=priority)

    def _schedule_running(
        self,
        budget: int,
    ) -> list[ScheduleItem]:
        items: list[ScheduleItem] = []
        candidates = self._get_running_candidates()
        for seq in candidates:
            if budget == 0:
                break
            pending = seq.num_tokens - seq.num_computed_tokens
            assert pending > 0
            num_tokens = min(pending, budget)
            start = seq.num_computed_tokens
            end = start + num_tokens
            if not self.block_manager.can_allocate(seq, end):
                capacity = (
                    len(seq.block_table) + self.block_manager.num_free_blocks
                ) * self.block_manager.block_size
                end = min(end, capacity)
                if end <= start:
                    continue

            self.block_manager.allocate(seq, end)
            item = ScheduleItem(seq, start, end)

            items.append(item)
            budget -= item.num_tokens
        return items

    def _schedule_waiting(
        self,
        budget: int,
    ) -> list[ScheduleItem]:
        items: list[ScheduleItem] = []

        while (
            self.waiting  # 还有等待请求
            and budget > 0  # cpu本轮还有计算预算
            and len(self.running) < self.max_num_seqs  # 还有接纳新请求的名额
        ):
            seq = self.waiting[0]
            cached_blocks = self.block_manager.find_cached_blocks(seq)
            cached_tokens = len(cached_blocks) * self.block_manager.block_size
            pending = seq.num_tokens - cached_tokens
            num_tokens = min(pending, budget)
            end = cached_tokens + num_tokens
            active_cached_blocks = 0

            for block_id in cached_blocks:
                block = self.block_manager.blocks[block_id]

                if block.ref_count > 0:
                    active_cached_blocks += 1
            capacity_blocks = self.block_manager.num_free_blocks + active_cached_blocks
            capacity = capacity_blocks * self.block_manager.block_size
            end = min(end, capacity)
            if end <= cached_tokens:
                break

            success = self.block_manager.allocate_with_prefix(
                seq, cached_blocks, target_tokens=end
            )
            if not success:
                break

            self.waiting.popleft()
            seq.status = SequenceStatus.RUNNING
            self.running.append(seq)
            item = ScheduleItem(seq, seq.num_computed_tokens, end)

            items.append(item)
            budget -= item.num_tokens

        return items

    def _preempt(self, seq: Sequence) -> None:  # 执行抢占
        assert seq.status == SequenceStatus.RUNNING
        self.running.remove(seq)
        self.block_manager.deallocate(seq)
        seq.status = SequenceStatus.WAITING
        self.waiting.appendleft(seq)

    def is_finished(self) -> bool:
        return not self.waiting and not self.running

    def schedule(self) -> ScheduleOutput:
        budget = self.max_num_batched_tokens  # 一次GPU forward最多允许处理新的token数量
        items = self._schedule_running(budget)
        while not items and self.running:  # 执行抢占策略
            victim = self.running[-1]
            self._preempt(victim)
            items = self._schedule_running(budget)
            if items:
                return ScheduleOutput(items)
        budget -= sum(item.num_tokens for item in items)
        waiting_items = self._schedule_waiting(budget)
        items.extend(waiting_items)
        if not items and not self.is_finished():
            raise RuntimeError("Scheduler cannot make progress")
        return ScheduleOutput(items)

    def postprocess(
        self, output: ScheduleOutput, sampled_tokens: dict[int, int]
    ) -> list[Sequence]:
        expected_ids = {item.seq.seq_id for item in output.items if item.should_sample}
        if set(sampled_tokens) != expected_ids:
            raise RuntimeError("Sampled tokens do not match scheduled requests")
        finished: list[Sequence] = []
        for item in output.items:
            seq = item.seq
            assert seq.status == SequenceStatus.RUNNING
            assert seq.num_computed_tokens == item.start

            seq.num_computed_tokens = item.end
            self.block_manager.cache_computed_blocks(seq, item.start)

            if not item.should_sample:
                continue
            token_id = sampled_tokens[seq.seq_id]
            seq.append_tokens(token_id)
            hit_eos = (
                not seq.sampling_params.ignore_eos and token_id in self.eos_token_ids
            )
            num_generated_tokens = seq.num_tokens - seq.num_prompt_tokens
            hit_max_tokens = num_generated_tokens >= seq.sampling_params.max_tokens
            hit_max_model_len = seq.num_tokens >= self.max_model_len

            if hit_eos or hit_max_tokens or hit_max_model_len:
                seq.status = SequenceStatus.FINISHED
                self.running.remove(seq)
                self.block_manager.deallocate(seq)
                finished.append(seq)
        return finished
