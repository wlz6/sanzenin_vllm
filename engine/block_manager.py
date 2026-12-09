from collections import deque
from dataclasses import dataclass

from engine.sequence import Sequence


@dataclass
class Block:
    block_id: int
    ref_count: int = 0
    cache_key: bytes | None = None  # 字节串


class BlockManager:
    def __init__(
        self,
        num_blocks: int,
        block_size: int,
    ) -> None:

        assert num_blocks > 0
        assert block_size > 0

        self.num_blocks = num_blocks
        self.block_size = block_size

        self.free_block_ids = deque(range(num_blocks))

        self.used_block_ids: set[int] = set()

        self.blocks = [Block(block_id) for block_id in range(num_blocks)]
        self.hash_to_block_id: dict[bytes, int] = {}

    @property
    def num_free_blocks(self) -> int:
        return len(self.free_block_ids)

    def _num_required_blocks(
        self,
        seq: Sequence,
        target_tokens: int,  # 本轮forward结束时 该请求需要拥有多少个token的KV cache空间
    ) -> int:

        assert seq.block_size == self.block_size
        assert 0 <= target_tokens <= seq.num_tokens

        total_blocks = (target_tokens + self.block_size - 1) // self.block_size
        return max(0, total_blocks - len(seq.block_table))

    def can_allocate(
        self,
        seq: Sequence,
        target_tokens: int | None = None,
    ) -> bool:

        if target_tokens is None:
            target_tokens = seq.num_tokens
        required_blocks = self._num_required_blocks(seq, target_tokens)

        return required_blocks <= self.num_free_blocks

    def _allocate_new_block(self) -> int:
        block_id = self.free_block_ids.popleft()
        block = self.blocks[block_id]

        assert block.ref_count == 0

        if block.cache_key is not None:
            if self.hash_to_block_id.get(block.cache_key) == block_id:
                del self.hash_to_block_id[
                    block.cache_key
                ]  # 防止前缀找到当前这个分配的新的块
            block.cache_key = None
        block.ref_count = 1
        self.used_block_ids.add(block_id)

        return block_id

    def allocate(
        self,
        seq: Sequence,
        target_tokens: int | None = None,
    ) -> None:
        if target_tokens is None:
            target_tokens = seq.num_tokens

        required_blocks = self._num_required_blocks(seq, target_tokens)

        if required_blocks > self.num_free_blocks:
            raise RuntimeError("Not enough free KV blocks")

        for _ in range(required_blocks):
            block_id = self._allocate_new_block()
            seq.block_table.append(block_id)

    def _release_block(self, block_id: int) -> None:
        block = self.blocks[block_id]

        assert block.ref_count > 0

        block.ref_count -= 1

        if block.ref_count == 0:
            self.used_block_ids.remove(block_id)
            self.free_block_ids.append(block_id)

    def deallocate(
        self,
        seq: Sequence,
    ) -> None:

        for block_id in seq.block_table:
            self._release_block(block_id)

        seq.block_table.clear()

        seq.num_computed_tokens = 0

    def get_slot_mapping(
        self,
        seq: Sequence,
        start: int,
        end: int,
    ) -> list[int]:
        assert seq.block_size == self.block_size
        assert 0 <= start <= end <= seq.num_tokens
        assert end <= len(seq.block_table) * self.block_size
        slots = []  # 每个token的KV Cache应该写入哪个物理slot(KV cache)

        for pos in range(start, end):
            block_id = seq.block_table[pos // self.block_size]
            slot = (
                block_id * self.block_size + pos % self.block_size
            )  # slots只给store kernel使用,所以只需记录本的start_end
            slots.append(slot)
        return slots

    def _acquire_block(self, block_id: int) -> None:
        block = self.blocks[block_id]

        if block.ref_count == 0:
            self.free_block_ids.remove(block_id)
            self.used_block_ids.add(block_id)

        block.ref_count += 1
