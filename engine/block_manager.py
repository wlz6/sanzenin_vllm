import hashlib
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass

from engine.sequence import Sequence, require_int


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

        require_int("num_blocks", num_blocks)
        require_int("block_size", block_size)

        self.num_blocks = num_blocks
        self.block_size = block_size

        self.free_block_ids = OrderedDict.fromkeys(range(num_blocks))

        self.used_block_ids: set[int] = set()

        self.blocks = [Block(block_id) for block_id in range(num_blocks)]
        self.hash_to_block_id: dict[bytes, int] = {}
        # Only duplicate hashes need an ordered set. Active copies precede idle ones.
        self._copies: dict[bytes, OrderedDict[int, None]] = {}
        self._published: list[int] | None = None

    def _publish(self, block_id: int, key: bytes) -> None:
        block = self.blocks[block_id]
        if block.cache_key == key:
            return
        if block.cache_key is not None or block.ref_count != 1:
            raise RuntimeError("Cannot publish a shared or cached KV block")
        if self._published is not None:
            self._published.append(block_id)
        previous = self.hash_to_block_id.get(key)
        if previous is not None:
            if key not in self._copies:
                self._copies[key] = OrderedDict.fromkeys([previous])
            self._copies[key][block_id] = None
            self._copies[key].move_to_end(block_id, last=False)
        block.cache_key = key
        self.hash_to_block_id[key] = block_id

    def _forget(self, block_id: int) -> None:
        block = self.blocks[block_id]
        key = block.cache_key
        if key is None:
            return
        copies = self._copies.get(key)
        if copies is not None:
            del copies[block_id]
            self.hash_to_block_id[key] = next(iter(copies))
            if len(copies) == 1:
                del self._copies[key]
        elif self.hash_to_block_id.get(key) == block_id:
            del self.hash_to_block_id[key]
        block.cache_key = None

    def _prioritize_copy(self, block: Block) -> None:
        key = block.cache_key
        if key is not None and key in self._copies:
            copies = self._copies[key]
            copies.move_to_end(block.block_id, last=block.ref_count == 0)
            self.hash_to_block_id[key] = next(iter(copies))

    @contextmanager
    def publication_batch(self):
        """Undo only this step's publications if postprocessing fails."""
        if self._published is not None:
            raise RuntimeError("Nested prefix publication")
        self._published = []
        try:
            yield
        except BaseException:
            for block_id in reversed(self._published):
                self._forget(block_id)
            raise
        finally:
            self._published = None

    @staticmethod
    def compute_hash(
        token_ids: list[int],  # 当前Block
        prefix_hash: bytes = b"",
    ) -> bytes:
        h = hashlib.sha256()
        h.update(prefix_hash)
        for token_id in token_ids:
            h.update(token_id.to_bytes(4, "little"))  # 四个字节小端序数据
        return h.digest()

    def find_cached_blocks(
        self,
        seq: Sequence,
    ) -> list[int]:  # 返回命中缓存的block_id
        assert seq.block_size == self.block_size

        prefix_hash = b""
        cached_blocks = []
        max_blocks = (
            (seq.num_tokens - 1) // self.block_size
        )  # 为什么不全部复用 因为只存了kv没有存logits,全部复用无法得到最后一个token的 logits
        for i in range(max_blocks):
            start = i * self.block_size
            end = start + self.block_size
            token_ids = seq.token_ids[start:end]
            prefix_hash = self.compute_hash(token_ids, prefix_hash)
            block_id = self.hash_to_block_id.get(prefix_hash)
            if block_id is None:
                break
            cached_blocks.append(block_id)
        return cached_blocks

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
        block_id, _ = self.free_block_ids.popitem(last=False)
        block = self.blocks[block_id]

        assert block.ref_count == 0

        self._forget(block_id)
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

    def allocate_with_prefix(
        self,
        seq: Sequence,
        cached_blocks: list[int],
        target_tokens: int,  # 本轮结束后,一共有多少个token持有kv cache
    ) -> bool:
        assert seq.block_size == self.block_size
        assert len(seq.block_table) == 0  # 还未持有gpu物理块
        assert seq.num_computed_tokens == 0  # 还没有任何token计算过kv

        cached_tokens = len(cached_blocks) * self.block_size
        assert cached_tokens <= target_tokens <= seq.num_tokens
        total_blocks = (target_tokens + self.block_size - 1) // self.block_size
        new_blocks = total_blocks - len(cached_blocks)
        idle_cached_blocks = 0  # 在空闲显存池,但是还保留有数据
        for block_id in cached_blocks:
            block = self.blocks[block_id]  # 获取cpu上元数据
            if block.cache_key is None:
                return False
            if block.ref_count == 0:
                idle_cached_blocks += 1
        required_free_blocks = new_blocks + idle_cached_blocks
        if required_free_blocks > self.num_free_blocks:
            return False
        for block_id in cached_blocks:
            self._acquire_block(block_id)
            seq.block_table.append(block_id)
        seq.num_computed_tokens = cached_tokens
        self.allocate(seq, target_tokens)
        return True

    def cache_computed_blocks(
        self,
        seq: Sequence,
        old_computed_tokens: int,
    ) -> None:
        assert seq.block_size == self.block_size
        assert 0 <= old_computed_tokens <= seq.num_computed_tokens <= seq.num_tokens
        assert seq.num_computed_tokens <= len(seq.block_table) * self.block_size

        start_block = (
            old_computed_tokens // self.block_size
        )  # block_id 是0base的,这里能保证start是空或未满的
        end_block = seq.num_computed_tokens // self.block_size
        if start_block == end_block:
            return
        prefix_hash = b""

        if start_block > 0:
            prev_block_id = seq.block_table[start_block - 1]
            prefix_hash = self.blocks[prev_block_id].cache_key
            assert prefix_hash is not None

        for i in range(start_block, end_block):
            start = i * self.block_size
            end = start + self.block_size
            token_ids = seq.token_ids[start:end]

            prefix_hash = self.compute_hash(token_ids, prefix_hash)

            block_id = seq.block_table[i]

            self._publish(block_id, prefix_hash)

    def _release_block(self, block_id: int) -> None:
        block = self.blocks[block_id]

        assert block.ref_count > 0

        block.ref_count -= 1

        if block.ref_count == 0:
            self.used_block_ids.remove(block_id)
            self.free_block_ids[block_id] = None
            self._prioritize_copy(block)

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
            del self.free_block_ids[block_id]
            self.used_block_ids.add(block_id)

        block.ref_count += 1
        if block.ref_count == 1:
            self._prioritize_copy(block)
