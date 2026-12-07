from copy import copy
from dataclasses import dataclass
from enum import Enum, auto
from itertools import count


# 记录用户生成要求
@dataclass  # 自动init
class SamplingParams:
    temperature: float = 1.0
    max_tokens: int = 64
    ignore_eos: bool = False  # 遇到结束符要不要停下来

    def __post_init__(self) -> None:
        assert self.temperature >= 0.0, "temperature 不能小于 0"
        assert self.max_tokens > 0, "max_tokens 必须大于 0"


from enum import Enum, auto


class SequenceStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


class Sequence:
    # 全局唯一发号机：每次新建 Sequence，依次分配 0, 1, 2, ...
    counter = count()

    def __init__(
        self,
        token_ids: list[int],
        block_size: int,
        sampling_params: SamplingParams | None = None,
    ) -> None:
        assert len(token_ids) > 0, "token_ids 不能为空"
        assert block_size > 0, "block_size 必须大于 0"

        if sampling_params is None:
            sampling_params = SamplingParams()

        self.seq_id: int = next(Sequence.counter)  # 原子操作
        self.status: SequenceStatus = SequenceStatus.WAITING
        self.block_size: int = block_size

        self.token_ids: list[int] = copy(token_ids)
        self.last_token: int = self.token_ids[-1]
        self.num_tokens: int = len(self.token_ids)
