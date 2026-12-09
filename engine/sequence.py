from copy import copy
from dataclasses import dataclass
from enum import Enum, auto
from itertools import count


# 记录用户生成要求
@dataclass
class SamplingParams:
    temperature: float = 1.0
    max_tokens: int = 64
    ignore_eos: bool = False

    top_k: int = -1
    top_p: float = 1.0

    def __post_init__(self) -> None:
        assert self.temperature >= 0.0
        assert self.max_tokens > 0
        assert self.top_k == -1 or self.top_k > 0
        assert 0.0 < self.top_p <= 1.0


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

        self.seq_id: int = next(Sequence.counter)  # 原子操作,请求的唯一id
        self.status: SequenceStatus = SequenceStatus.WAITING  # 记录请求的状态
        self.block_size: int = block_size

        self.token_ids: list[int] = copy(token_ids)  # token序列
        self.last_token: int = self.token_ids[-1]  # 最后一个token,在decode阶段使用
        self.num_tokens: int = len(self.token_ids)  # 完整的总token数量

        self.num_prompt_tokens: int = len(token_ids)  # 用户最初输入的prompt长度

        self.num_computed_tokens: int = 0  # 拥有KV Cache连续前缀token数量

        self.block_table: list[int] = []

        self.sampling_params = sampling_params

    @property
    def num_blocks(self) -> int:
        return (self.num_tokens + self.block_size - 1) // self.block_size

    def append_tokens(self, token_id: int) -> None:
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1
