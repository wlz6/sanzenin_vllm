from dataclasses import dataclass, replace
from enum import Enum, auto
from itertools import count

# Sampling tensors use float32. Reject overflow and positive values that
# would round down to zero and change the sampling policy.
_FLOAT32_MAX = (2 - 2**-23) * 2**127
_FLOAT32_HALF_MIN_SUBNORMAL = 2**-150


def require_int(name: str, value: int, minimum: int = 1) -> None:
    if type(value) is not int:
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")


@dataclass
class SamplingParams:
    temperature: float = 1.0
    max_tokens: int = 64
    ignore_eos: bool = False

    top_k: int = -1
    top_p: float = 1.0

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        for name, value in (("temperature", self.temperature), ("top_p", self.top_p)):
            if type(value) not in (int, float):
                raise TypeError(f"{name} must be a real number")
            if not -_FLOAT32_MAX <= value <= _FLOAT32_MAX or (
                0 < abs(value) <= _FLOAT32_HALF_MIN_SUBNORMAL
            ):
                raise ValueError(f"{name} must be finite in float32")
        if self.temperature < 0:
            raise ValueError("temperature must be non-negative")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        require_int("max_tokens", self.max_tokens)
        require_int("top_k", self.top_k, -1)
        if self.top_k == 0 or self.top_k > 2**63 - 1:
            raise ValueError("top_k must be -1 or a positive int64")
        if type(self.ignore_eos) is not bool:
            raise TypeError("ignore_eos must be a bool")


class SequenceStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()
    CANCELLED = auto()
    FAILED = auto()


class Sequence:
    # 全局唯一发号机：每次新建 Sequence，依次分配 0, 1, 2, ...
    counter = count()

    def __init__(
        self,
        token_ids: list[int] | tuple[int, ...],
        block_size: int,
        sampling_params: SamplingParams | None = None,
    ) -> None:
        if not isinstance(token_ids, (list, tuple)):
            raise TypeError("token_ids must be a list or tuple")
        if not token_ids:
            raise ValueError("Empty prompt")
        require_int("block_size", block_size)
        if any(type(t) is not int or not 0 <= t < 2**32 for t in token_ids):
            raise ValueError("Token ID is outside the vocabulary")
        if sampling_params is not None and not isinstance(
            sampling_params, SamplingParams
        ):
            raise TypeError("sampling_params must be SamplingParams")
        self.sampling_params = (
            SamplingParams() if sampling_params is None else replace(sampling_params)
        )
        self.seq_id: int = next(Sequence.counter)  # 原子操作,请求的唯一id
        self.status: SequenceStatus = SequenceStatus.WAITING  # 记录请求的状态
        self.block_size: int = block_size

        self.token_ids: list[int] = list(token_ids)  # token序列
        self.last_token: int = self.token_ids[-1]  # 最后一个token,在decode阶段使用
        self.num_tokens: int = len(self.token_ids)  # 完整的总token数量

        self.num_prompt_tokens: int = len(token_ids)  # 用户最初输入的prompt长度

        self.num_computed_tokens: int = 0  # 拥有KV Cache连续前缀token数量

        self.block_table: list[int] = []

    @property
    def num_blocks(self) -> int:
        return (self.num_tokens + self.block_size - 1) // self.block_size

    def append_tokens(self, token_id: int) -> None:
        if type(token_id) is not int or not 0 <= token_id < 2**32:
            raise ValueError("Token ID is outside the vocabulary")
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1
