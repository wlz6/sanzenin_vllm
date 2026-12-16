from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable, Iterator
from typing import (
    Any,
    Generic,
    TypeAlias,
    TypeVar,
)

import torch

_STATE_DICT: TypeAlias = dict[str, torch.Tensor]
_WEIGHT_LOADER: TypeAlias = Callable[
    [str, torch.Tensor, torch.Tensor],  # 当前参数名 当前模块tensor 完整tensor
    None,
]


def _concat_prefix(prefix: str, name: str) -> str:
    return f"{prefix}.{name}" if prefix else name


class BaseOP:
    def __init__(self) -> None:
        self._weight_loaders: dict[str, _WEIGHT_LOADER] = {}

    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> Any: ...

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)

    def named_weights(
        self, *, prefix: str = ""
    ) -> Iterator[tuple[str, BaseOP, torch.Tensor]]:
        """Iterate destination buffers with their owning (possibly sharded) layer."""
        for name, param in self.__dict__.items():
            if name.startswith("_"):
                continue
            key = _concat_prefix(prefix, name)
            if isinstance(param, torch.Tensor):
                yield key, self, param
            elif isinstance(param, BaseOP):
                yield from param.named_weights(prefix=key)

    def state_dict(self, *, prefix: str = "") -> _STATE_DICT:
        return {key: param for key, _, param in self.named_weights(prefix=prefix)}

    def register_weight_loader(
        self,
        name: str,
        loader: _WEIGHT_LOADER,
    ) -> None:
        self._weight_loaders[name] = loader

    def _default_weight_loader(
        self,
        name: str,
        param: torch.Tensor,
        loaded_weight: torch.Tensor,
    ) -> None:
        if param.shape != loaded_weight.shape:
            raise RuntimeError(
                f"Shape mismatch for {name}: expected {param.shape}, got {loaded_weight.shape}"
            )
        param.copy_(loaded_weight)

    def _load_weight(
        self,
        name: str,
        param: torch.Tensor,
        loaded_weight: torch.Tensor,
    ) -> None:
        loader = self._weight_loaders.get(name, self._default_weight_loader)
        loader(name, param, loaded_weight)

    def load_state_dict(
        self,
        state_dict: _STATE_DICT,
        *,
        prefix: str = "",
        _internal: bool = False,
    ) -> None:
        for name, param in self.__dict__.items():
            if name.startswith("_"):
                continue
            if isinstance(param, torch.Tensor):
                key = _concat_prefix(prefix, name)
                if key not in state_dict:
                    raise RuntimeError(f"Missing key in state_dict: {key}")
                item = state_dict.pop(key)
                assert isinstance(item, torch.Tensor)
                self._load_weight(name, param, item)
            elif isinstance(param, BaseOP):
                param.load_state_dict(
                    state_dict, prefix=_concat_prefix(prefix, name), _internal=True
                )
        if not _internal and state_dict:
            raise RuntimeError(
                f"Unexpected keys in state_dict: {list(state_dict.keys())}"
            )

    def register_tensor_parallel_weight(
        self,
        name: str,
        shard_dim: int | None,
        *,
        rank: int,
        world_size: int,
    ) -> None:
        def loader(param_name: str, param: torch.Tensor, loaded_weight: torch.Tensor):
            if shard_dim is None:
                raise RuntimeError(
                    f"shard_dim must be specified for tensor-parallel weight {param_name}"
                )

            dim_size = loaded_weight.shape[shard_dim]
            if dim_size % world_size != 0:
                raise RuntimeError(
                    f"Dimension {shard_dim} size {dim_size} is not divisible by world_size {world_size}"
                )

            shard_size = dim_size // world_size
            start = rank * shard_size
            shard = loaded_weight.narrow(shard_dim, start, shard_size)

            if param.shape != shard.shape:
                raise RuntimeError(
                    f"Shape mismatch for {param_name}: expected {param.shape}, got shard {shard.shape}"
                )
            param.copy_(shard)

        self.register_weight_loader(name, loader)


class StateLessOP(BaseOP):
    def __init__(self) -> None:
        super().__init__()

    def named_weights(self, *, prefix: str = ""):
        return iter(())

    def load_state_dict(
        self,
        state_dict: _STATE_DICT,
        *,
        prefix: str = "",
        _internal: bool = False,
    ) -> None:
        if not _internal and state_dict:
            raise RuntimeError(
                f"Unexpected keys in state_dict: {list(state_dict.keys())}"
            )


T = TypeVar("T", bound=BaseOP)


class OPList(BaseOP, Generic[T]):
    def __init__(self, ops: list[T]) -> None:
        super().__init__()
        self.op_list = ops

    def __iter__(self) -> Iterator[T]:
        return iter(self.op_list)

    def __getitem__(self, index: int) -> T:
        return self.op_list[index]

    def __len__(self) -> int:
        return len(self.op_list)

    def forward(self, x: Any) -> Any:
        for op in self.op_list:
            x = op(x)
        return x

    def named_weights(self, *, prefix: str = ""):
        for i, op in enumerate(self.op_list):
            yield from op.named_weights(prefix=_concat_prefix(prefix, str(i)))

    def load_state_dict(
        self,
        state_dict: _STATE_DICT,
        *,
        prefix: str = "",
        _internal: bool = False,
    ) -> None:
        for i, op in enumerate(self.op_list):
            op.load_state_dict(
                state_dict, prefix=_concat_prefix(prefix, str(i)), _internal=True
            )
        if not _internal and state_dict:
            raise RuntimeError(
                f"Unexpected keys in state_dict: {list(state_dict.keys())}"
            )
