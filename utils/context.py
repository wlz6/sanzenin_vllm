import torch


class Context:
    def __init__(self) -> None:
        self.is_prefill: bool = False

        # KV Cache 写入位置
        self.slot_mapping: torch.Tensor | None = None

        # KV Cache 读取信息
        self.block_tables: torch.Tensor | None = None
        self.context_lens: torch.Tensor | None = None

        # Prefill 相关参数
        self.cu_seqlens_q: torch.Tensor | None = None
        self.cu_seqlens_k: torch.Tensor | None = None

        self.max_seqlen_q: int = 0
        self.max_seqlen_k: int = 0

        self.paged_kv_indices: torch.Tensor | None = None  # kv实际属于的物理块
        self.paged_kv_indptr: torch.Tensor | None = None  # 哪些Block属于同一个请求
        self.paged_kv_last_page_len: torch.Tensor | None = None  # 最后一个Block有多少个有效token


_CONTEXT = Context()


def get_context():
    return _CONTEXT


def set_context(context):
    global _CONTEXT
    _CONTEXT = context


def reset_context():
    global _CONTEXT
    _CONTEXT = Context()
