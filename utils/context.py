class Context:
    def __init__(self):
        self.is_prefill = False

        # KV Cache 写入位置
        self.slot_mapping = None

        # KV Cache 读取信息
        self.block_tables = None
        self.context_lens = None

        # Prefill 相关参数
        self.cu_seqlens_q = None
        self.cu_seqlens_k = None

        self.max_seqlen_q = 0
        self.max_seqlen_k = 0

        self.paged_kv_indices = None  # kv实际属于的物理块
        self.paged_kv_indptr = None  # 哪些Block属于同一个请求
        self.paged_kv_last_page_len = None  # 最后一个Block有多少个有效token


_CONTEXT = Context()


def get_context():
    return _CONTEXT


def set_context(context):
    global _CONTEXT
    _CONTEXT = context


def reset_context():
    global _CONTEXT
    _CONTEXT = Context()
