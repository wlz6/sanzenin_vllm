# 测试与性能基准

在项目根目录执行。`uv sync --locked --inexact` 会安装锁定的开发依赖并保留当前环境里额外安装的软件包。运行 CUDA 用例需要支持 CUDA 的 PyTorch 和 Triton，NCCL 用例还需要 PyTorch 提供 NCCL。现有层模块使用 `from base import ...` 等导入，pytest 的 `pythonpath` 同时包含项目根目录和 `layers/`。

| 用途 | 命令 |
| --- | --- |
| 全部正确性测试 | `.venv/bin/python -m pytest -q` |
| CPU，隐藏 GPU | `CUDA_VISIBLE_DEVICES="" .venv/bin/python -m pytest -q -m cpu` |
| CPU 上的 TP 权重切分 | `.venv/bin/python -m pytest -q -m tp_sim` |
| 单卡 CUDA | `.venv/bin/python -m pytest -q -m cuda` |
| 本机两张真实 GPU | `.venv/bin/python -m pytest -q -m distributed` |
| Paged Attention 性能 | `.venv/bin/python -m benchmarks.paged_attention` |

`distributed` 自动启动两个独立进程，分别绑定可见设备 0 和 1。GPU 数量不足、PyTorch 缺少 NCCL 或 CUDA 设备缺少用例要求的 BF16 支持时，会显示跳过原因。`tp_sim` 仅注入 TP rank 和 world size，验证权重切分与无需通信的本地前向。单卡 NCCL 用例用一个子进程验证进程组初始化、设备绑定和 All-Reduce。

## 文件与数值标准

| 文件 | 覆盖范围 |
| --- | --- |
| `test_base.py`、`test_ops.py` | BaseOP、OPList、权重加载错误、Linear、RMSNorm、RoPE、Embedding、LM Head、SiluAndMul |
| `test_tp.py`、`test_distributed.py` | Column、Row、Merged、QKV 和词表切分，真实 NCCL 与分布式数值对齐 |
| `test_kv_cache.py` | 物理槽位、负槽位跳过、带 token 间隔的输入、空写入、层隔离和已知步幅问题 |
| `test_paged_attention.py`、`test_attention_backend.py` | 乱序页、跨页分块 Prefill、Split-KV Decode、空请求、历史 KV 读写和复用 |
| `test_qwen3_attention.py` | 当前无缓存前向的 MHA、GQA、MQA、单 token 与相对位置 |
| `reference.py` | 独立的 PyTorch FP32 参考及数值断言 |

浮点测试用 FP32 计算参考值，比较时保留被测输入中已有的量化误差。统一的 `(rtol, atol)` 为 FP32 `(1e-5, 2e-6)`、FP16 `(3e-3, 2e-3)`、BF16 `(1.5e-2, 1.2e-2)`。权重复制、槽位写入和邻接层数据使用精确比较。`xfail` 表示已复现的缺陷，若用例意外通过，pytest 会将其报告为失败。可用 `--runxfail` 直接显示相关断言或异常。

Benchmark 对比 Triton 分页内核和 PyTorch dense SDPA。两边各自使用已准备好的输入，数据生成、构建页表、缓存写入和准备 dense K/V 均在计时前完成。默认预热 20 次，使用 CUDA Event 采样 10 轮，每轮 30 次调用。输出每次调用的中位数、P10/P90，以及相对 FP32 参考的最大和平均绝对误差。

## 已知源码问题

| 位置 | 原因与修复建议 |
| --- | --- |
| `RMSNorm.forward` | FP16 平方在计算均值前就可能溢出。将输入升为 FP32 后计算方差和归一化，再按输出约定转换类型。 |
| `RotaryEmbedding.forward`、`Qwen3Attention.forward` | FP32 正弦和余弦把 Q/K 提升为 FP32，导致 SDPA 拒绝低精度 V。进入 attention 前统一 Q、K、V 的 dtype，后续也要保持输出投影的 dtype 一致。 |
| `store_kvcache_kernel` | 只使用 K/V 的 token 步幅，槽位映射也按连续地址读。直接传入内部步幅不连续的 K/V 或跨步槽位映射会写错。传入并使用完整步幅，或在 `KVCache.store` 明确校验和规范化布局。 |
| `store_kvcache_kernel` | 源码只过滤负槽位。正向越界可导致设备端非法访问。调用前应保证槽位小于缓存容量，或在写入掩码里加入上界。此项来自源码检查。 |
| 层模块导入 | 直接 `import layers.attention` 会因找不到顶层 `base` 失败。统一包内导入。`activation` 和 `embedding` 的未使用 `turtle.forward` 导入还引入了 Tkinter 依赖，可以一并删除。 |

当前 `Qwen3Attention.forward` 仍使用无缓存的 SDPA，分页 Backend 已有独立集成测试。项目的分布式初始化入口、完整 Qwen3 权重推理、EP、EPLB 和 PD 分离仍待实现或接入。
