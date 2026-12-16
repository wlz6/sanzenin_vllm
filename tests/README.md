# 测试与性能基准

在项目根目录执行。`uv sync --locked --inexact` 会安装锁定的开发依赖并保留当前环境里额外安装的软件包。项目统一使用 `layers.*`、`models.*`、`engine.*`、`utils.*` 包导入，pytest 的 `pythonpath` 为项目根目录 `["."]`。

运行 CUDA 用例需要支持 CUDA 的 PyTorch 和 Triton，NCCL 用例还需要 PyTorch 提供 NCCL。`layers/kv_cache.py` 和 `layers/attention_backend.py` 在导入时加载 Triton，因此即使只运行 CPU 用例，环境也需要能够导入 Triton（Linux 上 PyTorch 的 CUDA wheel 通常会附带，或安装 `cuda` extra）。没有可用 GPU 时 CUDA/distributed 用例会显示跳过原因。

## 命令

| 用途 | 命令 |
| --- | --- |
| 全部正确性测试 | `.venv/bin/python -m pytest -q` |
| CPU，隐藏 GPU | `CUDA_VISIBLE_DEVICES="" .venv/bin/python -m pytest -q -m cpu` |
| CPU 上的 TP 权重切分与本地前向 | `.venv/bin/python -m pytest -q -m tp_sim` |
| 单卡 CUDA | `.venv/bin/python -m pytest -q -m cuda` |
| 本机两张真实 GPU | `.venv/bin/python -m pytest -q -m distributed` |
| Paged Attention 性能 | `.venv/bin/python -m benchmarks.paged_attention` |

`distributed` 自动启动两个独立进程，分别绑定可见设备 0 和 1。GPU 数量不足、PyTorch 缺少 NCCL 或 CUDA 设备缺少用例要求的 BF16 支持时，会显示跳过原因。`tp_sim` 注入 TP rank 和 world size，验证权重切分与无需通信的本地前向。单卡 NCCL 用例用一个子进程验证进程组初始化、设备绑定和 All-Reduce。`cpu` 覆盖全部纯 CPU 用例，包括 BlockManager、Scheduler、ModelRunner、LLMEngine、LLM/CLI、权重加载、KV Cache 参数校验和 prefix cache 生命周期。

## 推理引擎入口

`engine.llm.LLM` 提供同步离线生成接口，`engine.cli` 提供命令行入口：

```bash
.venv/bin/python -m engine.cli --model Qwen/Qwen3-0.6B --prompt "你好"
.venv/bin/python -m engine.cli --model Qwen/Qwen3-0.6B --chat --prompt "你好"
.venv/bin/python -m torch.distributed.run --nproc_per_node 2 -m engine.cli --model Qwen/Qwen3-0.6B --prompt "你好"
```

`LLM.from_pretrained` 需要 CUDA 设备，支持 FP16/BF16。KV cache 预算在加载权重后按 `memory_utilization` 与 `reserve_bytes` 计算；自动分配的 block 数上限为 `max_num_seqs * ceil(max_model_len / block_size)`，也可通过 `num_blocks` 显式指定。`LLM.generate`/`LLM.chat` 是同步批量接口，所有 TP rank 需传入相同输入。

## 文件与数值标准

| 文件 | 覆盖范围 |
| --- | --- |
| `test_base.py`、`test_ops.py` | BaseOP、OPList、权重加载错误、Linear、RMSNorm、RoPE、Embedding、LM Head、SiluAndMul |
| `test_tp.py`、`test_distributed.py` | Column、Row、Merged、QKV 和词表切分，真实 NCCL 与分布式数值对齐，以及 `init_distributed` 的进程组初始化参数 |
| `test_kv_cache.py`、`test_kv_cache_validation.py` | GPU 物理槽位、负槽位跳过、带 token 间隔的输入、空写入、层隔离、越界槽位 mask；CPU 构造参数与 `store` 输入校验 |
| `test_paged_attention.py`、`test_attention_backend.py` | 乱序页、跨页分块 Prefill、Split-KV Decode、空请求、历史 KV 读写和复用 |
| `test_qwen3_attention.py` | 无缓存 MHA、GQA、MQA、单 token、相对位置，低精度和分页前向 |
| `test_decoder.py`、`test_mlp.py`、`test_qwen3_model.py` | Decoder/MLP/Qwen3 模型的 FP32 参考与低精度/分页前向 |
| `test_block_manager.py`、`test_prefix_cache.py`、`test_prefix_cache_gpu.py` | 引用计数块管理、prefix cache 生命周期与 GPU 复用一致性 |
| `test_scheduler.py` | 请求校验、chunked prefill、decode 优先、prefix cache 接纳、抢占、EOS/max_tokens/max_model_len 结束条件 |
| `test_model_runner.py` | block table padding、混合 prefill/decode 与纯 decode batch 组装、采样参数准备、`run` 采样映射、无采样 chunked prefill |
| `test_llm_engine.py` | 模型与 KV cache 匹配校验、prompt 校验、批量生成顺序与结束条件、未完成请求保护、`step` 推进 |
| `test_llm.py`、`test_cli.py` | 模型路径解析、KV block 字节数与数量规划、EOS 读取、LLM 前端接口，以及 CLI 生成/对话/rank 输出/清理路径 |
| `test_sampler.py` | 贪心、温度、top-k/top-p、过滤分布与 TP logits gather |
| `test_weight_loader.py` | safetensors 读取与重复 key 检查、QKV/gate-up 合并、配置校验、`load_model` 与 HF Qwen3 数值对齐 |
| `test_streaming_weights.py` | 多分片索引、异常权重、非零 attention bias、共享 RoPE、Dense TP 及 HF MoE expert 本地切片 |
| `test_request_lifecycle.py`、`test_engine_recovery_gpu.py` | 输入边界、优化模式、请求取消、故障清理、重复前缀回收和 GPU 部分页写入后恢复 |
| `test_tp_sampling.py` | 双进程 Gloo 前向、采样与故障退出，双卡 NCCL logits 和贪心候选值对照 |
| `test_forward_guard.py` | 双进程 Gloo 双向注入前向错误，覆盖每次规约前和采样前的状态同步 |
| `test_nccl_engine.py` | 双卡 FP16 分页推理、贪心与全量 top-k=1 对照、跨 rank 输出一致性、前向与采样及后处理故障清理 |
| `reference.py` | 独立的 PyTorch FP32 参考及数值断言 |

单算子与 FP32 参考对比使用 `tests/reference.py` 的 `assert_fp32_close`，统一 `(rtol, atol)` 为 FP32 `(1e-5, 2e-6)`、FP16 `(3e-3, 2e-3)`、BF16 `(1.5e-2, 1.2e-2)`。权重复制、槽位写入、层隔离等使用精确比较。

多层低精度与分页用例因累计误差使用显式容差：

| 文件 | FP16 `(rtol, atol)` | BF16 `(rtol, atol)` |
| --- | --- | --- |
| `test_decoder.py` | `(0.015, 0.004)` | `(0.05, 0.025)` |
| `test_mlp.py` | `(0.01, 0.002)` | `(0.035, 0.015)` |
| `test_qwen3_attention.py` | `(0.02, 0.003)` | `(0.05, 0.02)` |
| `test_qwen3_model.py`、`test_prefix_cache_gpu.py` | `(0.025, 0.012)` | `(0.08, 0.09)` |

`test_prefix_cache_gpu.py` 将前缀复用结果与同精度的未缓存基线比较，没有额外构造 FP32 参考。`test_sampler.py` 的分布统计使用 `atol=0.018` 的蒙特卡洛阈值。`pyproject.toml` 保留 `xfail_strict = true`；此前 KV Cache 的两个已知缺陷已修复并移除对应 xfail，当前测试集中没有 xfail 用例。

Benchmark 对比 Triton 分页内核和 PyTorch dense SDPA。两边各自使用已准备好的输入，数据生成、构建页表、缓存写入和准备 dense K/V 均在计时前完成。默认预热 20 次，使用 CUDA Event 采样 10 轮，每轮 30 次调用。输出每次调用的中位数、P10/P90，以及相对 FP32 参考的最大和平均绝对误差。

## 请求与失败处理

`LLMEngine.add_request` 接收整数列表或元组。入队时复制 token 和采样配置。批量生成按输入顺序返回，提交失败不保留部分请求。可在两次 `step()` 之间调用 `cancel_request(seq_id)`，成功返回 `True` 并释放页引用，已结束或未知的请求返回 `False`。TP 各 rank 的操作顺序须一致。

一次执行失败将终止所有在途及排队请求，状态为 `FAILED`。引擎抛出原始异常，回滚该步的 token 与新发布前缀，保留此前提交且尚未被回收的完整页。可恢复的单进程错误允许重新提交。设备错误和 TP 执行失败会设置 `engine.failed`，须重建引擎和受影响的进程组。

## 回归与实测记录

2026-12-16 至 2026-12-17，基线 `a2803de`，验收版本 `8a8da36`。RTX 4060 Laptop 单卡，PyTorch 2.13.0+cu130，Transformers 5.14.1，`OMP_NUM_THREADS=4`。本地全量 pytest 通过 357 项，跳过的 8 项双卡用例均在 Kaggle 通过。Gloo 使用两个 CPU 进程。

| 测量 | 配置 | 结果 |
| --- | --- | --- |
| 流式权重加载 | 本地 Qwen3-0.6B，BF16，最大长度 2048。新进程分别运行一次，计时包含模型构建及 CUDA 同步，RSS 为进程峰值 | 完整合并 2919.8 MiB、9.78 s。分层读取 1513.3 MiB、10.20 s。两次 GPU 峰值均为 1138.9 MiB |
| 单卡生成 | 同一 20 token 提示，BF16，分块预算 7，最大长度 128，重复生成两次 | 两次贪心输出均与 HF 一致，token 为 `[576, 4226, 374, 12095, 13, 576]`，16 页全部可用 |
| RoPE | 48 层，40960 个位置，head_dim 128，FP32。CUDA 分配量仅统计常驻表 | 独立表 1920 MiB，共享表 40 MiB，节省 1880 MiB |
| 前缀缓存 | 16384 页，每页 16 token。循环 256 个长度 17 的提示，包含建请求、查找、分配、发布与释放 | 命中 19744/20000，98.72%，平均 6.34 μs/请求 |
| TP 贪心 | 双进程 Gloo，FP32，16 行，词表 151935。预热 10 轮，计时 50 轮，含广播与结果转列表 | 每 rank 提交的 AllGather 数据从 4861952 B 降到 192 B，另广播 128 B。rank 0 中位数从 55.97 ms 降到 2.40 ms |
| TP 贪心 | Kaggle 双 T4 NCCL，FP32，16 行，词表 151935。预热 10 轮，计时 50 轮，含广播与结果转列表 | rank 0 中位耗时从 1.2351 ms 降至 0.6429 ms，额外峰值显存从 19448320 B 降至 4608 B。每 rank 提交的数据从 4861952 B 降至 192 B，另广播 128 B |

### 双卡 NCCL 验收

[私有 Kaggle 任务第 2 版](https://www.kaggle.com/code/sanzenin/qwen3-inference-tp-validation) 使用两张 Tesla T4，PyTorch 2.11.0+cu130，Triton 3.6.0，Transformers 5.20.2，`OMP_NUM_THREADS=2`。验证包内容的 SHA-256 为 `53e37b103e7c73b0fa163f7f38c975ca5c3d20f1f3b1091c32b53374d1124949`。

- TP 规约、FP16/BF16 分片、带非零注意力偏置的 HF 小模型 logits、补齐词表及并列最大值采样共 5 项通过。
- FP16 分页引擎在 rank 0 注入前向、采样、后处理异常共 3 项通过。两侧均进入失败状态，释放全部 KV 页引用并保留已提交前缀。测试覆盖进程存活且通信组正常时的 Python 异常，未模拟 GPU 掉线或进程被强制终止。
- TP 前向在每次数据规约之前及采样之前同步一次状态。表中的采样微基准独立于模型前向，未测量这些额外同步对端到端生成的影响。

通信数据量仅统计张量载荷。混合采样在 Gloo 使用根进程 Gather，在其他后端回退到全量 AllGather。`load_moe_weights` 接收逐专家 HF checkpoint，按 `expert_ids` 顺序写入本地三维专家参数，按 TP 切中间通道，其他参数复制到各 rank。小型 HF MoE 回填后的 logits 及 TP/EP 切片在 CPU 上验证。引擎的模型执行入口支持 Dense。

在不同进程中运行加载对照，`MODEL_DIR` 指向本地 Qwen3-0.6B checkpoint。双卡环境可将最后一条命令的 `gloo` 替换为 `nccl`。

```bash
export OMP_NUM_THREADS=4
.venv/bin/python -m benchmarks.inference weights --path "$MODEL_DIR"
.venv/bin/python -m benchmarks.inference eager --path "$MODEL_DIR"
.venv/bin/python -m benchmarks.inference rope
.venv/bin/python -m benchmarks.inference cache
.venv/bin/torchrun --standalone --nproc-per-node=2 -m benchmarks.inference gloo
```

## 已知源码问题

| 位置 | 原因与修复建议 |
| --- | --- |
| `LLMEngine` | 模型侧只检查 embedding 与 KV cache 的 dtype 和设备，未覆盖独立的 LM head 等其余参数。 |
| `engine/llm.py` `plan_num_blocks` | 显式 `num_blocks` 小于 `minimum` 时错误信息误报为预算不足；`LLM.from_pretrained` 重复计算预算并以 `memory_utilization=1, reserve_bytes=0` 调用该函数，使预算参数在唯一生产路径中失效。合并预算计算并区分错误原因。 |
| `utils/weight_loader.py` | `build_model`/`load_model` 固定 `local_files_only=True`，不能直接解析未缓存的 Hub repo id（`LLM.from_pretrained` 会先调用 `resolve_model_path`）；`rope_parameters` 缺少 `rope_theta` 时会 `KeyError`。 |
| `utils/distributed.py` | `init_distributed` 未给 `_TP_GROUP` 赋值，`get_tp_group()` 恒为 `None`；当前仅支持 world == TP group，子组/EP 场景需显式建立进程组。 |
| `engine/scheduler.py` | `_schedule_waiting` 队首请求分配失败即 `break`，后续短请求会被阻塞；抢占固定选择 `running[-1]` 且抢占后直接返回，跳过 waiting 调度。 |
| 分布式/EP/EPLB/PD | EP、EPLB 和 PD 分离尚未实现。 |
