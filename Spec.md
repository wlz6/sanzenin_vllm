# Spec — 推理引擎待修复问题与验收标准

> 当前范围：Qwen3 Dense 推理引擎；为 Qwen3-30B-A3B MoE 适配做好基础设施准备。
> WGT-01、ENG-01、ATTN-01、API-01、ATTN-03、SAMP-02 和 CACHE-01 的实现与回归测试见提交 `8a8da36`。
> 验收依据为 2026-12-16 至 2026-12-17 的代码检查与回归测试，实测环境、复现命令及限制见 [测试与性能基准](tests/README.md)。
> 优先级：P0 = 目标模型部署的阻塞项；P1 = 正确性/稳定性及并行扩展；P2 = 性能、公平性和工程优化。P0 不代表现有单卡 Dense 推理不可用。

## 1. P0：大模型适配阻塞项

- [x] **WGT-01：流式、分片感知的权重加载**（`utils/weight_loader.py`, `layers/base.py`）
  - 当前实现：按 safetensors 索引和层读取，直接写入本地 TP 分片。小型 HF Dense、MoE 数值和本地 expert 分片对照通过。单卡 Qwen3-0.6B 加载峰值 RSS 1513 MiB，耗时 10.20 s。MoE 适配器支持 HF 逐专家文件，推理入口仍限 Dense。
  - 要求：支持 safetensors index、逐层/逐参数读取、本地 TP/EP 分片、QKV 与 Gate/Up 分段直接写入目标参数；兼容 tied embedding、单文件及多 shard checkpoint，严格检查缺失/重复/多余 key 与形状。
  - 验收：小型 HF Dense/MoE checkpoint 数值对齐；TP 分片与完整权重切片一致；记录 CPU 峰值 RSS 和加载时间，避免构建完整合并模型的中间副本。
- [ ] **TP-01：KV Head Replication**（`layers/attention.py`, `layers/linear.py`, `engine/llm.py`）
  - 现状：要求 KV heads 能被 TP size 整除。Qwen3-30B-A3B 有 4 个 KV heads，当前 TP=8/16 不支持。
  - 要求：在合法 Q head 分片条件下支持 KV heads 复制、正确的 rank-to-KV-head 映射及 QKV 权重加载，并按实际本地 KV heads 规划 cache。
  - 验收：模拟 TP=1/2/4/8/16 的头映射和分片；合法配置的前向与单卡参考一致，非法配置明确拒绝。
  - 备注：若采用 TP<=4 与 EP 组合，此项不必阻塞初版 MoE。

## 2. P1：正确性与稳定性

- [x] **ENG-01：异常恢复与请求生命周期**（`engine/llm_engine.py`, `engine/scheduler.py`, `engine/block_manager.py`）
  - 当前实现：支持请求取消、失败清理和本轮缓存发布回滚。单卡 FP16/BF16、双进程 Gloo 和双 T4 NCCL 异常注入通过。前向规约前及采样前同步失败状态，单个 rank 的 Python 异常会终止本轮并要求重建引擎。
  - 要求：定义失败/取消语义，清理未提交的 KV 元数据，保证引用计数和队列一致；对不可恢复 CUDA/NCCL 错误使引擎进入明确失败状态并要求重建，不盲目重试。不得发布未完成计算的 prefix cache。
  - 验收：注入 forward、sampler、postprocess 异常，验证无错误 prefix 命中、无 block 泄漏、状态可解释；分布式失败需协调退出。
- [x] **ATTN-01：Attention Bias 兼容性**（`layers/attention.py`, `utils/weight_loader.py`）
  - 当前实现：HF attention_bias 同时控制 Q/K/V 和 O，O bias 在 TP 规约后加一次。非零 bias 小模型的 CPU、单卡、双进程 Gloo 和双 T4 NCCL logits 均与 HF 对齐。
  - 要求：完整支持目标配置中的 Q/K/V 与 O projection bias（TP RowParallel bias 只能加一次），或明确拒绝不支持的 checkpoint。
  - 验收：带 bias 的 HF 小模型权重加载及 logits 对齐；无 bias 模型回归不变。
- [x] **API-01：输入与采样参数校验**（`engine/sequence.py`, `engine/llm_engine.py`, `engine/scheduler.py`）
  - 当前实现：列表和元组规范化为独立列表，采样参数在入队时重新校验，批量提交失败清空本批请求。非法输入和 python -O 回归通过。
  - 要求：规范化 token_ids 为独立 list 或明确拒绝非 list；对公开配置使用 ValueError/TypeError；校验采样参数类型、范围和有限性，冻结或入队时重新验证；批量提交失败不得遗留部分请求。
  - 验收：tuple、空序列、非法 token、NaN/Inf temperature、非法 top_k/top_p/max_tokens、非法 scheduler 配置及 python -O 下的错误路径。
- [ ] **WGT-02：权重形状及配置严格校验**（`layers/embedding.py`, `utils/weight_loader.py`, `engine/llm_engine.py`）
  - 现状：embedding/LM head 本地加载器未完整验证原始全量形状；引擎仅检查 embedding 的 dtype/device；rope_parameters 缺少 rope_theta 会 KeyError。
  - 要求：校验全量 vocab/hidden shape（含 tied 与 padded vocab）、所有模型参数和缓存的 dtype/device、RoPE 与 attention 配置；在实际分配前拒绝不支持的配置。区分本地 checkpoint 路径与 Hub ID 的 API 契约。
  - 验收：多余/不足行列、错误 dtype/device、异常 RoPE 配置等明确报错，正确 checkpoint 正常加载。
- [ ] **DIST-01：TP/DP/EP 通信域与完整执行验证**（`utils/distributed.py`, `engine/model_runner.py`）
  - 现状：_TP_GROUP 为 None，默认 world group 用作 TP；现阶段合法，但不能表达 TP/DP/EP 子组。Replicated Scheduler 要求各 rank 请求、页表和 collective 顺序一致。
  - 要求：显式管理并行组和 group/global rank 映射；统一请求 ID、调度计划、容量与采样结果；校验启动配置和异常退出。明确推理态 collective buffer 的兼容性。
  - 验收：CPU/Gloo 或模拟测试验证分组与 rank 映射；真实 >=2 GPU NCCL 测试验证完整 ModelRunner/LLMEngine 生成、logits 与采样一致性，而不仅是 Linear 分片。
- [ ] **MEM-01：KV Cache 容量规划**（`engine/llm.py`）
  - 现状：权重加载后读取空闲显存并预留固定余量，未测量实际激活/临时空间峰值；显式 num_blocks 小于最小容量的错误信息不准确；预算计算重复。
  - 要求：集中预算逻辑，区分非法配置与显存不足，支持 warmup 峰值测量及 TP 最小可用预算；保留显式容量覆盖。
  - 验收：纯函数边界测试、不同 batch/context 配置下的显存压力测试、各 rank 容量一致。

## 3. P2：性能与公平性

- [ ] **ATTN-02：Mixed Attention Backend**（`engine/model_runner.py`, `layers/attention_backend.py`, `kernels/paged_attention.py`）
  - 现状：混合 batch 全部走 Prefill Kernel；单 token decode 仍用 BLOCK_M=32，无法利用专用 Split-KV 路径。
  - 要求：同一模型 forward 内构建 decode/prefill 子集元数据，分别调用适合的 kernel，再恢复原 token 顺序；每个 KV slot 仅写入一次。
  - 验收：混合输出与现有 ragged 实现及独立参考对齐；报告不同 decode/prefill 比例下延迟与吞吐量。
- [x] **ATTN-03：共享 RoPE Cache**（`layers/rotary.py`, `models/qwen3.py`, `layers/attention.py`）
  - 当前实现：每个模型共享一份 FP32 RoPE 表，拒绝不匹配的配置和设备。48 层、40960 positions、head_dim=128 时 CUDA 表占用从 1920 MiB 降至 40 MiB。
  - 要求：同配置、同设备的层共享只读 RoPE 表；不跨不兼容的配置共享，保持生命周期和数值语义。
  - 验收：前向数值不变，同配置层共享 storage，记录显存节约。
- [ ] **SAMP-01：Greedy 快速路径**（`layers/sampler.py`, `engine/model_runner.py`）
  - 现状：全 greedy batch 仍计算 softmax、指数随机数和随机 argmax。
  - 要求：利用 CPU sampling metadata 识别全 greedy batch，直接 argmax；不得新增 GPU .item() 同步；混合采样保持原语义。
  - 验收：greedy token 一致，无随机数生成；混合 top-k/top-p/temperature 回归，报告延迟。
- [x] **SAMP-02：TP logits 通信优化**（`layers/sampler.py`, `engine/model_runner.py`）
  - 当前实现：TP 全贪心批次只交换局部最大值和全局 ID。其他批次在 Gloo 收集至 rank 0，其余后端保留 AllGather。双进程 Gloo 和双 T4 NCCL 与全量 logits 基线一致。双 T4 采样基准中位耗时从 1.2351 ms 降至 0.6429 ms，rank 0 额外峰值显存从 19448320 B 降至 4608 B。
  - 要求：评估仅收集到采样 rank 或分布式 greedy max；处理 padded vocab、全局 token ID、相同 logit 的确定性 tie-break，并广播结果。
  - 验收：多卡结果与全量 logits 基线一致；记录通信字节、显存和耗时，不假定任意 backend 支持特定 collective。
- [ ] **SCH-01：公平调度与抢占**（`engine/scheduler.py`）
  - 现状：waiting 队首分配失败后 break；decode 优先且同阶段 FIFO；固定抢占 running[-1]，抢占后可能提前返回。存在队首阻塞、长等待及重计算风险。
  - 要求：评估有界跳过、aging/round-robin 和 cost-aware preemption；保证 token budget、最大并发、KV 容量及前缀一致性，避免引入活锁。
  - 验收：长短请求混合、持续到达、KV 极限压力、共享 prefix、抢占重算的确定性及随机压力测试；记录等待时间与抢占成本。
- [x] **CACHE-01：Prefix Cache 管理效率**（`engine/block_manager.py`）
  - 当前实现：空闲页按 ID 常数时间删除，重复前缀优先复用活跃副本。CPU 随机生命周期及 GPU 复用回归通过。固定 256 个前缀的 20000 次请求命中率为 98.72%，平均 6.34 μs/请求。
  - 要求：评估 O(1) 可删除的空闲页结构及重复页索引/回收策略；保留引用计数、写入完成后发布、仅共享完整只读页的约束。
  - 验收：现有 CPU/GPU prefix 测试通过；重复页、回收、命中和随机生命周期测试；记录命中率及 CPU 开销。
- [ ] **OBS-01：运行指标与端到端 Benchmark**（`engine/`, `benchmarks/`）
  - 要求：记录 TTFT、TPOT、端到端延迟、输出/总 token 吞吐量、prefix hit、preemption、显存峰值。区分冷启动、预热、模型加载与推理计时；使用同硬件/模型/精度/长度/并发对照。
  - 验收：可复现的命令、固定 workload、输出原始样本及聚合统计；与 nano-vllm 对照时明确版本，不将理论加速当作实测。

## 4. 测试缺口与验收基线

已有 CPU/GPU 算子、prefix cache、scheduler、model runner、LLMEngine、LLM/CLI 及小型 HF Dense 数值对齐测试。真实 checkpoint 与多卡验收范围见 [回归与实测记录](tests/README.md#回归与实测记录)。

- [ ] **TEST-01**：真实 Qwen3-0.6B checkpoint 的 prefill/decode logits、逐 token greedy generation 与 HF Transformers 对齐，记录误差与近似 tie。
- [ ] **TEST-02**：持久化真实 GPU LLMEngine 端到端测试，包含 chunked prefill、mixed batch、prefix reuse、结果顺序、EOS、抢占及资源释放（FP16/BF16）。
- [ ] **TEST-03**：完整 TP 多卡端到端测试；单卡环境缺少真实多卡时明确 skip，不声称已验证 NCCL 路径。
- [ ] **TEST-04**：异常注入、极端 KV 压力、长时间重复请求及显存泄漏检查。
- [ ] **TEST-05**：完善性能基线，关联 OBS-01；全量 pytest、静态检查、git diff --check，更新 README 与测试文档。

## 5. 实施顺序与非目标

1. 优先完成 WGT-01、WGT-02、ENG-01、API-01，以及真实 Dense 模型对齐与性能基线。
2. 根据目标并行方式完成 DIST-01；需要 TP>4 时完成 TP-01。ATTN-01、MEM-01 可在此阶段完成。
3. 接入 Qwen3-MoE：通用 Router、Expert 权重布局、Reference MoE、Dispatch/Combine、模型配置与权重加载；先用缩小版同架构 checkpoint 在单卡验收。
4. 逐步实施 P2 优化，以实测决定收益；继续开发 Grouped GEMM、EP 与 EPLB/ReplicaPace。

不要求为 MoE 重写 Scheduler、Paged Attention 或 BlockManager。CUDA Graph、完整 30B 权重部署、量化/Offload、EP/EPLB 与 PD 分离属于后续开发能力，不应与已经确认的 Dense 正确性缺陷混为一谈。当前 8GB 单卡不能验收完整 BF16 Qwen3-30B-A3B；小型同架构测试与真实多卡部署验收须分别记录。

## 6. 完成条件

每个条目只有在实现、对应回归测试及适用的 GPU/多卡验收完成后才勾选；性能条目附实测结果。记录未验证条件、兼容性限制与变更 commit。未经验证的功能不得标为通过。

## 7. 后续能力：权重量化与 Quantized MoE

目标：在 BF16/FP16 Dense 与 Qwen3-MoE 正确性基线之上，支持真实量化 checkpoint 的加载与计算。以下为新增功能规划，并非现有 Dense 实现的 bug。第一版优先 W4A16（INT4 权重、FP16/BF16 激活），不要求同时支持全部量化格式，也不改变 KV Cache 精度。

- [ ] **QUANT-01：量化方法与后端抽象**（`layers/quantization/`, `layers/linear.py`, `layers/base.py`）
  - 要求：定义 QuantizationMethod 的 create_weights、load_weights、process_weights_after_loading、apply 接口；区分 checkpoint 格式、运行时权重布局与计算 backend。保留 unquantized 默认路径，支持不同模块选择不同精度。
  - 验收：同一 Linear 接口可切换浮点与量化实现；已有 Dense/TP 回归通过；不支持的量化格式、group size、dtype 与设备能力明确报错。
- [ ] **QUANT-02：W4A16 权重格式及正确性参考**（`layers/quantization/`, `tests/`）
  - 要求：支持明确约定的 INT4 packing、group-wise scale、可选 zero point、signed/unsigned 编码、分组轴及 padding。先实现 PyTorch unpack/dequantize + F.linear reference；量化权重常驻 packed 格式，不永久保存全量浮点副本。
  - 验收：已知值的打包/解包、边界值、不同 group size、非整齐维度和 scale/zero point 布局；与同一份反量化权重的 FP32 GEMM 参考对齐。区分量化近似误差与 kernel 实现误差。
- [ ] **QUANT-03：融合反量化 GEMM**（`kernels/quantized_gemm.py`）
  - 要求：按 Tile 读取 packed weight，在片上完成 unpack、scale/zero point 应用和矩阵乘法，FP32 累加后输出目标 dtype；不在全局显存物化完整反量化矩阵。覆盖小 M decode 和大 M prefill；先以 Triton 或兼容成熟 backend 建立可验证实现，再按实测优化。评估 Marlin 等后端的硬件与布局限制。
  - 验收：与 QUANT-02 reference 对齐；覆盖 M=1、ragged batch、非整齐 M/N/K 及跨 group 边界；报告延迟、吞吐量、峰值显存和实际权重存储量，不能仅凭位宽宣称加速。
- [ ] **QUANT-04：真实 AWQ/GPTQ checkpoint 适配**（`utils/weight_loader.py`, `engine/llm.py`, `layers/quantization/`）
  - 要求：解析 quantization_config、qweight、scales、qzeros、必要的 g_idx/重排元数据；AWQ 与 GPTQ 的 packing、分组及布局分别核对，不假定二者相同。先支持一种明确版本与布局，再扩展其他变体。必要时在加载阶段重排为 kernel 所需格式。复用 WGT-01 流式读取；避免整体反量化或不必要的 CPU/GPU 副本。
  - 验收：小型真实量化 checkpoint 的权重、逐层输出、logits 与相同量化格式的可信参考 backend 对齐；明确拒绝未支持的 act-order、量化变体及不兼容 shape。未量化 embedding、norm、router、LM head 等按实际配置加载。
- [ ] **QUANT-05：量化专家与 Quantized Grouped GEMM**（`layers/moe/`, `kernels/quantized_grouped_gemm.py`）
  - 前置：BF16 MoE reference、Qwen3-MoE 模型加载和 BF16 Grouped GEMM 验收完成。
  - 要求：以 expert 为粒度存储 packed gate/up/down weight 和各自量化元数据；复用 routing、dispatch、combine 逻辑；支持每个专家不同 token 数量、空专家及专家 Tile padding；融合解包、反量化与专家矩阵乘法。Router 与路由权重默认保持原精度。
  - 验收：与逐专家反量化计算参考对齐；覆盖重复 token 路由、极端负载不均衡、空专家、top-k combine；报告不同 token 数、专家数及分布下的性能与显存。
- [ ] **QUANT-06：量化 TP/EP 与 EPLB 兼容**（`utils/distributed.py`, `layers/moe/`, `engine/eplb/`）
  - 要求：量化权重切分遵守 packing/group 对齐约束；按真实格式切分或重排 scales、zero points、g_idx；专家逻辑 ID 与物理副本映射独立于权重精度。专家迁移必须包含全部量化元数据，保证版本与映射一致。
  - 验收：模拟分片/迁移测试及真实多卡 TP/EP 端到端对齐；量化专家迁移前后输出一致；记录通信量与临时显存。
- [ ] **QUANT-07：CPU Offload 与专家按需加载**（`utils/weight_loader.py`, `layers/moe/`, `engine/`）
  - 目标：在显存无法容纳全部权重时，建立可选的 CPU-resident packed weight、GPU expert cache 与按需传输机制；后续评估 pinned memory、异步 prefetch、缓存替换和计算通信重叠。
  - 验收：限制 GPU 常驻权重预算，验证专家 cache miss/hit、换入换出、同步与生命周期；输出与全驻留参考一致；单独统计 PCIe 传输、TTFT、TPOT、吞吐量及 CPU/GPU 内存占用。
  - 限制：Qwen3-30B-A3B 约 30.5B 参数，理想 INT4 权重下限约 15.25 GB，尚未计入量化元数据、未量化权重、KV Cache 和工作区。8GB RTX 4060 单卡无法全驻留；完整模型部署需 Offload 或足够的多卡显存，不能保证 Offload 后的吞吐量。
- [ ] **QUANT-08：其他精度与硬件后端（后续）**
  - 按需扩展 INT8 W8A16、W8A8、FP8 W8A8 及其他格式；区分 weight-only 与 activation quantization，按 GPU compute capability、实际 backend 支持及 scale 语义选择实现。NVFP4 等新硬件专用路径不属于当前 Ada 单卡首版验收范围。
  - 验收：独立格式数值测试、硬件能力检查、准确率与性能比较，不将低位宽直接等同于原生 Tensor Core 加速。

### 量化实施顺序与范围约束

BF16 MoE Reference → Qwen3-MoE 权重与模型对齐 → BF16 Grouped GEMM → QUANT-01/02 → QUANT-03 → QUANT-04 → QUANT-05 → QUANT-06/07 → 按需 QUANT-08。

第一版使用小型同架构 Dense/MoE checkpoint 验证。权重量化不要求重写 Scheduler、BlockManager 或 Paged Attention；KV Cache 量化是独立优化，不纳入此次 W4A16 范围。各量化条目须附数值测试、真实格式兼容性与性能实测，遵循第 6 节完成条件。
