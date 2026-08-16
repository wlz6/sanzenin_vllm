# qwen3_inference Context Notes

## Current Goal

Build a small Qwen3 inference framework for learning, starting from `layers/`.
The implementation is intentionally close to vLLM/SGLang/MinivLLM concepts:

- custom lightweight `BaseOP`, not `torch.nn.Module`
- manual `state_dict` / `load_state_dict`
- Qwen3 layer primitives
- future support for tensor parallelism, KV cache, and flash attention

## Current Files

- `/home/sanzenin/test/qwen3_inference/layers/base.py`
- `/home/sanzenin/test/qwen3_inference/layers/linear.py`
- `/home/sanzenin/test/qwen3_inference/layers/activation.py`
- `/home/sanzenin/test/qwen3_inference/layers/norm.py`
- `/home/sanzenin/test/qwen3_inference/layers/embedding.py`
- `/home/sanzenin/test/qwen3_inference/layers/rotary.py`
- `/home/sanzenin/test/qwen3_inference/layers/attention.py`

## BaseOP Design

`BaseOP` is the local equivalent of a minimal module system.

Rules:

- public `torch.Tensor` attributes are model weights
- attributes starting with `_` are private metadata and skipped by `state_dict`
- child `BaseOP` instances are recursively traversed
- `OPList` handles lists of child ops

Important change already made:

- `load_state_dict` now needs to load via `_load_weight(...)`, not replace tensors with `setattr`
- tensor-parallel loading should be handled through registered loader hooks

The intended loading protocol:

```python
loader = self._weight_loaders.get(name, self._default_weight_loader)
loader(name, param, loaded_weight)
```

Default loader:

- checks exact shape
- copies checkpoint tensor into existing local tensor with `param.copy_(loaded_weight)`

Tensor-parallel loader:

- slices `loaded_weight` along `shard_dim`
- checks local `param.shape == shard.shape`
- copies shard into local tensor

Terminology:

- `shard_dim=0`: shard output dimension for PyTorch `weight=[out,in]`
- `shard_dim=1`: shard input dimension for PyTorch `weight=[out,in]`

## Linear Design

`Linear` should use HF-compatible names:

```python
self.weight = torch.empty(output_size, input_size)
self.bias = torch.empty(output_size) if bias else None
```

Forward:

```python
return F.linear(x, self.weight, self.bias)
```

Do not use `self.w` / `self.b` long-term because checkpoint keys become incompatible with HuggingFace names.

Tensor parallel variants to implement next:

- `ColumnParallelLinear`
- `RowParallelLinear`
- later `MergedColumnParallelLinear`
- later `QKVColumnParallelLinear`

## Tensor Parallel Linear Rules

PyTorch stores linear weights as:

```text
weight.shape = [output_size, input_size]
```

Column parallel:

```text
logical meaning: split output features
PyTorch slice: weight dim=0
local weight: [output_size / tp_size, input_size]
communication: none in forward
```

Row parallel:

```text
logical meaning: split input features
PyTorch slice: weight dim=1
local weight: [output_size, input_size / tp_size]
communication: all_reduce after local matmul
bias: replicated, added after all_reduce
```

The names come from Megatron's mathematical weight `A=[in,out]`, not PyTorch's stored `weight=[out,in]`.

## Rotary / RoPE

Current direction: implement default Qwen3 RoPE only, no YaRN / extrapolation.

Qwen3 config in the reference project uses:

```json
"rope_scaling": null,
"rope_theta": 1000000
```

RoPE cache:

- `_cos_cache`: precomputed cos table
- `_sin_cache`: precomputed sin table
- shape `[max_position_embeddings, head_dim]`
- private because it is not checkpoint weight

`position_ids.shape = [batch, seq_len]`.
Lookup:

```python
cos = self._cos_cache[position_ids]
sin = self._sin_cache[position_ids]
```

Result:

```text
[batch, seq_len, head_dim]
```

Then:

```python
cos.unsqueeze(1), sin.unsqueeze(1)
```

Result:

```text
[batch, 1, seq_len, head_dim]
```

This broadcasts across query heads and KV heads.

## RMSNorm Issue To Fix

Current RMSNorm should be corrected to:

```python
variance = x.pow(2).mean(dim=-1, keepdim=True)
return x * torch.rsqrt(variance + self._eps) * self.weight
```

Use `_eps`, not `eps`, because it is metadata, not a checkpoint weight.

## Attention Direction

Long-term Qwen3 attention should support:

- QKV projection
- q/k RMSNorm
- RoPE on q/k
- KV cache
- flash attention backend
- tensor parallel local heads

Recommended split:

- `Qwen3Attention`: prepares q/k/v and calls backend
- `KVCache`: stores per-layer K/V
- `AttentionBackend`: computes attention

For tensor parallelism:

```text
qkv_proj -> ColumnParallel / QKVColumnParallel
o_proj   -> RowParallel
```

Each GPU handles local heads:

```text
q: [total_tokens, local_num_heads, head_dim]
k: [total_tokens, local_num_kv_heads, head_dim]
v: [total_tokens, local_num_kv_heads, head_dim]
```

KV cache should store only local KV heads per rank.

## vLLM / SGLang Loading Pattern

They do not make a base class guess all sharding.

They use this split:

- model loader maps checkpoint names to model params
- param/layer loader decides how to copy or shard a loaded tensor
- fused layers like QKV require special mapping

For this project:

- `BaseOP` should provide loader hook protocol
- parallel linear layers should register sharding loaders
- model-level loader should later handle `q_proj/k_proj/v_proj -> qkv_proj`

## Neovim / Zellij Notes

Visual select current line:

```text
V
```

Indent selected lines:

```text
>
<
```

Current config keeps selection after indent:

- `/home/sanzenin/.config/nvim/lua/config/keymaps.lua:75`

Move selected lines:

```text
J  move down
K  move up
```

Config:

- `/home/sanzenin/.config/nvim/lua/config/keymaps.lua:71`

Zellij scroll mode:

```text
Ctrl-p [
```

Exit:

```text
Esc
```

Codex TUI may capture mouse scroll. Use Zellij scroll mode when scrollback does not move.

## Codex CLI File Usage

Working directory:

```bash
codex -C /home/sanzenin/test/qwen3_inference
codex exec -C /home/sanzenin/test/qwen3_inference "prompt"
```

There is no general source-file attach flag in the current local help output.
For code files, specify visible paths in the prompt:

```bash
codex -C /home/sanzenin/test/qwen3_inference "Read /home/sanzenin/test/qwen3_inference/layers/base.py and review it"
```

For non-interactive use, pass file contents through stdin:

```bash
codex exec -C /home/sanzenin/test/qwen3_inference - < /home/sanzenin/test/qwen3_inference/layers/base.py
```

Images can be attached with:

```bash
codex -i image.png "describe this"
codex exec -i image.png "describe this"
```

