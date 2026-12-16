import pytest
import torch

import engine.llm as llm_module
from engine.llm import (
    LLM,
    _eos_ids,
    kv_block_bytes,
    plan_num_blocks,
    resolve_model_path,
)
from engine.sequence import SamplingParams

pytestmark = pytest.mark.cpu


def test_resolve_model_path_local_directory(tmp_path):
    assert resolve_model_path(str(tmp_path)) == str(tmp_path.resolve())


def test_resolve_model_path_missing_local_paths(tmp_path):
    with pytest.raises(FileNotFoundError):
        resolve_model_path(str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError):
        resolve_model_path("./missing-model-dir")


def test_resolve_model_path_downloads_repo(monkeypatch):
    calls = {}

    def fake_snapshot_download(**kwargs):
        calls.update(kwargs)
        return "/snapshot/model"

    monkeypatch.setattr(llm_module, "snapshot_download", fake_snapshot_download)
    result = resolve_model_path(
        "Qwen/Qwen3-0.6B", revision="main", local_files_only=True
    )
    assert result == "/snapshot/model"
    assert calls["repo_id"] == "Qwen/Qwen3-0.6B"
    assert calls["revision"] == "main"
    assert calls["local_files_only"] is True
    assert "*.json" in calls["allow_patterns"]


def test_kv_block_bytes():
    assert kv_block_bytes(2, 4, 3, 8, torch.float16) == 2 * 2 * 4 * 3 * 8 * 2
    assert kv_block_bytes(2, 4, 3, 8, torch.bfloat16) == 2 * 2 * 4 * 3 * 8 * 2
    with pytest.raises(ValueError, match="positive"):
        kv_block_bytes(0, 4, 1, 8, torch.float16)


def test_plan_num_blocks_auto_and_explicit():
    kwargs = dict(
        free_bytes=10000,
        total_bytes=20000,
        block_bytes=1000,
        memory_utilization=0.85,
        reserve_bytes=0,
        block_size=4,
        max_model_len=10,
        max_num_seqs=3,
    )
    assert plan_num_blocks(**kwargs) == 7
    assert plan_num_blocks(**kwargs, num_blocks=5) == 5
    with pytest.raises(ValueError, match="only 7 fit"):
        plan_num_blocks(**kwargs, num_blocks=8)
    with pytest.raises(ValueError, match="need 3"):
        plan_num_blocks(**kwargs, num_blocks=2)


def test_plan_num_blocks_budget_and_validation():
    base = dict(
        free_bytes=1000,
        total_bytes=2000,
        block_bytes=100,
        memory_utilization=0.5,
        reserve_bytes=0,
        block_size=4,
        max_model_len=8,
        max_num_seqs=1,
    )
    with pytest.raises(ValueError, match="Invalid memory budget"):
        plan_num_blocks(**{**base, "memory_utilization": 0})
    with pytest.raises(ValueError, match="Invalid memory budget"):
        plan_num_blocks(**{**base, "reserve_bytes": -1})
    with pytest.raises(ValueError, match="Invalid memory or workload"):
        plan_num_blocks(**{**base, "free_bytes": -1})
    with pytest.raises(ValueError, match="Invalid memory or workload"):
        plan_num_blocks(**{**base, "block_size": 0})
    with pytest.raises(ValueError, match="need 2"):
        plan_num_blocks(
            free_bytes=2000,
            total_bytes=2000,
            block_bytes=1000,
            memory_utilization=0.85,
            reserve_bytes=0,
            block_size=4,
            max_model_len=8,
            max_num_seqs=1,
        )


def test_eos_ids_prefers_generation_config(monkeypatch):
    class Config:
        eos_token_id = 7

    class Tokenizer:
        eos_token_id = 8

    monkeypatch.setattr(
        llm_module.GenerationConfig,
        "from_pretrained",
        lambda *args, **kwargs: type("Gen", (), {"eos_token_id": 5})(),
    )
    assert _eos_ids(Config(), Tokenizer(), "/model") == {5}

    monkeypatch.setattr(
        llm_module.GenerationConfig,
        "from_pretrained",
        lambda *args, **kwargs: type("Gen", (), {"eos_token_id": [5, 6]})(),
    )
    assert _eos_ids(Config(), Tokenizer(), "/model") == {5, 6}


def test_eos_ids_fallback_chain(monkeypatch):
    class Tokenizer:
        eos_token_id = 8

    def missing(*args, **kwargs):
        raise OSError("no generation config")

    monkeypatch.setattr(llm_module.GenerationConfig, "from_pretrained", missing)
    assert _eos_ids(type("Config", (), {"eos_token_id": 7})(), Tokenizer(), "/m") == {7}
    assert _eos_ids(
        type("Config", (), {"eos_token_id": [7, 8]})(), Tokenizer(), "/m"
    ) == {7, 8}
    assert _eos_ids(type("Config", (), {"eos_token_id": None})(), Tokenizer(), "/m") == {8}


class FakeTokenizer:
    def encode(self, prompt, add_special_tokens=False):
        assert add_special_tokens is False
        return [ord(char) for char in prompt]

    def decode(self, token_ids, skip_special_tokens=True):
        assert skip_special_tokens is True
        return "".join(chr(token) for token in token_ids)

    def apply_chat_template(
        self,
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    ):
        assert tokenize is False
        assert add_generation_prompt is True
        return f"{enable_thinking}:" + "|".join(
            message["content"] for message in messages
        )


class FakeEngine:
    def __init__(self):
        self.calls = []

    def generate(self, prompts, sampling_params=None):
        self.calls.append((prompts, sampling_params))
        return [[ord("o"), ord("k")] for _ in prompts]


def test_llm_frontend_generate_and_chat():
    engine = FakeEngine()
    tokenizer = FakeTokenizer()
    llm = LLM(engine, tokenizer, "/model")
    params = SamplingParams(max_tokens=2)

    assert llm.encode("ab") == [97, 98]
    assert llm.decode([97, 98]) == "ab"
    assert llm.generate(["ab", "cd"], params) == ["ok", "ok"]
    assert engine.calls[-1][0] == [[97, 98], [99, 100]]
    assert engine.calls[-1][1] is params

    assert llm.chat(
        [[{"role": "user", "content": "hi"}]], params, enable_thinking=True
    ) == ["ok"]
    assert engine.calls[-1][0] == [
        [ord(char) for char in "True:hi"]
    ]


def test_llm_from_pretrained_requires_cuda():
    with pytest.raises(ValueError, match="CUDA"):
        LLM.from_pretrained("model", device="cpu")
