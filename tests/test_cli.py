import sys

import pytest
import torch

import engine.cli as cli_module

pytestmark = pytest.mark.cpu


class FakeBlockManager:
    num_blocks = 42


class FakeEngine:
    block_manager = FakeBlockManager()


class FakeLLM:
    last_instance = None
    last_from_pretrained = None

    def __init__(self):
        self.engine = FakeEngine()
        self.generate_call = None
        self.chat_call = None

    @classmethod
    def from_pretrained(cls, model, **kwargs):
        instance = cls()
        cls.last_instance = instance
        cls.last_from_pretrained = (model, kwargs)
        return instance

    def generate(self, prompts, params):
        self.generate_call = (prompts, params)
        return [f"gen:{prompt}" for prompt in prompts]

    def chat(self, conversations, params, *, enable_thinking=False):
        self.chat_call = (conversations, params, enable_thinking)
        return [f"chat:{conversation[0]['content']}" for conversation in conversations]


def patch_cli(monkeypatch, *, rank=0):
    calls = []
    monkeypatch.setattr(cli_module, "LLM", FakeLLM)
    monkeypatch.setattr(
        cli_module,
        "init_distributed",
        lambda: (calls.append("init"), torch.device("cpu"))[1],
    )
    monkeypatch.setattr(
        cli_module, "destroy_distributed", lambda: calls.append("destroy")
    )
    monkeypatch.setattr(cli_module, "get_tp_rank", lambda: rank)
    return calls


def test_cli_generate_prints_rank0(monkeypatch, capsys):
    calls = patch_cli(monkeypatch)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "engine.cli",
            "--model",
            "test-model",
            "--prompt",
            "hello",
            "--prompt",
            "world",
            "--max-tokens",
            "5",
            "--temperature",
            "0",
        ],
    )
    cli_module.main()
    output = capsys.readouterr().out
    assert "KV blocks: 42" in output
    assert "Prompt: hello\nCompletion: gen:hello" in output
    assert "Prompt: world\nCompletion: gen:world" in output
    assert calls == ["init", "destroy"]
    instance = FakeLLM.last_instance
    assert instance.generate_call[0] == ["hello", "world"]
    params = instance.generate_call[1]
    assert params.max_tokens == 5
    assert params.temperature == 0
    model, kwargs = FakeLLM.last_from_pretrained
    assert model == "test-model"
    assert kwargs["max_num_seqs"] == 4
    assert kwargs["max_num_batched_tokens"] == 512


def test_cli_chat_passes_thinking(monkeypatch, capsys):
    calls = patch_cli(monkeypatch)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "engine.cli",
            "--chat",
            "--thinking",
            "--prompt",
            "hi",
            "--max-tokens",
            "2",
        ],
    )
    cli_module.main()
    output = capsys.readouterr().out
    assert "chat:hi" in output
    assert calls == ["init", "destroy"]
    instance = FakeLLM.last_instance
    assert instance.chat_call[0] == [[{"role": "user", "content": "hi"}]]
    assert instance.chat_call[2] is True


def test_cli_non_rank0_does_not_print(monkeypatch, capsys):
    patch_cli(monkeypatch, rank=1)
    monkeypatch.setattr(
        sys,
        "argv",
        ["engine.cli", "--prompt", "hello", "--max-tokens", "1"],
    )
    cli_module.main()
    assert capsys.readouterr().out == ""


def test_cli_destroys_distributed_on_error(monkeypatch):
    calls = patch_cli(monkeypatch)

    class FailingLLM(FakeLLM):
        def generate(self, prompts, params):
            raise RuntimeError("boom")

    monkeypatch.setattr(cli_module, "LLM", FailingLLM)
    monkeypatch.setattr(
        sys, "argv", ["engine.cli", "--prompt", "hello", "--max-tokens", "1"]
    )
    with pytest.raises(RuntimeError, match="boom"):
        cli_module.main()
    assert calls == ["init", "destroy"]
