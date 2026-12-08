import os
from unittest.mock import patch

from src.cli.menu import _get_available_providers, select_llm_configuration


def test_get_available_providers_includes_local_by_default(monkeypatch):
    """ollama and vllm should always be available even without API keys."""
    for var in ("HF_API_KEY", "OPENROUTER_API_KEY", "API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    providers = _get_available_providers()
    assert "ollama" in providers
    assert "vllm" in providers
    assert "openai" not in providers


def test_select_llm_configuration_vllm_sets_env(monkeypatch):
    """Selecting vllm and a model should populate LLM_PROVIDER and VLLM_MODEL."""
    for var in ("HF_API_KEY", "OPENROUTER_API_KEY", "API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    providers = _get_available_providers()
    vllm_choice = str(providers.index("vllm") + 1)

    with patch("builtins.input", side_effect=[vllm_choice, "1"]):
        select_llm_configuration()

    assert os.environ["LLM_PROVIDER"] == "vllm"
    assert os.environ["VLLM_MODEL"] == "meta-llama/Meta-Llama-3-8B-Instruct"
