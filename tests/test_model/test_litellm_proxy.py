"""Test the LiteLLM proxy switch of the LLM factories (no network call)."""

import pytest
from langchain_litellm import ChatLiteLLM
from langchain_ollama import OllamaLLM
from llama_index.llms.litellm import LiteLLM

from rago.model.configs.llm_config.langchain import LangchainOllamaConfig
from rago.model.configs.llm_config.litellm_proxy import get_proxy_api_key, to_proxy_ollama_kwargs, use_litellm_proxy
from rago.model.configs.llm_config.llama_index import LlamaIndexOllamaConfig
from rago.model.constructors.langchain.llm_factory import LangchainLLMFactory
from rago.model.constructors.llama_index.llm_factory import LLamaIndexLLMFactory

PROXY_URL = "https://proxy.example"


@pytest.fixture
def proxy_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_BACKEND", "litellm")
    monkeypatch.setenv("LITELLM_PROXY_URL", PROXY_URL + "/")
    monkeypatch.setenv("LITELLM_PROXY_API_KEY", "secret")
    monkeypatch.setenv("LITELLM_OLLAMA_INSTANCE", "ollama-gpu1")


def test_ollama_is_default_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_BACKEND", raising=False)
    assert not use_litellm_proxy()
    assert isinstance(LangchainLLMFactory.make(LangchainOllamaConfig()), OllamaLLM)


def test_invalid_backend_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_BACKEND", "foo")
    with pytest.raises(ValueError, match="LLM_BACKEND"):
        use_litellm_proxy()


@pytest.mark.usefixtures("proxy_env")
def test_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LITELLM_PROXY_API_KEY")
    with pytest.raises(ValueError, match="LITELLM_PROXY_API_KEY"):
        get_proxy_api_key()


@pytest.mark.usefixtures("proxy_env")
def test_langchain_factory_uses_proxy() -> None:
    config = LangchainOllamaConfig(model_name="qwen3.5:0.8b", num_ctx=4096, mirostat=1, mirostat_eta=0.1)
    llm = LangchainLLMFactory.make(config)
    chat_model = llm.first  # type: ignore[attr-defined]
    assert isinstance(chat_model, ChatLiteLLM)
    assert chat_model.model == "litellm_proxy/ollama-gpu1/qwen3.5:0.8b"
    assert chat_model.api_base == PROXY_URL
    assert chat_model.model_kwargs == {
        "top_k": 40,
        "num_ctx": 4096,
        "repeat_last_n": 64,
        "mirostat": 1,
        "mirostat_eta": 0.1,
        "reasoning_effort": "none",
    }


@pytest.mark.parametrize(("reasoning", "effort"), [(True, "medium"), (False, "none"), (None, None)])
def test_reasoning_forwarded_as_reasoning_effort(*, reasoning: bool | None, effort: str | None) -> None:
    kwargs = to_proxy_ollama_kwargs(LlamaIndexOllamaConfig(reasoning=reasoning))
    assert kwargs.get("reasoning_effort") == effort


@pytest.mark.usefixtures("proxy_env")
def test_llama_index_factory_uses_proxy() -> None:
    llm = LLamaIndexLLMFactory.make(LlamaIndexOllamaConfig(model_name="qwen3.5:0.8b"))
    assert isinstance(llm, LiteLLM)
    assert llm.model == "litellm_proxy/ollama-gpu1/qwen3.5:0.8b"
    all_kwargs = llm._get_all_kwargs()  # noqa: SLF001
    assert all_kwargs["api_base"] == PROXY_URL
    assert all_kwargs["num_ctx"] == LlamaIndexOllamaConfig().num_ctx
    assert all_kwargs["reasoning_effort"] == "none"
