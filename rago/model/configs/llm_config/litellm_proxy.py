"""Centralized configuration of the internal LiteLLM proxy used as an alternative to direct Ollama calls.

Environment variables (can also be set in a git-ignored ``.env`` file):

* ``LLM_BACKEND``: ``ollama`` (default, direct Ollama calls) or ``litellm`` (calls through the proxy).
* ``LITELLM_PROXY_URL``: Base URL of the LiteLLM proxy.
* ``LITELLM_PROXY_API_KEY``: Virtual key of the proxy, sent as a Bearer token.
* ``LITELLM_OLLAMA_INSTANCE``: Ollama instance prefix known by the proxy (default ``ollama``).
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

from dotenv import load_dotenv

if TYPE_CHECKING:
    from rago.model.configs.llm_config.langchain import LangchainOllamaConfig
    from rago.model.configs.llm_config.llama_index import LlamaIndexOllamaConfig

load_dotenv()

BACKENDS = ("ollama", "litellm")


def use_litellm_proxy() -> bool:
    """Whether LLM calls must go through the LiteLLM proxy instead of Ollama directly.

    :raises ValueError: If ``LLM_BACKEND`` holds an unknown value.
    :return: True if ``LLM_BACKEND=litellm``.
    :rtype: bool
    """
    backend = os.environ.get("LLM_BACKEND", "ollama").strip().lower()
    if backend not in BACKENDS:
        msg = f"Invalid LLM_BACKEND={backend!r}, expected one of {BACKENDS}."
        raise ValueError(msg)
    return backend == "litellm"


def _require_env(name: str) -> str:
    """Return the value of a required proxy environment variable.

    :param name: Name of the environment variable.
    :type name: str
    :raises ValueError: If the variable is unset or empty.
    :return: The stripped value of the variable.
    :rtype: str
    """
    value = os.environ.get(name, "").strip()
    if not value:
        msg = f"Environment variable {name} is required when LLM_BACKEND=litellm (set it or add it to .env)."
        raise ValueError(msg)
    return value


def get_proxy_url() -> str:
    """Return the LiteLLM proxy base URL read from ``LITELLM_PROXY_URL``.

    :return: The proxy URL.
    :rtype: str
    """
    return _require_env("LITELLM_PROXY_URL").rstrip("/")


def get_proxy_api_key() -> str:
    """Return the LiteLLM proxy virtual key read from ``LITELLM_PROXY_API_KEY``.

    :return: The proxy API key.
    :rtype: str
    """
    return _require_env("LITELLM_PROXY_API_KEY")


def to_proxy_model(model_name: str) -> str:
    """Map a bare Ollama model name to its name for the litellm client, e.g. ``litellm_proxy/ollama/qwen3.5:0.8b``.

    :param model_name: Bare Ollama model name (e.g. ``qwen3.5:0.8b``).
    :type model_name: str
    :return: The model name prefixed with ``litellm_proxy/`` and the Ollama instance.
    :rtype: str
    """
    instance = os.environ.get("LITELLM_OLLAMA_INSTANCE", "ollama").strip().strip("/") or "ollama"
    return f"litellm_proxy/{instance}/{model_name}"


def to_proxy_ollama_kwargs(config: LangchainOllamaConfig | LlamaIndexOllamaConfig) -> dict[str, Any]:
    """Build the Ollama-specific request params forwarded by the proxy to Ollama.

    The litellm client sends non-OpenAI params (``num_ctx``, ``mirostat``...) in the request body and the proxy's
    ``ollama/`` provider puts them in the Ollama ``options``. ``reasoning`` is sent as ``reasoning_effort``, which the
    proxy maps to Ollama ``think`` (``"none"`` -> ``think=False``); ``None`` lets the server decide.

    :param config: The Ollama LLM config.
    :type config: LangchainOllamaConfig | LlamaIndexOllamaConfig
    :return: The params to pass as extra kwargs to the litellm client.
    :rtype: dict[str, Any]
    """
    kwargs: dict[str, Any] = {
        "top_k": config.top_k,
        "num_ctx": config.num_ctx,
        "repeat_last_n": config.repeat_last_n,
        "mirostat": config.mirostat,
        "mirostat_eta": config.mirostat_eta,
        "mirostat_tau": config.mirostat_tau,
    }
    if config.reasoning is not None:
        kwargs["reasoning_effort"] = "medium" if config.reasoning else "none"
    return {k: v for k, v in kwargs.items() if v is not None}
