"""Define a LLMBuilder that build Llama_index LLMs."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from llama_index.llms.litellm import LiteLLM
from llama_index.llms.ollama import Ollama
from ollama import Client

from rago.model.configs.llm_config.litellm_proxy import (
    get_proxy_api_key,
    get_proxy_url,
    to_proxy_model,
    to_proxy_ollama_kwargs,
    use_litellm_proxy,
)
from rago.model.configs.llm_config.llama_index import LlamaIndexOllamaConfig

if TYPE_CHECKING:
    from llama_index.core.llms import LLM

    from rago.model.configs.llm_config.llama_index import LLMConfig


class LLamaIndexLLMFactory:
    """LLMBuilder that builds LlamaIndex LLMs."""

    @staticmethod
    def make(config: Optional[LLMConfig] = None) -> LLM:
        """Build LlamaIndex llm with config.

        :param config: Configuration of the LLamaIndex LLM to build.
        :type config: dict
        :return: The built llama-index LLM.
        :rtype: LLM
        """
        if config is None:
            config = LlamaIndexOllamaConfig()
        match config:
            case LlamaIndexOllamaConfig():
                return LLamaIndexLLMFactory.make_ollama(config)
            case _:
                raise TypeError(config)

    @staticmethod
    def make_ollama(
        config: LlamaIndexOllamaConfig,
        keep_alive: Optional[float] = None,
        timeout: Optional[int] = None,
    ) -> LLM:
        """Build an llamaIndex LLM with an Ollama backend.

        Goes through the LiteLLM proxy instead of Ollama directly when ``LLM_BACKEND=litellm``.

        :param config: Configuration parameters of the llama-Index Ollama llm.
        :type config: LlamaIndexOllamaConfig
        :param keep_alive: Duration time to keep the LLM on the Ollama server without calls, defaults to None.
        :type keep_alive: Optional[float], optional
        :param timeout: Max time to wait for an answer from the LLM on the Ollama server, defaults to None.
        :type timeout: Optional[int], optional
        :return: The built LLM.
        :rtype: LLM
        """
        if use_litellm_proxy():
            return LLamaIndexLLMFactory.make_litellm_proxy(config, timeout=timeout)
        client = Client(host=config.base_url, timeout=timeout, verify=False)
        return Ollama(
            model=config.model_name,
            base_url=config.base_url,
            temperature=config.temperature,
            additional_kwargs={
                "num_ctx": config.num_ctx,
                "top_k": config.top_k,
                "top_p": config.top_p,
                "num_predict": config.max_new_tokens,
                "repeat_last_n": config.repeat_last_n,
                "mirostat": config.mirostat,
                "mirostat_eta": config.mirostat_eta,
                "mirostat_tau": config.mirostat_tau,
            },
            client=client,
            keep_alive=keep_alive,
            thinking=config.reasoning,
        )

    @staticmethod
    def make_litellm_proxy(config: LlamaIndexOllamaConfig, timeout: Optional[int] = None) -> LLM:
        """Build an llamaIndex LLM calling an Ollama model through the LiteLLM proxy.

        Ollama options (num_ctx, mirostat, repeat_last_n, top_k, reasoning) are forwarded to Ollama by the proxy,
        keep_alive is not.

        :param config: Configuration parameters of the llama-Index Ollama llm.
        :type config: LlamaIndexOllamaConfig
        :param timeout: Max time to wait for an answer from the proxy, defaults to None.
        :type timeout: Optional[int], optional
        :return: The built LLM.
        :rtype: LLM
        """
        additional_kwargs: dict = {"top_p": config.top_p, **to_proxy_ollama_kwargs(config)}
        if timeout is not None:
            additional_kwargs["timeout"] = timeout
        return LiteLLM(
            model=to_proxy_model(config.model_name),
            api_base=get_proxy_url(),
            api_key=get_proxy_api_key(),
            temperature=config.temperature,
            max_tokens=config.max_new_tokens,
            additional_kwargs=additional_kwargs,
        )
