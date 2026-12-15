"""Define a Langchain LLM Factory."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from langchain_core.output_parsers import StrOutputParser
from langchain_huggingface import HuggingFaceEndpoint
from langchain_litellm import ChatLiteLLM
from langchain_ollama import OllamaLLM

from rago.model.configs.llm_config.langchain import (
    LangchainHuggingFaceConfig,
    LangchainLLMConfig,
    LangchainOllamaConfig,
)
from rago.model.configs.llm_config.litellm_proxy import (
    get_proxy_api_key,
    get_proxy_url,
    to_proxy_model,
    to_proxy_ollama_kwargs,
    use_litellm_proxy,
)

if TYPE_CHECKING:
    from langchain_core.language_models import BaseLLM
    from langchain_core.runnables import Runnable


class LangchainLLMFactory:
    """A Langchain LLM Factory."""

    @staticmethod
    def make(config: Optional[LangchainLLMConfig] = None) -> BaseLLM:
        """Make a Langchain LLM.

        :param config: The configuration of the langchain LLM to make.
        :type config: LangchainLLMConfig
        :return: The built LLM.
        :rtype: BaseLLM
        """
        if config is None:
            config = LangchainOllamaConfig()
        match config:
            case LangchainHuggingFaceConfig():
                return LangchainLLMFactory.make_huggingface_llm(config)
            case LangchainOllamaConfig():
                return LangchainLLMFactory.make_ollama_llm(config)
            case _:
                raise NotImplementedError(config)

    @staticmethod
    def make_ollama_llm(
        config: LangchainOllamaConfig,
    ) -> BaseLLM:
        """Make a langchain llm with a Ollama backend.

        Goes through the LiteLLM proxy instead of Ollama directly when ``LLM_BACKEND=litellm``.

        :param config: Configuration parameters of the langchain ollama llm to build .
        :type config: LangchainOllamaConfig
        :return: The built ollama model.
        :rtype: BaseLLM
        """
        if use_litellm_proxy():
            return LangchainLLMFactory.make_litellm_proxy_llm(config)  # type: ignore[return-value]
        return OllamaLLM(
            model=config.model_name,
            temperature=config.temperature,
            top_k=config.top_k,
            top_p=config.top_p,
            num_predict=config.max_new_tokens,
            num_ctx=config.num_ctx,
            repeat_last_n=config.repeat_last_n,
            mirostat=config.mirostat,
            mirostat_eta=config.mirostat_eta,
            mirostat_tau=config.mirostat_tau,
            base_url=config.base_url,
            client_kwargs=config.client_kwargs,
            reasoning=config.reasoning,
        )

    @staticmethod
    def make_litellm_proxy_llm(config: LangchainOllamaConfig) -> Runnable:
        """Make a langchain chat model calling an Ollama model through the LiteLLM proxy.

        Ollama options (num_ctx, mirostat, repeat_last_n, top_k, reasoning) are forwarded to Ollama by the proxy.
        The output is parsed to ``str`` to match the ``BaseLLM`` interface used by readers and agents.

        :param config: Configuration parameters of the langchain ollama llm to build.
        :type config: LangchainOllamaConfig
        :return: The chat model piped into a string output parser.
        :rtype: Runnable
        """
        chat_model = ChatLiteLLM(
            model=to_proxy_model(config.model_name),
            api_base=get_proxy_url(),
            api_key=get_proxy_api_key(),
            temperature=config.temperature,
            top_p=config.top_p,
            max_tokens=config.max_new_tokens,
            model_kwargs=to_proxy_ollama_kwargs(config),
        )
        return chat_model | StrOutputParser()

    @staticmethod
    def make_huggingface_llm(
        config: LangchainHuggingFaceConfig,
    ) -> BaseLLM:
        """Make a langchain LLM with a HuggingFace Inference API backend.

        :param config: Configuration parameters for the HuggingFace LLM.
        :type config: LangchainHuggingFaceConfig
        :return: The built HuggingFace LLM.
        :rtype: BaseLLM
        """
        kwargs: dict = {
            "repo_id": config.model_name,
            "temperature": config.temperature,
            "top_k": config.top_k,
            "top_p": config.top_p,
            "max_new_tokens": config.max_new_tokens,
        }
        if config.huggingfacehub_api_token is not None:
            kwargs["huggingfacehub_api_token"] = config.huggingfacehub_api_token
        if config.endpoint_url is not None:
            kwargs["endpoint_url"] = config.endpoint_url

        return HuggingFaceEndpoint(**kwargs)
