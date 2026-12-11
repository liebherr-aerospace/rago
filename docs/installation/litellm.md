# LiteLLM proxy

Instead of calling Ollama directly, RAGO can send all its **LLM** calls (readers, LLM judges) through a
[LiteLLM proxy](https://docs.litellm.ai/docs/simple_proxy) exposing an OpenAI-compatible API (`/v1/chat/completions`).
The proxy routes the requests to the Ollama instances behind it.

>Note: Embedding models (encoders) do not go through the proxy.
> - By default they are HuggingFace models (`HFEncoderConfigSpace`, e.g. `BAAI/bge-m3`) run **locally** with `sentence-transformers`,
> - so neither Ollama nor LiteLLM is needed for them.
> - Only the Ollama encoders (`OllamaLangchainEncoderConfig`, `OllamaLlamaIndexEncoderConfig`, Qdrant `encoder_provider="ollama"`) call Ollama directly through `TEST_OLLAMA_HOST`.

## 1. Install

[Install RAGO](ollama.md#1-install-rago) with `uv sync`: the client libraries
([`litellm`](https://docs.litellm.ai/docs/), [`langchain-litellm`](https://python.langchain.com/docs/integrations/chat/litellm/),
[`llama-index-llms-litellm`](https://docs.llamaindex.ai/en/stable/examples/llm/litellm/)) and `python-dotenv` are
regular dependencies. No Ollama server is needed on your machine.

If you need to deploy your own proxy, see the
[LiteLLM proxy quick start](https://docs.litellm.ai/docs/proxy/quick_start) and the
[Ollama provider](https://docs.litellm.ai/docs/providers/ollama) docs.

## 2. Configure

Set the following variables in your shell or in a `.env` file at the repository root (git-ignored, loaded with
`python-dotenv`; see `.env.example`). **Never commit the API key.**

| Variable | Description |
|---|---|
| `LLM_BACKEND` | `ollama` (default, direct calls) or `litellm` (calls through the proxy). |
| `LITELLM_PROXY_URL` | Base URL of the proxy, e.g. `https://litellm.example.com`. |
| `LITELLM_PROXY_API_KEY` | Your LiteLLM virtual key, sent as a Bearer token. |
| `LITELLM_OLLAMA_INSTANCE` | Ollama instance prefix known by the proxy: `ollama` (default), `ollama-gpu1`, `ollama-gpu2`... (names defined in the proxy config) |

```bash
LLM_BACKEND=litellm
LITELLM_PROXY_URL=https://litellm.example.com
LITELLM_PROXY_API_KEY=<your-virtual-key>
```

A missing URL or key raises an explicit error when an LLM is built.

## Model names

Keep the **bare Ollama names** in configs and search spaces (e.g. `qwen3.5:0.8b`): RAGO adds the prefixes
itself and calls `litellm_proxy/<LITELLM_OLLAMA_INSTANCE>/<model>`, e.g. `litellm_proxy/ollama/qwen3.5:0.8b`.
Experiment names and output files therefore do not depend on the backend.

For your own scripts:

- `litellm` library: `model="litellm_proxy/ollama/<model>"`, `api_base=<proxy url>`, `api_key=<key>`.
  Do **not** pass `ollama/<model>` directly to `litellm` (it would use the native Ollama API).
- `openai` SDK: `OpenAI(base_url="<proxy url>/v1", api_key=<key>)`, `model="ollama/<model>"`.

## Ollama options and reasoning

The Ollama options of the configs and search spaces (`num_ctx`, `mirostat`, `mirostat_eta`, `mirostat_tau`,
`repeat_last_n`, `top_k`) are also sent in proxy mode: the `litellm` client puts these non-OpenAI params in the
request body and the proxy's `ollama/` provider forwards them in the Ollama `options`.

`reasoning` is sent as the OpenAI `reasoning_effort` param, which the proxy maps to Ollama `think`:
`reasoning=False` -> `"none"` (`think=False`), `True` -> `"medium"` (`think=True`), `None` -> not sent.

In your own scripts: `litellm.completion(model="litellm_proxy/ollama/<model>", ..., num_ctx=8192,
reasoning_effort="none")`, or with the `openai` SDK `extra_body={"num_ctx": 8192}` and `reasoning_effort="none"`.

> Warning: Whether the server applies a given option depends on the proxy configuration (e.g. `num_ctx` was previously reported as not settable per request; the server default context accepts more than 40k tokens). Check with a short request if an option matters for your experiment.

## Known limitations

- **Text only**: any request containing an image currently fails server-side, RAGO only sends text prompts.
- `/v1/models` returns an empty list: routing is generic (`ollama/*`), this is expected.
- The former pass-through routes (`/cpu`, `/g1`, `/g2`...) no longer exist.

## Quick check (one short request)

```bash
LLM_BACKEND=litellm uv run python -c "from rago.model.constructors.langchain.llm_factory import LangchainLLMFactory as F; \
from rago.model.configs.llm_config.langchain import LangchainOllamaConfig as C; \
print(F.make(C(model_name='qwen3.5:0.8b', max_new_tokens=16)).invoke('Say hello.'))"
```
