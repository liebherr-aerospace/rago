# Ollama

RAGO calls LLMs (readers, LLM judges, dataset generator) and optionally Ollama embedding models through an
[Ollama](https://ollama.com) server. By default, the calls go **directly** to Ollama; they can also go through a
[LiteLLM proxy](litellm.md).

## 1. Install RAGO

RAGO uses [uv](https://docs.astral.sh/uv/getting-started/installation/) to manage its dependencies:

```bash
pipx install uv          # or: curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/liebherr-aerospace/rago.git
cd rago
uv sync
```

## 2. Install and run an Ollama server

Skip this step if you use a shared Ollama server or the [LiteLLM proxy](litellm.md).

- Download and install Ollama: [https://ollama.com/download](https://ollama.com/download)
  (Linux: `curl -fsSL https://ollama.com/install.sh | sh`).
- Docker alternative: [ollama/ollama image](https://hub.docker.com/r/ollama/ollama).
- Start the server (listens on `http://localhost:11434` by default):

```bash
ollama serve
```

- Pull the models used by your experiments (see the [model library](https://ollama.com/library)):

```bash
ollama pull qwen3.5:0.8b
ollama pull ministral-3:3b
```

More details: [Ollama documentation](https://github.com/ollama/ollama/tree/main/docs).

## 3. Point RAGO to the server

```bash
export TEST_OLLAMA_HOST="http://localhost:11434"   # or your shared Ollama endpoint
```

The variable is read by the LLM and encoder configs (`base_url`). Keep `LLM_BACKEND` unset (or `ollama`) to call
Ollama directly.

## Quick check

```bash
uv run python -c "from rago.model.constructors.langchain.llm_factory import LangchainLLMFactory as F; \
from rago.model.configs.llm_config.langchain import LangchainOllamaConfig as C; \
print(F.make(C(model_name='qwen3.5:0.8b', max_new_tokens=16)).invoke('Say hello.'))"
```
