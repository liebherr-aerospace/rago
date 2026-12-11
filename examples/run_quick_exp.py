"""Quick smoke experiments: retriever-only and full RAG on a tiny CRAG subset, simple and pairwise optimization.

Usage:
    uv run python examples/run_quick_exp.py --mode retriever # fast no LLM (retriever only)
    uv run python examples/run_quick_exp.py --mode rag       # direct Ollama, needs TEST_OLLAMA_HOST
    uv run python examples/run_quick_exp.py --mode rag --optim pairwise  # Pairwise method
    uv run python examples/run_quick_exp.py --mode rag --n-trials 20     # more Optuna iterations
    uv run python examples/run_quick_exp.py --mode rag --backend litellm  # via the LiteLLM proxy

Results are written to examples/results/<YYYYMMDD-HHMMSS>_<experiment>/ (git-ignored), one folder per run.
--backend defaults to the LLM_BACKEND env var (ollama if unset). With litellm, LITELLM_PROXY_URL and
LITELLM_PROXY_API_KEY must be set (env or .env), see docs/installation/litellm.md. Ollama options (num_ctx,
mirostat, reasoning...) are forwarded in both modes. Model names stay bare Ollama names, so experiment names are
unchanged.
"""

from __future__ import annotations

import argparse
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from rago.dataset import RAGDataset
from rago.eval import BertScore, EvalPrompts, RetrievalF1Evaluator, SimpleLLMEvaluator
from rago.model.configs.llm_config.langchain import LangchainOllamaConfig
from rago.model.wrapper.llm_agent.langchain import LangchainLLMAgent
from rago.model.wrapper.rag.base import RAG
from rago.model.wrapper.retriever.langchain_retriever import LangchainRetrieverWrapper
from rago.optimization.manager import OptimParams, PairWiseOptunaManager, SingleOptunaManager
from rago.optimization.search_space.encoder_config_space import HFEncoderConfigSpace
from rago.optimization.search_space.llm_config_space import OllamaLLMConfigSpace
from rago.optimization.search_space.param_space import CategoricalParamSpace, FloatParamSpace, IntParamSpace
from rago.optimization.search_space.rag_config_space import RAGConfigSpace
from rago.optimization.search_space.reader_config_space import LangchainReaderConfigSpace
from rago.optimization.search_space.retriever_config_space import RetrieverConfigSpace

if TYPE_CHECKING:
    from rago.data_objects import Metric

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")
logger = logging.getLogger(__name__)

PATH_EXPERIMENTS = str(Path(__file__).parent / "results")
ENCODERS = [
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "sentence-transformers/all-MiniLM-L6-v2",
]
LLMS = ["qwen3.5:0.8b", "ministral-3:3b"]
JUDGE_LLM = LLMS[0]

OptimMethod = Literal["simple", "pairwise"]


def make_optimizer(method: OptimMethod, **kwargs: Any) -> SingleOptunaManager | PairWiseOptunaManager:  # noqa: ANN401
    """Build the optimization manager for the chosen method."""
    if method == "pairwise":
        return PairWiseOptunaManager(**kwargs)
    return SingleOptunaManager(**kwargs)


RUN_ID = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")


def experiment_name(base: str, n_trials: int, method: OptimMethod) -> str:
    """E.g. 20261211-101500_test_full_rag_pairwise_8trials (run id prefix: one new folder per run)."""
    suffix = "_pairwise" if method == "pairwise" else ""
    return f"{RUN_ID}_{base}{suffix}_{n_trials}trials"


def build_llm_judge() -> SimpleLLMEvaluator:
    """LLM judge able to compare candidates (required for pairwise on generation)."""
    judge = LangchainLLMAgent.make_from_backend(
        config=LangchainOllamaConfig(model_name=JUDGE_LLM, temperature=0.0, top_k=1, top_p=1.0),
    )
    return SimpleLLMEvaluator(judge=judge, eval_prompts=EvalPrompts())


def build_datasets(train_samples: int, test_samples: int, num_distractors: int) -> dict[str, RAGDataset]:
    """Load CRAG and return tiny train/test splits."""
    full_ds = cast("RAGDataset", RAGDataset.load_dataset("crag"))
    datasets = full_ds.split_dataset([0.5, 0.5], split_names=["train", "test"], seed=42)
    return {
        "train": datasets["train"].sample(train_samples, seed=42, num_distractor_documents_per_sample=num_distractors),
        "test": datasets["test"].sample(test_samples, seed=42, num_distractor_documents_per_sample=num_distractors),
    }


def mean_scores(evals: list[list[Metric]]) -> list[float]:
    """Mean score per test evaluator."""
    return [sum(m.score for m in ev) / len(ev) for ev in evals if ev]


def build_retriever_space() -> RetrieverConfigSpace:
    """Vector-only space: no OpenSearch needed for BM25."""
    return RetrieverConfigSpace(
        retriever_type_name=CategoricalParamSpace(choices=["VectorIndexRetriever"]),
        top_k=IntParamSpace(low=1, high=5),
        score_threshold=FloatParamSpace(low=0.0, high=0.5),
        encoder=HFEncoderConfigSpace(
            model_name=CategoricalParamSpace(name="encoder_model_name", choices=ENCODERS),
        ),
    )


def run_retriever_only(datasets: dict[str, RAGDataset], n_trials: int, method: OptimMethod) -> None:
    """Optimise the retriever alone with the relevancy metric (no LLM call)."""
    evaluator = RetrievalF1Evaluator()
    if method == "pairwise":
        logger.warning("RetrievalF1Evaluator is independent: pairwise gives the same scores as simple.")
    optimizer = make_optimizer(
        method,
        params=OptimParams(
            path_experiments=PATH_EXPERIMENTS,
            experiment_name=experiment_name("test_retriever_only", n_trials, method),
            n_startup_trials=max(1, n_trials // 2),
            n_iter=n_trials,
        ),
        datasets=datasets,
        optim_evaluator=evaluator,
        test_evaluators=[evaluator],
        model_cls=LangchainRetrieverWrapper,
        config_space=build_retriever_space(),
    )
    optimizer.optimize()
    result = optimizer.test()
    logger.info("[RETRIEVER-ONLY] train=%.4f test=%s", result.train_score, mean_scores(result.evals))
    logger.info("[RETRIEVER-ONLY] best config: %s", result.config)


def run_full_rag(datasets: dict[str, RAGDataset], n_trials: int, method: OptimMethod) -> None:
    """Optimise retriever + reader with BERTScore (simple) or an LLM judge (pairwise)."""
    bert_score = BertScore("f1")
    optim_evaluator = build_llm_judge() if method == "pairwise" else bert_score
    config_space = RAGConfigSpace(
        retriever_space=build_retriever_space(),
        reader_space=LangchainReaderConfigSpace(
            llm_config=OllamaLLMConfigSpace(model_name=CategoricalParamSpace(choices=LLMS)),
        ),
    )
    optimizer = make_optimizer(
        method,
        params=OptimParams(
            path_experiments=PATH_EXPERIMENTS,
            experiment_name=experiment_name("test_full_rag", n_trials, method),
            n_startup_trials=max(1, n_trials // 2),
            n_iter=n_trials,
        ),
        datasets=datasets,
        optim_evaluator=optim_evaluator,
        test_evaluators=[bert_score, RetrievalF1Evaluator()],
        model_cls=RAG,
        config_space=config_space,
    )
    optimizer.optimize()
    result = optimizer.test()
    logger.info("[FULL RAG] train=%.4f test=%s", result.train_score, mean_scores(result.evals))
    logger.info("[FULL RAG] best config: %s", result.config)


def main() -> None:
    """Parse args and run the selected quick experiment(s)."""
    parser = argparse.ArgumentParser(description="Quick retriever-only / full RAG smoke experiments")
    parser.add_argument("--mode", choices=["retriever", "rag"], default="retriever")
    parser.add_argument("--optim", choices=["simple", "pairwise"], default="simple")
    parser.add_argument(
        "--backend",
        choices=["ollama", "litellm"],
        default=os.environ.get("LLM_BACKEND", "ollama"),
        help="LLM calls: direct Ollama or through the LiteLLM proxy (default: LLM_BACKEND env var or ollama)",
    )
    parser.add_argument("--n-trials", type=int, default=8)
    parser.add_argument("--train-samples", type=int, default=5)
    parser.add_argument("--test-samples", type=int, default=5)
    parser.add_argument("--num-distractors", type=int, default=5)
    args = parser.parse_args()
    os.environ["LLM_BACKEND"] = args.backend
    logger.info("LLM backend: %s", args.backend)

    datasets = build_datasets(args.train_samples, args.test_samples, args.num_distractors)
    if args.mode == "retriever":
        run_retriever_only(datasets, args.n_trials, args.optim)
    else:
        run_full_rag(datasets, args.n_trials, args.optim)


if __name__ == "__main__":
    main()
