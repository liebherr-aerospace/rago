# Evaluators

**Evaluators** are the core components that measure the quality of RAG system outputs by comparing generated answers against expected results or ground truth. RAGO provides multiple evaluation strategies—from simple metric-based evaluators (BERTScore, SimilarityScore) to LLM-as-judge evaluators—allowing you to choose the most appropriate method for your use case and optimize toward specific quality criteria.


## Base Evaluators

Evaluators are used to evaluate model outputs (`RAGOutput`, `RetrievalOutput`, `GenerationOutput`). Each evaluator returns **a single `Metric`** whose `score` is the value optimized by the optimization managers (some metrics carry extra fields, e.g. `precision` / `recall` for `RetrievalF1Metric`).

Evaluation takes two steps: build the evaluator reference from an `EvalSample`, then evaluate one output (`evaluate`) or several outputs at once (`evaluate_n_wise`):

```python
reference = evaluator.get_evaluator_reference(eval_sample)
metric = evaluator.evaluate(output, reference)                      # Metric
metrics = evaluator.evaluate_n_wise([output_1, output_2], reference)  # list[Metric]
```

To get all the available evaluators simply run:

```python
from rago.eval.base import BaseEvaluator

BaseEvaluator.list_available_evaluators()
# Returns: ['precision', 'relevancy', 'f1', 'bert_score', 'similarity', 'simple_judge', 'cot_evaluator']
```

To load a specific evaluator simply call `load` from the BaseEvaluator with the evaluator name:
```python
from rago.eval.base import BaseEvaluator

evaluator = BaseEvaluator.load("bert_score", metric="f1")  # kwargs are passed to the constructor
```

## Available Evaluators

### BERTScore

The **BERTScore** evaluator uses BERT-based embeddings to compute the similarity between generated and reference answers. The metric to optimize (`"precision"`, `"recall"` or `"f1"`) is chosen at instantiation; the two others are returned in `additional_scores`.

```python
from rago.eval import BertScore
from rago.data_objects import EvalSample, RAGOutput

evaluator = BertScore("f1")
eval_sample = EvalSample(query="How old is thomas?", reference_answer="Thomas is 12 years old.")
output = RAGOutput(retrieved_context=[], answer="Thomas is 12.")

metric = evaluator.evaluate(output, evaluator.get_evaluator_reference(eval_sample))
print(metric.score)              # BERTScore F1
print(metric.additional_scores)  # {"precision": ..., "recall": ...}
```

**Key features:**
- Returns a `BertScoreMetric`: `score` (chosen metric) + `additional_scores`
- Based on BERT embeddings and cosine similarity
- Independent evaluator (pairwise evaluation = 2 sequential evaluations)
- Requires reference answer in the `EvalSample`

### SimilarityScore

The **SimilarityScore** evaluator uses sentence transformers to compute the cosine similarity between generated and reference answers. It's faster than BERTScore and returns a single similarity score.

```python
from rago.eval import SimilarityScore
from rago.data_objects import EvalSample, RAGOutput

# Default model: Qwen/Qwen3-Embedding-0.6B
evaluator = SimilarityScore()

# Or specify a custom model
evaluator = SimilarityScore(model_name="BAAI/bge-large-en-v1.5")

eval_sample = EvalSample(query="How old is thomas?", reference_answer="Thomas is 12 years old.")
output = RAGOutput(retrieved_context=[], answer="Thomas is 12.")

metric = evaluator.evaluate(output, evaluator.get_evaluator_reference(eval_sample))
print(metric.score)  # Cosine similarity score
```

**Key features:**
- Returns a `Metric` whose `score` is the cosine similarity between embeddings
- Configurable sentence transformer model
- Fast evaluation with normalized embeddings
- Independent evaluator
- Requires reference answer in the `EvalSample`

### Retrieval evaluators

The retrieval evaluators evaluate only the retrieved context (obtained by the RAG based on the query) compared to the source context (used by the generator to generate the query). There is one evaluator per metric:

| Evaluator | Registry name | `score` |
|-----------|---------------|---------|
| `RetrievalRecallEvaluator` | `relevancy` | proportion of the source context that is in the retrieved context |
| `RetrievalPrecisionEvaluator` | `precision` | proportion of the retrieved chunks that match a source chunk |
| `RetrievalF1Evaluator` | `f1` | harmonic mean of recall and precision (`RetrievalF1Metric` also exposes `recall` and `precision`) |

A retrieved chunk matches a source chunk if it contains it and `len(retrieved) / len(source) <= max_ratio` (constructor argument, default `1.0`, i.e. exact match).
Using these evaluators requires an `EvalSample` with `context`:
```python
from rago.data_objects import Document, EvalSample
from rago.eval import RetrievalF1Evaluator

eval_sample = EvalSample("How old is thomas", context=[Document("Thomas is 12."), Document("Thomas was born 12 years ago.")])

evaluator = RetrievalF1Evaluator()
```
Below is an example of its usage:
```python
from rago.data_objects import RAGOutput, RetrievedContext

output = RAGOutput(retrieved_context=[RetrievedContext("Thomas is 12."), RetrievedContext("Paris is in France.")], answer="")
metric = evaluator.evaluate(output, evaluator.get_evaluator_reference(eval_sample))
metric.score      # Output: 0.5 (F1)
metric.recall     # Output: 0.5
metric.precision  # Output: 0.5
```
The output has retrieved 1 out of the 2 source contexts (recall = 0.5), and 1 out of its 2 retrieved chunks is relevant (precision = 0.5).

If the `EvalSample` has no context, all metrics are 1. If it has context but nothing was retrieved, all metrics are 0.

> [!TIP]
> When optimizing a retriever, prefer `RetrievalF1Evaluator`: optimizing the recall alone pushes towards a large `top_k`.

**Key features:**
- Evaluates retrieval quality, not answer quality
- Independent evaluators
- Require `context` in the `EvalSample`

## Independent vs Dependent Evaluators

The retrieval evaluators are independent evaluators.
This means evaluating two outputs with `evaluate_n_wise` is the same as evaluating both outputs independently:
```python
from rago.data_objects import Document, EvalSample, RAGOutput, RetrievedContext
from rago.eval import RetrievalF1Evaluator

eval_sample = EvalSample("How old is thomas", context=[Document("Thomas is 12."), Document("Thomas was born 12 years ago.")])
evaluator = RetrievalF1Evaluator()
reference = evaluator.get_evaluator_reference(eval_sample)

output_1 = RAGOutput(retrieved_context=[RetrievedContext("Thomas is 12.")], answer="")
output_2 = RAGOutput(retrieved_context=[RetrievedContext("Thomas is 13.")], answer="")

eval_result_1 = evaluator.evaluate(output_1, reference)
eval_result_2 = evaluator.evaluate(output_2, reference)

pairwise_eval_result_1, pairwise_eval_result_2 = evaluator.evaluate_n_wise([output_1, output_2], reference)

assert eval_result_1.score == pairwise_eval_result_1.score
assert eval_result_2.score == pairwise_eval_result_2.score
```

More generally, any Evaluator in RAGO is either an independent evaluator or a dependent evaluator:

- **Independent evaluators** inherit from `BaseIndependentEvaluator`. This implies that the pairwise evaluation is just two sequential direct evaluations. This is why the example above is true.

  **Mathematical property (symmetry):** For an independent evaluator $e$, the evaluation function satisfies:

  $$e(x, y) = e(y, x)$$

  This means that evaluating output $x$ against output $y$ gives the same result as evaluating $y$ against $x$. More precisely, for independent evaluators:

  $$e(x, y) = (e_{\text{individual}}(x), e_{\text{individual}}(y))$$

  where $e_{\text{individual}}$ is the individual evaluation function applied to each output separately.

  - Examples: `BertScore`, `SimilarityScore`, `RetrievalF1Evaluator`, `RetrievalPrecisionEvaluator`, `RetrievalRecallEvaluator`

- **Dependent evaluators** inherit from `BaseDependentEvaluator`. This means that the example above would not hold (pairwise evaluation produces different results than individual evaluations).

  **Mathematical property (asymmetry):** For a dependent evaluator $e$, the evaluation function does **not** satisfy symmetry:

  $$e(x, y) \neq e(y, x)$$

  This is because the evaluator considers the *relative* comparison between outputs. For instance, an LLM judge may score output $x$ higher when compared directly to output $y$, but the absolute scores can differ from individual evaluations:

  $$e(x, y) \neq (e_{\text{individual}}(x), e_{\text{individual}}(y))$$

  The order matters: which output is presented first can influence the judgment.

  - Examples: `SimpleLLMEvaluator`, `CoTLLMEvaluator`


## LLM-as-Judge Evaluators

LLM evaluators are evaluators that use a Large Language Model to generate scores. These are **dependent evaluators** because the LLM can provide different scores when comparing outputs pairwise versus evaluating them individually.

### SimpleLLMEvaluator

> [!CAUTION]
> In the following subsection we present the `SimpleLLMEvaluator` only. Several LLM Evaluator shall be implemented.

The `SimpleLLMEvaluator` is an evaluator that uses an LLM to output a score between `min_score` and `max_score`.
This evaluator only outputs a score without explanation.

The evaluators can be instantiated with the same logics as `DatasetGenerator`:

**Default Instantiation:**
```python
from rago.eval import SimpleLLMEvaluator

evaluator = SimpleLLMEvaluator()  # or SimpleLLMEvaluator.make()
```
The default judge follows the `LLM_BACKEND` environment variable (direct Ollama or LiteLLM proxy, see [LiteLLM proxy](../../installation/litellm.md)).

**Instantiation with a LLMConfig:**
```python
from rago.eval import SimpleLLMEvaluator
from rago.eval.generation_evaluator.llm_evaluator.base import LLMEvaluatorConfig
from rago.model.configs.llm_config.langchain import LangchainOllamaConfig

llm_config = LangchainOllamaConfig(model_name="smollm2:1.7b", temperature= 0.0)
evaluator_config = LLMEvaluatorConfig(judge = llm_config)
evaluator = SimpleLLMEvaluator.make(evaluator_config)
```

**Instantiation with an existing LLM:**

```python
from rago.eval import SimpleLLMEvaluator
from rago.model.configs.llm_config.langchain import LangchainOllamaConfig
from rago.model.wrapper.llm_agent.llm_agent_factory import LLMAgentFactory

llm_config = LangchainOllamaConfig(model_name="phi3:3.8b-mini-128k-instruct-q8_0")
llm_agent = LLMAgentFactory.make(llm_config)
evaluator = SimpleLLMEvaluator(llm_agent)
```

**Usage examples:**

1. **Individual evaluation:**

    ```python
    from rago.data_objects import EvalSample, RAGOutput

    eval_sample = EvalSample(query="How old is thomas?")
    reference = evaluator.get_evaluator_reference(eval_sample)
    metric = evaluator.evaluate(RAGOutput(retrieved_context=[], answer="Thomas is 12."), reference)
    metric.score      # LLM-judged score between min_score and max_score
    metric.error_msg  # set if the judge answer could not be parsed
    ```

2. **N-wise evaluation (pairwise or more):**

    ```python
    from rago.data_objects import EvalSample, RAGOutput

    eval_sample = EvalSample(query="How old is thomas")
    rag_output_1 = RAGOutput(retrieved_context=[], answer="Thomas is 12.")
    rag_output_2 = RAGOutput(retrieved_context=[], answer="Thomas is 13.")

    eval_results = evaluator.evaluate_n_wise([rag_output_1, rag_output_2], evaluator.get_evaluator_reference(eval_sample))
    print(eval_results[0].score, eval_results[1].score)
    ```

**Key features:**
- Returns an `LLMMetric`: `score` (LLM-judged) and `error_msg`
- Dependent evaluator (pairwise evaluation can differ from individual)
- Configurable LLM backend
- Useful for nuanced quality assessment


## Summary Table

| Evaluator | Type | `score` | Requires Reference | Requires Context | Requires Answer | Speed |
|-----------|------|---------|-------------------|------------------|-----------------|-------|
| `BertScore` | Independent | precision, recall or f1 (chosen) | ✅ | ❌ | ✅ | Fast |
| `SimilarityScore` | Independent | cosine similarity | ✅ | ❌ | ✅ | Very Fast |
| `RetrievalRecallEvaluator` | Independent | recall | ❌ | ✅ | ❌ | Very Fast |
| `RetrievalPrecisionEvaluator` | Independent | precision | ❌ | ✅ | ❌ | Very Fast |
| `RetrievalF1Evaluator` | Independent | f1 (+ recall, precision) | ❌ | ✅ | ❌ | Very Fast |
| `SimpleLLMEvaluator` | Dependent | LLM-judged score | ❌ | ❌ | ✅ | Slow (LLM) |
| `CoTLLMEvaluator` | Dependent | LLM-judged score with reasoning | ❌ | ❌ | ✅ | Slow (LLM) |


## 📚 Related Documentation

- 📊 [Metrics](metrics.md)
- ⚙️ [RAG Configurations](../rag/rag_configuration.md)
