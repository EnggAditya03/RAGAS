from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, Iterable

import pandas as pd
from datasets import Dataset

from config import JudgeConfig, get_ollama_embedding_model, get_openai_embedding_model


class EvaluationError(RuntimeError):
    pass


@dataclass(frozen=True)
class EvaluationSummary:
    results: pd.DataFrame
    averages: dict[str, float]


def run_ragas_evaluation(
    df: pd.DataFrame,
    selected_metrics: Iterable[str],
    judge: JudgeConfig,
    status_callback: Callable[[str], None] | None = None,
) -> EvaluationSummary:
    selected_metric_names = list(selected_metrics)
    _report(status_callback, f"Preparing dataset with {len(df)} row(s).")
    ragas_df = _to_ragas_dataframe(df)
    dataset = Dataset.from_pandas(ragas_df.reset_index(drop=True), preserve_index=False)
    _report(status_callback, f"Configuring {judge.provider} judge model.")
    llm = _build_llm(judge)
    embeddings = _build_embeddings(judge, selected_metric_names, status_callback)

    score_frames = []
    total_metrics = len(selected_metric_names)
    for index, metric_name in enumerate(selected_metric_names, start=1):
        metric = _load_metric(metric_name)
        _report(status_callback, f"Running {metric_name} ({index}/{total_metrics}).")
        try:
            from ragas import evaluate

            result = evaluate(
                dataset,
                metrics=[metric],
                llm=llm,
                embeddings=embeddings,
                raise_exceptions=True,
                show_progress=False,
            )
        except Exception as exc:  # RAGAS/provider exceptions should be UI-safe.
            raise EvaluationError(_format_evaluation_exception(metric_name, exc)) from exc

        score_df = _result_to_dataframe(result)
        if metric_name not in score_df.columns and len(score_df.columns) == 1:
            score_df = score_df.rename(columns={score_df.columns[0]: metric_name})
        if metric_name in score_df.columns:
            score_df = score_df.loc[:, [metric_name]]
        score_frames.append(score_df.reset_index(drop=True))
        _report(status_callback, f"Finished {metric_name}.")

    score_df = pd.concat(score_frames, axis=1) if score_frames else pd.DataFrame()
    score_df = score_df.loc[:, ~score_df.columns.duplicated()]
    if score_df.empty:
        raise EvaluationError("RAGAS returned no per-row scores.")
    if score_df.apply(pd.to_numeric, errors="coerce").isna().all().all():
        raise EvaluationError(
            "RAGAS returned only empty scores. Check that the judge model is reachable "
            "and supports the selected metrics."
        )

    merged = pd.concat([df.reset_index(drop=True), score_df.reset_index(drop=True)], axis=1)
    merged = merged.loc[:, ~merged.columns.duplicated()]
    score_columns = [column for column in selected_metric_names if column in merged.columns]
    averages = {
        column: float(pd.to_numeric(merged[column], errors="coerce").mean())
        for column in score_columns
    }
    _report(status_callback, "Evaluation complete.")
    return EvaluationSummary(results=merged, averages=averages)


def _load_metrics(selected_metrics: Iterable[str]) -> list[object]:
    return [_load_metric(metric) for metric in selected_metrics]


def _load_metric(metric: str) -> object:
    try:
        import ragas.metrics as ragas_metrics
    except Exception as exc:
        raise EvaluationError(
            "RAGAS is not installed. Install dependencies with `pip install -r requirements.txt`."
        ) from exc

    metric_names = {
        "faithfulness": ("faithfulness", "Faithfulness"),
        "answer_relevancy": ("answer_relevancy", "response_relevancy", "AnswerRelevancy", "ResponseRelevancy"),
        "context_precision": ("context_precision", "ContextPrecision"),
        "context_recall": ("context_recall", "ContextRecall"),
    }

    candidates = metric_names.get(metric, ())
    for candidate in candidates:
        value = getattr(ragas_metrics, candidate, None)
        if value is not None:
            return value() if isinstance(value, type) else value
    raise EvaluationError(f"Could not load RAGAS metric `{metric}`.")


def _build_llm(judge: JudgeConfig) -> object | None:
    if judge.provider == "openai":
        if not os.getenv("OPENAI_API_KEY"):
            raise EvaluationError("OPENAI_API_KEY is not set.")
        return None

    if judge.provider == "ollama":
        try:
            from openai import OpenAI
            from ragas.llms import llm_factory
        except Exception as exc:
            raise EvaluationError(
                "Ollama support requires `openai` and a RAGAS version with `llm_factory`."
            ) from exc

        client = OpenAI(api_key="ollama", base_url=judge.base_url)
        model_name = _resolve_ollama_model(client, judge.model or "mistral")
        return llm_factory(model_name, provider="openai", client=client)

    if judge.provider == "deepseek":
        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            raise EvaluationError("DEEPSEEK_API_KEY is not set.")
        try:
            from openai import OpenAI
            from ragas.llms import llm_factory
        except Exception as exc:
            raise EvaluationError(
                "DeepSeek support requires `openai` and a RAGAS version with `llm_factory`."
            ) from exc

        client = OpenAI(api_key=api_key, base_url=judge.base_url)
        return llm_factory(judge.model or "deepseek-chat", provider="openai", client=client)

    raise EvaluationError(f"Unsupported judge provider: {judge.provider}")


def _build_embeddings(
    judge: JudgeConfig,
    selected_metrics: Iterable[str],
    status_callback: Callable[[str], None] | None = None,
) -> object | None:
    if "answer_relevancy" not in set(selected_metrics):
        return None

    try:
        from langchain_openai import OpenAIEmbeddings
        from ragas.embeddings.base import LangchainEmbeddingsWrapper
    except Exception as exc:
        raise EvaluationError(
            "Answer Relevancy requires LangChain OpenAI embeddings support."
        ) from exc

    if judge.provider == "ollama":
        model = get_ollama_embedding_model()
        _report(status_callback, f"Configuring Ollama embeddings for answer_relevancy: {model}.")
        return LangchainEmbeddingsWrapper(
            OpenAIEmbeddings(
                model=model,
                base_url=judge.base_url,
                api_key="ollama",
                tiktoken_enabled=False,
                check_embedding_ctx_length=False,
            )
        )

    if not os.getenv("OPENAI_API_KEY"):
        raise EvaluationError(
            "Answer Relevancy requires embeddings. Set OPENAI_API_KEY or deselect "
            "Answer Relevancy."
        )

    model = get_openai_embedding_model()
    _report(status_callback, f"Configuring OpenAI embeddings for answer_relevancy: {model}.")
    return LangchainEmbeddingsWrapper(OpenAIEmbeddings(model=model))


def _resolve_ollama_model(client: object, requested_model: str) -> str:
    try:
        models = client.models.list()
    except Exception as exc:
        raise EvaluationError(
            "Could not connect to Ollama. Start it with `ollama serve` and keep "
            "the base URL as `http://localhost:11434/v1`."
        ) from exc

    model_ids = sorted(model.id for model in models.data)
    if requested_model in model_ids:
        return requested_model

    latest_name = f"{requested_model}:latest"
    if latest_name in model_ids:
        return latest_name

    available = ", ".join(model_ids) if model_ids else "none"
    raise EvaluationError(
        f"Ollama model `{requested_model}` was not found. Run `ollama pull {requested_model}` "
        f"or choose an installed model. Available models: {available}."
    )


def _result_to_dataframe(result: object) -> pd.DataFrame:
    if hasattr(result, "to_pandas"):
        df = result.to_pandas()
        return _score_only(df)

    if hasattr(result, "scores"):
        scores = getattr(result, "scores")
        if isinstance(scores, list):
            return pd.DataFrame(scores)

    if isinstance(result, dict):
        return pd.DataFrame([result])

    raise EvaluationError("Unsupported RAGAS result format.")


def _score_only(df: pd.DataFrame) -> pd.DataFrame:
    input_columns = {
        "question",
        "answer",
        "contexts",
        "ground_truth",
        "reference",
        "user_input",
        "response",
        "retrieved_contexts",
    }
    score_columns = [column for column in df.columns if column not in input_columns]
    return df.loc[:, score_columns].copy()


def _report(status_callback: Callable[[str], None] | None, message: str) -> None:
    if status_callback is not None:
        status_callback(message)


def _to_ragas_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_input": df["question"],
            "response": df["answer"],
            "retrieved_contexts": df["contexts"],
            "reference": df["ground_truth"],
        }
    )


def _format_evaluation_exception(metric_name: str, exc: Exception) -> str:
    message = str(exc)
    if "insufficient_quota" in message or "exceeded your current quota" in message:
        return (
            f"{metric_name} failed because the OpenAI API key has insufficient quota. "
            "Check billing/quota, choose Ollama with a local embedding model, choose "
            "DeepSeek for judge metrics, or deselect Answer Relevancy."
        )
    if "model" in message and "not found" in message and "nomic-embed-text" in message:
        return (
            f"{metric_name} failed because the Ollama embedding model was not found. "
            "Run `ollama pull nomic-embed-text` or set OLLAMA_EMBEDDING_MODEL to an installed embedding model."
        )
    if "rate_limit" in message or "Error code: 429" in message:
        return f"{metric_name} failed due to provider rate limits. Try fewer rows or fewer metrics."
    return f"{metric_name} failed: {message}"
