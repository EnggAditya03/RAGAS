import pandas as pd

from csv_loader import read_rag_csv
from evaluator import (
    EvaluationError,
    _build_embeddings,
    _format_evaluation_exception,
    _resolve_ollama_model,
    _to_ragas_dataframe,
)
from sample_data import load_sample_data
from validation import parse_contexts, validate_evaluation_data, validate_metric_selection


def test_sample_data_is_valid():
    result = validate_evaluation_data(
        load_sample_data(),
        ["faithfulness", "answer_relevancy", "context_precision", "context_recall"],
    )

    assert result.errors == []
    assert result.dataframe is not None
    assert len(result.dataframe) == 4


def test_missing_required_columns_are_reported():
    df = pd.DataFrame({"question": ["What?"], "answer": ["This."]})

    result = validate_evaluation_data(df, ["faithfulness"])

    assert not result.is_valid
    assert "Missing required column" in result.errors[0]


def test_contexts_parse_pipe_separated_values():
    assert parse_contexts("first chunk | second chunk | ") == ["first chunk", "second chunk"]


def test_contexts_parse_list_values():
    assert parse_contexts("['first chunk', 'second chunk']") == ["first chunk", "second chunk"]


def test_empty_context_is_rejected():
    df = pd.DataFrame(
        {
            "question": ["What?"],
            "answer": ["Answer."],
            "contexts": [""],
            "ground_truth": ["Truth."],
        }
    )

    result = validate_evaluation_data(df, ["faithfulness"])

    assert not result.is_valid
    assert "contexts is empty" in result.errors[0]


def test_ground_truth_required_for_context_recall():
    df = pd.DataFrame(
        {
            "question": ["What?"],
            "answer": ["Answer."],
            "contexts": ["chunk"],
            "ground_truth": [""],
        }
    )

    result = validate_evaluation_data(df, ["context_recall"])

    assert not result.is_valid
    assert "ground_truth is required" in result.errors[0]


def test_metric_selection_rejects_unknown_metric():
    assert validate_metric_selection(["unknown"]) == ["Unsupported metric: unknown"]


def test_unquoted_context_commas_are_preserved(tmp_path):
    csv_path = tmp_path / "rag_sample_data.csv"
    csv_path.write_text(
        "\n".join(
            [
                "question,answer,contexts,ground_truth",
                "What is a vector database?,A vector database stores embeddings.,Vector databases store embeddings.|Popular vector databases include Chroma, Pinecone, Qdrant, and Weaviate.,A database optimized for vector embeddings",
            ]
        )
    )

    df = read_rag_csv(csv_path)

    assert len(df) == 1
    assert df.loc[0, "contexts"].endswith("Chroma, Pinecone, Qdrant, and Weaviate.")


def test_dataframe_maps_to_ragas_column_names():
    df = load_sample_data()

    ragas_df = _to_ragas_dataframe(df)

    assert ragas_df.columns.tolist() == [
        "user_input",
        "response",
        "retrieved_contexts",
        "reference",
    ]
    assert ragas_df.loc[0, "user_input"] == df.loc[0, "question"]


def test_ollama_model_resolution_accepts_latest_suffix():
    class Model:
        def __init__(self, model_id):
            self.id = model_id

    class Models:
        def list(self):
            return type("ModelList", (), {"data": [Model("mistral:latest")]})()

    class Client:
        models = Models()

    assert _resolve_ollama_model(Client(), "mistral") == "mistral:latest"


def test_ollama_model_resolution_reports_missing_model():
    class Models:
        def list(self):
            return type("ModelList", (), {"data": []})()

    class Client:
        models = Models()

    try:
        _resolve_ollama_model(Client(), "mistral")
    except EvaluationError as exc:
        assert "ollama pull mistral" in str(exc)
    else:
        raise AssertionError("Expected EvaluationError")


def test_answer_relevancy_requires_openai_key_for_embeddings(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    try:
        _build_embeddings(
            type("Judge", (), {"provider": "openai", "base_url": None})(),
            ["answer_relevancy"],
        )
    except EvaluationError as exc:
        assert "Answer Relevancy requires embeddings" in str(exc)
    else:
        raise AssertionError("Expected EvaluationError")


def test_quota_error_is_human_readable():
    message = _format_evaluation_exception(
        "faithfulness",
        RuntimeError("Error code: 429 - insufficient_quota"),
    )

    assert "insufficient quota" in message
    assert "faithfulness failed" in message
