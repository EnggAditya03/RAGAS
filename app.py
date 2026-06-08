from __future__ import annotations

from datetime import datetime

import pandas as pd
import plotly.express as px
import streamlit as st

from config import (
    DEFAULT_ROW_CAP,
    MAX_ROW_CAP,
    SUPPORTED_METRICS,
    JudgeConfig,
    get_deepseek_base_url,
    get_deepseek_model,
    get_ollama_base_url,
    get_ollama_embedding_model,
    get_ollama_model,
    has_deepseek_key,
    has_openai_key,
)
from csv_loader import read_rag_csv
from evaluator import EvaluationError, run_ragas_evaluation
from sample_data import load_sample_data, sample_csv_text
from validation import validate_evaluation_data


st.set_page_config(page_title="RAG Evaluation Dashboard", page_icon="R", layout="wide")


def main() -> None:
    st.title("RAG Evaluation Dashboard")
    st.caption("Automated quality measurement for Retrieval-Augmented Generation outputs.")

    with st.sidebar:
        st.header("Evaluation")
        data_source = st.radio("Data source", ["Sample data", "Upload CSV"])
        selected_metric_labels = st.multiselect(
            "Metrics",
            options=list(SUPPORTED_METRICS.keys()),
            default=list(SUPPORTED_METRICS.keys()),
            format_func=lambda value: SUPPORTED_METRICS[value],
        )
        judge_provider = st.selectbox("Judge model", ["OpenAI", "Ollama", "DeepSeek"])

        model_name = None
        base_url = None
        if judge_provider == "Ollama":
            model_name = st.text_input("Ollama model", value=get_ollama_model())
            base_url = st.text_input("Ollama base URL", value=get_ollama_base_url())
            st.text_input("Ollama embedding model", value=get_ollama_embedding_model(), disabled=True)
        elif judge_provider == "DeepSeek":
            model_name = st.text_input("DeepSeek model", value=get_deepseek_model())
            base_url = st.text_input("DeepSeek base URL", value=get_deepseek_base_url())
            if has_deepseek_key():
                st.success("DEEPSEEK_API_KEY is set.")
            else:
                st.warning("DEEPSEEK_API_KEY is not set.")
        else:
            if has_openai_key():
                st.success("OPENAI_API_KEY is set.")
            else:
                st.warning("OPENAI_API_KEY is not set.")

        row_cap = st.number_input(
            "Rows to evaluate",
            min_value=1,
            max_value=MAX_ROW_CAP,
            value=DEFAULT_ROW_CAP,
            step=1,
        )
        threshold = st.slider("Low-score threshold", 0.0, 1.0, 0.60, 0.05)
        run_button = st.button("Run Evaluation", type="primary", use_container_width=True)

        st.download_button(
            "Download sample CSV",
            data=sample_csv_text(),
            file_name="rag_eval_sample.csv",
            mime="text/csv",
            use_container_width=True,
        )

    raw_df = _load_input_dataframe(data_source)
    if raw_df is None:
        st.info("Upload a CSV with question, answer, contexts, and ground_truth columns.")
        return

    st.subheader("Input Preview")
    st.dataframe(_display_dataframe(raw_df), use_container_width=True, hide_index=True)
    st.warning(
        f"Each row can trigger multiple LLM calls. This run will evaluate at most {row_cap} row(s)."
    )

    validation = validate_evaluation_data(raw_df, selected_metric_labels, row_cap=row_cap)
    for warning in validation.warnings:
        st.warning(warning)
    if validation.errors:
        for error in validation.errors:
            st.error(error)
        return

    if run_button:
        assert validation.dataframe is not None
        judge = JudgeConfig(
            provider=judge_provider.lower(),
            model=model_name,
            base_url=base_url,
        )
        logs: list[str] = []

        status = st.status("Running RAGAS evaluation...", expanded=True)
        log_placeholder = st.empty()

        def log_status(message: str) -> None:
            timestamp = datetime.now().strftime("%H:%M:%S")
            logs.append(f"{timestamp}  {message}")
            log_placeholder.code("\n".join(logs), language="text")
            status.update(label=message, state="running", expanded=True)

        log_status("Starting evaluation.")
        with st.spinner("Running RAGAS evaluation..."):
            try:
                summary = run_ragas_evaluation(
                    validation.dataframe,
                    selected_metric_labels,
                    judge,
                    status_callback=log_status,
                )
            except EvaluationError as exc:
                status.update(label="Evaluation failed.", state="error", expanded=True)
                st.error(str(exc))
                return

        status.update(label="Evaluation complete.", state="complete", expanded=False)
        st.session_state["evaluation_results"] = summary.results
        st.session_state["evaluation_averages"] = summary.averages
        st.session_state["selected_metrics"] = selected_metric_labels

    if "evaluation_results" in st.session_state:
        _render_results(
            st.session_state["evaluation_results"],
            st.session_state["evaluation_averages"],
            st.session_state["selected_metrics"],
            threshold,
        )


def _load_input_dataframe(data_source: str) -> pd.DataFrame | None:
    if data_source == "Sample data":
        return load_sample_data()

    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is None:
        return None

    try:
        return read_rag_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read CSV: {exc}")
        return None


def _render_results(
    results: pd.DataFrame,
    averages: dict[str, float],
    selected_metrics: list[str],
    threshold: float,
) -> None:
    st.subheader("Metric Summary")
    columns = st.columns(max(len(selected_metrics), 1))
    for index, metric in enumerate(selected_metrics):
        value = averages.get(metric)
        label = SUPPORTED_METRICS.get(metric, metric)
        columns[index].metric(label, "N/A" if value is None else f"{value:.3f}")

    chart_data = pd.DataFrame(
        [
            {"metric": SUPPORTED_METRICS.get(metric, metric), "score": averages.get(metric)}
            for metric in selected_metrics
            if metric in averages
        ]
    )
    if not chart_data.empty:
        fig = px.bar(
            chart_data,
            x="metric",
            y="score",
            range_y=[0, 1],
            color="score",
            color_continuous_scale=["#c2410c", "#facc15", "#15803d"],
        )
        fig.update_layout(coloraxis_showscale=False, xaxis_title=None, yaxis_title="Average score")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Per-Question Results")
    score_columns = [metric for metric in selected_metrics if metric in results.columns]
    filtered = results
    if score_columns:
        low_score_mask = results[score_columns].apply(pd.to_numeric, errors="coerce").lt(threshold).any(axis=1)
        show_only_low = st.toggle("Show only rows below threshold")
        if show_only_low:
            filtered = results[low_score_mask]

        st.dataframe(
            _display_dataframe(filtered).style.apply(
                lambda row: [
                    "background-color: #fee2e2" if column in score_columns and pd.to_numeric(row[column], errors="coerce") < threshold else ""
                    for column in row.index
                ],
                axis=1,
            ),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.dataframe(_display_dataframe(filtered), use_container_width=True, hide_index=True)

    st.download_button(
        "Download results CSV",
        data=_export_dataframe(results).to_csv(index=False),
        file_name="ragas_evaluation_results.csv",
        mime="text/csv",
    )


def _display_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    display = df.copy().reset_index(drop=True)
    display = display.loc[:, ~display.columns.duplicated()]
    if "contexts" in display.columns:
        display["contexts"] = display["contexts"].apply(
            lambda value: " | ".join(value) if isinstance(value, list) else value
        )
    return display


def _export_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    exported = df.copy().reset_index(drop=True)
    exported = exported.loc[:, ~exported.columns.duplicated()]
    if "contexts" in exported.columns:
        exported["contexts"] = exported["contexts"].apply(
            lambda value: "|".join(value) if isinstance(value, list) else value
        )
    return exported


if __name__ == "__main__":
    main()
