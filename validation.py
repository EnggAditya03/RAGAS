from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Iterable

import pandas as pd

from config import METRICS_REQUIRING_GROUND_TRUTH, REQUIRED_COLUMNS, SUPPORTED_METRICS


@dataclass(frozen=True)
class ValidationResult:
    dataframe: pd.DataFrame | None
    errors: list[str]
    warnings: list[str]

    @property
    def is_valid(self) -> bool:
        return not self.errors and self.dataframe is not None


def parse_contexts(value: object) -> list[str]:
    if isinstance(value, list):
        chunks = value
    elif pd.isna(value):
        return []
    else:
        text = str(value).strip()
        if not text:
            return []
        if text.startswith("[") and text.endswith("]"):
            try:
                parsed = ast.literal_eval(text)
            except (SyntaxError, ValueError):
                parsed = None
            if isinstance(parsed, list):
                chunks = parsed
            else:
                chunks = text.split("|")
        else:
            chunks = text.split("|")

    return [str(chunk).strip() for chunk in chunks if str(chunk).strip()]


def validate_metric_selection(metrics: Iterable[str]) -> list[str]:
    selected = list(metrics)
    unsupported = [metric for metric in selected if metric not in SUPPORTED_METRICS]
    if unsupported:
        return [f"Unsupported metric: {metric}" for metric in unsupported]
    if not selected:
        return ["Select at least one metric."]
    return []


def validate_evaluation_data(
    df: pd.DataFrame,
    selected_metrics: Iterable[str],
    row_cap: int | None = None,
) -> ValidationResult:
    errors = validate_metric_selection(selected_metrics)
    warnings: list[str] = []

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing_columns:
        errors.append("Missing required column(s): " + ", ".join(missing_columns))
        return ValidationResult(None, errors, warnings)

    cleaned = df.loc[:, list(REQUIRED_COLUMNS)].copy()
    for column in ("question", "answer", "ground_truth"):
        cleaned[column] = cleaned[column].fillna("").astype(str).str.strip()

    cleaned["contexts"] = cleaned["contexts"].apply(parse_contexts)

    if row_cap is not None and len(cleaned) > row_cap:
        cleaned = cleaned.head(row_cap)
        warnings.append(f"Only the first {row_cap} rows will be evaluated in this MVP build.")

    empty_questions = cleaned.index[cleaned["question"] == ""].tolist()
    empty_answers = cleaned.index[cleaned["answer"] == ""].tolist()
    empty_contexts = cleaned.index[cleaned["contexts"].apply(len) == 0].tolist()

    if empty_questions:
        errors.append(_format_row_error("question is empty", empty_questions))
    if empty_answers:
        errors.append(_format_row_error("answer is empty", empty_answers))
    if empty_contexts:
        errors.append(_format_row_error("contexts is empty or malformed", empty_contexts))

    selected = set(selected_metrics)
    if selected & METRICS_REQUIRING_GROUND_TRUTH:
        empty_ground_truth = cleaned.index[cleaned["ground_truth"] == ""].tolist()
        if empty_ground_truth:
            errors.append(
                _format_row_error(
                    "ground_truth is required for context precision/recall",
                    empty_ground_truth,
                )
            )

    if errors:
        return ValidationResult(None, errors, warnings)

    return ValidationResult(cleaned.reset_index(drop=True), errors, warnings)


def _format_row_error(message: str, zero_based_rows: list[int]) -> str:
    visible_rows = [str(row + 2) for row in zero_based_rows[:5]]
    suffix = "" if len(zero_based_rows) <= 5 else f" and {len(zero_based_rows) - 5} more"
    return f"{message} on CSV row(s): {', '.join(visible_rows)}{suffix}"
