from __future__ import annotations

from io import StringIO
from pathlib import Path
from typing import BinaryIO, TextIO

import pandas as pd

from config import REQUIRED_COLUMNS


def read_rag_csv(source: str | Path | BinaryIO | TextIO) -> pd.DataFrame:
    text = _read_text(source)
    try:
        df = pd.read_csv(StringIO(text))
    except pd.errors.ParserError:
        return _read_unquoted_rag_csv(text)
    if list(df.columns) == list(REQUIRED_COLUMNS) and not isinstance(df.index, pd.MultiIndex):
        return df
    if list(df.columns) == list(REQUIRED_COLUMNS) and len(df.index.names) <= 1:
        return df
    return _read_unquoted_rag_csv(text)


def _read_text(source: str | Path | BinaryIO | TextIO) -> str:
    if isinstance(source, (str, Path)):
        return Path(source).read_text(encoding="utf-8-sig")

    data = source.read()
    if isinstance(data, bytes):
        return data.decode("utf-8-sig")
    return data


def _read_unquoted_rag_csv(text: str) -> pd.DataFrame:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return pd.DataFrame(columns=REQUIRED_COLUMNS)

    header = [column.strip() for column in lines[0].split(",")]
    if header != list(REQUIRED_COLUMNS):
        raise pd.errors.ParserError(
            "Fallback CSV parser only supports question, answer, contexts, ground_truth columns."
        )

    rows = []
    for line_number, line in enumerate(lines[1:], start=2):
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < len(REQUIRED_COLUMNS):
            raise pd.errors.ParserError(
                f"Expected at least 4 fields in line {line_number}, saw {len(parts)}."
            )

        question = parts[0]
        answer = parts[1]
        ground_truth = parts[-1]
        contexts = ", ".join(parts[2:-1]).strip()
        rows.append(
            {
                "question": question,
                "answer": answer,
                "contexts": contexts,
                "ground_truth": ground_truth,
            }
        )

    return pd.DataFrame(rows, columns=REQUIRED_COLUMNS)
