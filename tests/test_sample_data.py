from sample_data import load_sample_data, sample_csv_text


def test_sample_data_contains_required_columns():
    df = load_sample_data()

    assert set(["question", "answer", "contexts", "ground_truth"]).issubset(df.columns)


def test_sample_csv_serializes_contexts_as_pipe_separated_text():
    csv_text = sample_csv_text()

    assert "contexts" in csv_text
    assert "|" in csv_text
