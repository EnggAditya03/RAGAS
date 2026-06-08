from __future__ import annotations

import pandas as pd


def load_sample_data() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "question": "What problem does retrieval-augmented generation solve?",
                "answer": (
                    "Retrieval-augmented generation helps language models answer "
                    "with current or domain-specific information by retrieving "
                    "relevant context before generating a response."
                ),
                "contexts": [
                    "RAG combines a retriever with a generator so the model can use external knowledge.",
                    "Retrieved passages are passed to the LLM as context for answering the user query.",
                ],
                "ground_truth": (
                    "RAG improves answers by retrieving relevant external context "
                    "and grounding generation in that information."
                ),
            },
            {
                "question": "Which RAGAS metric is most useful for hallucination detection?",
                "answer": "Faithfulness is commonly used to check whether an answer is grounded in the retrieved context.",
                "contexts": [
                    "Faithfulness measures whether claims in the answer are supported by the provided context.",
                    "Context precision and context recall focus on retrieval quality.",
                ],
                "ground_truth": "Faithfulness helps diagnose hallucination in generated answers.",
            },
            {
                "question": "What does context recall measure?",
                "answer": "Context recall measures whether the retrieved context contains the information needed to answer correctly.",
                "contexts": [
                    "Context recall estimates whether the retrieved contexts include the information required by the reference answer.",
                    "Low recall can indicate that the retriever missed important evidence.",
                ],
                "ground_truth": "Context recall measures whether retrieval fetched all needed information.",
            },
            {
                "question": "Why should evaluation logic be separate from the UI?",
                "answer": "Separating evaluation logic from the UI makes the code easier to test and protects the app from RAGAS API changes.",
                "contexts": [
                    "Maintainability improves when evaluation logic is decoupled from the interface.",
                    "RAGAS API changes can be isolated in a dedicated evaluator module.",
                ],
                "ground_truth": "It improves maintainability, testability, and isolates integration changes.",
            },
        ]
    )


def sample_csv_text() -> str:
    df = load_sample_data().copy()
    df["contexts"] = df["contexts"].apply(lambda chunks: "|".join(chunks))
    return df.to_csv(index=False)
