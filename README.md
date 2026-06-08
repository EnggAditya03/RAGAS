# RAG Evaluation Dashboard

Local Streamlit dashboard for evaluating Retrieval-Augmented Generation outputs with RAGAS.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
streamlit run app.py
```

Then edit `.env` and add your key:

```text
OPENAI_API_KEY=sk-...
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
```

## CSV Format

The uploaded CSV must include these columns:

```csv
question,answer,contexts,ground_truth
"What is RAG?","RAG combines retrieval and generation.","Relevant chunk 1|Relevant chunk 2","RAG uses retrieval to ground generation."
```

`contexts` should be pipe-separated. JSON/Python-style lists are also accepted.

## What It Evaluates

- Faithfulness
- Answer Relevancy
- Context Precision
- Context Recall

RAGAS uses an LLM judge, so each row can trigger multiple model calls. The MVP caps each run to the first 25 rows.

## Ollama

Choose `Ollama` in the sidebar to use an OpenAI-compatible local endpoint.

Defaults:

```bash
export OLLAMA_BASE_URL="http://localhost:11434/v1"
export OLLAMA_MODEL="mistral"
export OLLAMA_EMBEDDING_MODEL="nomic-embed-text"
```

Make sure Ollama is running and the selected model is pulled before starting an evaluation.

For Answer Relevancy with Ollama, also pull the embedding model:

```bash
ollama pull nomic-embed-text
```

## DeepSeek

Choose `DeepSeek` in the sidebar and add these values to `.env`:

```text
DEEPSEEK_API_KEY=your-key
DEEPSEEK_BASE_URL=https://api.deepseek.com/v1
DEEPSEEK_MODEL=deepseek-chat
```

Restart Streamlit after editing `.env`.

Note: RAGAS Answer Relevancy uses embeddings. When using DeepSeek as the judge,
keep `OPENAI_API_KEY` set as well or deselect Answer Relevancy.

## Tests

```bash
pytest
```

## Screenshot of the application
1:
<img width="1280" height="729" alt="WhatsApp Image 2026-06-08 at 2 24 41 PM" src="https://github.com/user-attachments/assets/84959940-f4df-49e8-8bb2-6234a9832bdb" />

2:
<img width="1280" height="727" alt="WhatsApp Image 2026-06-08 at 2 25 05 PM" src="https://github.com/user-attachments/assets/10f3f4e3-b493-4a4b-bdef-bf7a5f52d311" />

3:
<img width="1280" height="727" alt="WhatsApp Image 2026-06-08 at 2 25 17 PM" src="https://github.com/user-attachments/assets/c31dff5f-24d3-4dbd-946b-3af77f683859" />

4:
<img width="1280" height="730" alt="WhatsApp Image 2026-06-08 at 2 25 31 PM" src="https://github.com/user-attachments/assets/c239caeb-6399-487d-8e39-a4c4b70c3fb8" />




