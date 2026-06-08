# RAG Evaluation Dashboard Project Plan

## Objective

Build a local Streamlit dashboard that evaluates Retrieval-Augmented Generation outputs with RAGAS, visualizes quality metrics, and exports per-question results.

The MVP target is a developer-friendly tool that can run a 10-row evaluation within 2 minutes of launch using either sample data or an uploaded CSV.

## MVP Scope

### Must Have

- Built-in sample dataset.
- CSV upload with required columns:
  - `question`
  - `answer`
  - `contexts`
  - `ground_truth`
- Strict input validation with actionable errors.
- RAGAS evaluation for:
  - Faithfulness
  - Answer Relevancy
  - Context Precision
  - Context Recall
- KPI cards showing average scores.
- Bar chart comparing average metric scores.
- Per-question results table.
- Loading/progress feedback during evaluation.
- CSV export of results.
- OpenAI API key loaded from environment.

### Should Have

- User-selectable metrics.
- Local judge model option through Ollama.
- Score threshold filter and low-score highlighting.

### Deferred

- Persisted historical runs.
- Trend charts.
- A/B run comparison.
- Multi-user auth.
- Live production monitoring.
- Hosted RAG pipeline execution.

## Recommended Project Structure

```text
.
├── app.py
├── evaluator.py
├── sample_data.py
├── validation.py
├── config.py
├── requirements.txt
├── README.md
├── PROJECT_PLAN.md
└── tests/
    ├── test_validation.py
    └── test_sample_data.py
```

## Architecture

### Streamlit UI (`app.py`)

Responsibilities:

- Render sidebar controls.
- Select sample data or uploaded CSV.
- Let users choose metrics once P1 scope is added.
- Trigger evaluation.
- Display warnings about LLM cost and row count.
- Render KPI cards, chart, table, threshold filter, and download button.

### Evaluation Engine (`evaluator.py`)

Responsibilities:

- Convert validated pandas DataFrame into a RAGAS-compatible dataset.
- Configure judge model.
- Run selected RAGAS metrics.
- Return a results DataFrame with original rows and metric scores.
- Isolate all RAGAS version-sensitive code from the UI.

### Validation (`validation.py`)

Responsibilities:

- Check required columns.
- Normalize `contexts` from pipe-separated CSV text into `list[str]`.
- Reject empty questions, answers, or contexts.
- Validate `ground_truth` requirements for metrics that need it.
- Return clean data or structured validation errors.

### Sample Data (`sample_data.py`)

Responsibilities:

- Provide a small valid dataset that runs quickly.
- Include enough variety to show different metric outcomes.

### Config (`config.py`)

Responsibilities:

- Read environment variables.
- Centralize model defaults, row caps, and supported metrics.

## Implementation Phases

### Phase 1: Foundation

Deliverables:

- Create Python project files.
- Add pinned dependencies.
- Add sample dataset.
- Add README with setup and run commands.
- Add basic validation tests.

Acceptance criteria:

- `streamlit run app.py` starts.
- Sample data loads into the UI.
- Invalid CSV shape produces clear validation messages.

### Phase 2: Core Evaluation

Deliverables:

- Implement DataFrame-to-RAGAS conversion.
- Implement OpenAI-backed evaluation.
- Return per-row metric scores.
- Handle missing API key and provider failures gracefully.

Acceptance criteria:

- All four core metrics run against sample data.
- Evaluation errors are shown in the UI without crashing the app.
- Evaluation logic can be unit-tested independently from Streamlit.

### Phase 3: Dashboard UI

Deliverables:

- KPI score cards.
- Plotly metric comparison chart.
- Per-question results table.
- CSV upload and export.
- Progress/loading state.

Acceptance criteria:

- User can complete sample-data evaluation end to end.
- User can upload a valid CSV and export results.
- Metric averages match the per-row table values.

### Phase 4: MVP Polish

Deliverables:

- Selectable metrics.
- Threshold filtering and highlighting.
- Optional Ollama/local judge path.
- Row-count cost warning and MVP row cap.
- README troubleshooting section.

Acceptance criteria:

- User can reduce cost by choosing fewer metrics.
- User can focus on low-scoring rows.
- Local model configuration is documented and fails clearly when unavailable.

## Data Contract

CSV input:

```csv
question,answer,contexts,ground_truth
"What is RAG?","RAG combines retrieval with generation.","RAG retrieves external context|The model uses retrieved context to answer","RAG combines information retrieval with text generation."
```

Rules:

- `contexts` is pipe-separated in CSV and becomes `list[str]`.
- Whitespace-only values are invalid.
- At least one context chunk is required per row.
- `ground_truth` is required for context recall and any answer-correctness style metrics.

## Testing Strategy

### Unit Tests

- Validation accepts valid sample data.
- Validation rejects missing required columns.
- Validation rejects empty contexts.
- CSV context parsing handles spaces and multiple chunks.
- Metric selection rejects unsupported metric names.

### Manual MVP Checks

- Start app locally.
- Run evaluation with sample data.
- Upload a valid CSV.
- Upload malformed CSV and confirm helpful errors.
- Export results CSV.
- Run with missing OpenAI API key and confirm clear guidance.

## Dependency Notes

Pin versions early because RAGAS APIs can change.

Initial dependency set:

```text
streamlit
ragas
pandas
datasets
plotly
python-dotenv
pytest
```

OpenAI and LangChain adapter dependencies should be pinned based on the RAGAS version selected during implementation.

## Open Questions

- Which RAGAS version should be targeted?
- Should MVP cap uploaded datasets at 10, 25, or 50 rows?
- Should OpenAI be the only required MVP judge provider, with Ollama added immediately after?
- Should exported results include run metadata such as timestamp, selected metrics, and judge model?

## Suggested Defaults

- Target Python: 3.11 while remaining compatible with Python 3.9+ where practical.
- MVP row cap: 25 rows.
- Default judge: OpenAI via `OPENAI_API_KEY`.
- Default local option: Ollama documented as P1.
- Persisted runs: defer until after MVP.

## Definition of Done

- The dashboard runs locally from a clean checkout.
- Sample evaluation works without custom input data.
- Valid CSV upload evaluates successfully.
- Invalid CSV upload explains exactly what to fix.
- All P0 requirements from the PRD are implemented.
- README documents setup, environment variables, CSV format, and known limitations.
- Core validation logic has automated tests.
