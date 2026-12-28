# Kesava | Data Science & AI/ML Portfolio

[![Portfolio Projects CI](https://github.com/kesava0105/projects/actions/workflows/ci.yml/badge.svg)](https://github.com/kesava0105/projects/actions/workflows/ci.yml)

Hands-on projects focused on practical machine learning, reliable evaluation, and deployable APIs.

## Featured projects

| Project | What it demonstrates | Stack |
|---|---|---|
| [Predictive Maintenance](./predictive-maintenance/) | Imbalanced failure classification, validation-based model selection and threshold tuning, holdout evaluation, and a prediction API | Python, pandas, scikit-learn, FastAPI |
| [Personal Memory Graph](./persona-memory-mvp/) | Local-first memory storage, TF-IDF retrieval, entity relationships, and graph-assisted ranking | Python, scikit-learn, NetworkX, SQLite, FastAPI |

## Predictive maintenance: holdout results

The best model was selected using validation ROC-AUC. The decision threshold was selected on the validation split, then evaluated once on a separate test split.

| Holdout test metric | Result |
|---|---:|
| ROC-AUC | **0.9628** |
| Failure precision | **57.3%** |
| Failure recall | **75.0%** |
| Failure F1 | **65.0%** |

The UCI AI4I 2020 dataset contains 10,000 records. The fixed, stratified split uses 6,000 training rows, 2,000 validation rows, and 2,000 test rows; the test set contains 68 failure cases. Because failures are uncommon, accuracy alone is not a useful summary. See the [full metrics](./predictive-maintenance/models/metrics.json) and [evaluation notes](./predictive-maintenance/README.md).

## Quick start

Open a project folder before installing its dependencies:

```powershell
cd predictive-maintenance
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python train.py
python -m uvicorn app:app --reload
```

For the memory prototype, use its [setup instructions](./persona-memory-mvp/README.md). Each project has its own dependencies, API docs, Dockerfile, and tests.

## Repository checks

GitHub Actions runs the training and test suite for predictive maintenance and the tests for the memory prototype on pushes and pull requests.

## Scope and limitations

These are portfolio prototypes, not production decision systems. Predictive maintenance uses a synthetic benchmark dataset and has not been validated against live factory data. The memory project uses lightweight TF-IDF and heuristic entity extraction; it is not an LLM-based memory product and should not receive sensitive personal data.
