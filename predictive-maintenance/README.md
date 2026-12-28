# Predictive Maintenance

An end-to-end machine failure classifier built with the UCI AI4I 2020 dataset.

## Features

- Reproducible training script
- Logistic regression and random forest comparison
- Imbalanced-class handling
- Stratified train/test split
- ROC-AUC and classification metrics
- FastAPI prediction endpoint
- Docker-ready project structure

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python train.py
python -m uvicorn app:app --reload
```

Open `http://127.0.0.1:8000/docs` for the interactive API.

## API endpoints

- `GET /health` - readiness and model availability
- `GET /metrics` - ROC-AUC, threshold, and confusion matrix
- `POST /predict` - machine failure probability

## Docker

```powershell
docker build -t predictive-maintenance .
docker run --rm -p 8000:8000 predictive-maintenance
```

## Test

```powershell
python -m pytest -q
```

## Interview summary

This project demonstrates an imbalanced binary classification workflow, reproducible model comparison, threshold tuning, serialized model delivery, and a documented prediction API.

## Example request

```json
{
  "Type": "M",
  "Air temperature [K]": 298.1,
  "Process temperature [K]": 308.6,
  "Rotational speed [rpm]": 1551,
  "Torque [Nm]": 42.8,
  "Tool wear [min]": 0
}
```
