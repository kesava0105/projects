# Predictive Maintenance

An end-to-end machine-failure classification project using the [UCI AI4I 2020 Predictive Maintenance dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset). It compares two scikit-learn models, selects a decision threshold without using the final test set, and serves predictions through FastAPI.

## Results

The dataset has 10,000 rows and an imbalanced failure target. A fixed stratified split uses 60% for training, 20% for validation, and 20% for final testing.

| Model / metric | Result |
|---|---:|
| Selected model | Random forest |
| Validation ROC-AUC | 0.9663 |
| Holdout test ROC-AUC | **0.9628** |
| Failure precision (test) | 57.3% |
| Failure recall (test) | 75.0% |
| Failure F1 (test) | 65.0% |
| Test failures | 68 of 2,000 |

The model is selected by validation ROC-AUC. The probability threshold is selected to maximize validation F1; all reported holdout metrics use the untouched test split. The full classification report and confusion matrix are in [models/metrics.json](./models/metrics.json).

## What it includes

- Preprocessing and model training in scikit-learn pipelines
- Logistic regression and random forest comparison
- Class weighting for the imbalanced target
- Validation-based model selection and threshold tuning
- Holdout evaluation and saved metrics
- FastAPI prediction, health, and metrics endpoints
- Dockerfile and automated GitHub Actions tests

## Run locally

Python 3.11 or newer is required. From this project directory:

~~~powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python train.py
python -m uvicorn app:app --reload
~~~

On macOS/Linux, activate the environment with source .venv/bin/activate.

Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) for the interactive API. Training creates models/failure_model.joblib; the generated model binary is intentionally not tracked.

## API

- GET /health — reports whether the trained model is available
- GET /metrics — returns the saved evaluation metrics
- POST /predict — returns a failure probability and threshold-based prediction

Example request:

~~~json
{
  "Type": "M",
  "Air temperature [K]": 298.1,
  "Process temperature [K]": 308.6,
  "Rotational speed [rpm]": 1551,
  "Torque [Nm]": 42.8,
  "Tool wear [min]": 0
}
~~~

## Docker

From this directory, build and run the API:

~~~powershell
docker build -t predictive-maintenance .
docker run --rm -p 8000:8000 predictive-maintenance
~~~

The image trains the model during its build.

## Tests

~~~powershell
python -m pytest -q
~~~

## Limitations

AI4I 2020 is a synthetic benchmark, not live industrial sensor data. The holdout test contains only 68 failures, so minority-class metrics have uncertainty. The results are for demonstration and should not be used to make real maintenance decisions.
