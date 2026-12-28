from pathlib import Path
import json

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "ai4i2020.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "failure_model.joblib"
METRICS_PATH = PROJECT_ROOT / "models" / "metrics.json"

FEATURE_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
TARGET_COLUMN = "Machine failure"


def load_data() -> pd.DataFrame:
    data = pd.read_csv(DATA_PATH)
    missing = set(FEATURE_COLUMNS + [TARGET_COLUMN]) - set(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    return data


def build_pipeline(model) -> Pipeline:
    numeric_features = [column for column in FEATURE_COLUMNS if column != "Type"]
    categorical_features = ["Type"]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessing = ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, numeric_features),
            ("categorical", categorical_transformer, categorical_features),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            ("model", model),
        ]
    )


def train() -> dict:
    data = load_data()
    x = data[FEATURE_COLUMNS]
    y = data[TARGET_COLUMN]

    x_development, x_test, y_development, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
    x_train, x_validation, y_train, y_validation = train_test_split(
        x_development,
        y_development,
        test_size=0.25,
        random_state=43,
        stratify=y_development,
    )

    models = {
        "logistic_regression": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
        ),
        "random_forest": RandomForestClassifier(
            class_weight="balanced",
            n_estimators=300,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
    }

    results = {}
    fitted_models = {}
    for name, model in models.items():
        pipeline = build_pipeline(model)
        pipeline.fit(x_train, y_train)
        validation_probabilities = pipeline.predict_proba(x_validation)[:, 1]
        precision, recall, thresholds = precision_recall_curve(
            y_validation,
            validation_probabilities,
        )
        f1_scores = [
            2 * precision[index] * recall[index] / (precision[index] + recall[index])
            if (precision[index] + recall[index]) > 0
            else 0.0
            for index in range(len(thresholds))
        ]
        threshold_index = max(range(len(f1_scores)), key=f1_scores.__getitem__)
        threshold = float(thresholds[threshold_index])

        results[name] = {
            "validation_roc_auc": float(
                roc_auc_score(y_validation, validation_probabilities)
            ),
            "best_f1_threshold": threshold,
        }
        fitted_models[name] = pipeline

    best_name = max(
        results,
        key=lambda name: results[name]["validation_roc_auc"],
    )
    best_model = fitted_models[best_name]
    threshold = results[best_name]["best_f1_threshold"]
    test_probabilities = best_model.predict_proba(x_test)[:, 1]
    test_predictions = (test_probabilities >= threshold).astype(int)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": best_model,
            "feature_columns": FEATURE_COLUMNS,
            "target_column": TARGET_COLUMN,
            "model_name": best_name,
            "decision_threshold": threshold,
        },
        MODEL_PATH,
    )
    final_metrics = {
        "selected_model": best_name,
        "validation_roc_auc": results[best_name]["validation_roc_auc"],
        "test_roc_auc": float(roc_auc_score(y_test, test_probabilities)),
        "decision_threshold": threshold,
        "confusion_matrix": confusion_matrix(y_test, test_predictions).tolist(),
        "classification_report": classification_report(
            y_test,
            test_predictions,
            output_dict=True,
            zero_division=0,
        ),
        "training_rows": int(len(y_train)),
        "validation_rows": int(len(y_validation)),
        "test_rows": int(len(y_test)),
        "dataset_rows": int(len(data)),
    }
    METRICS_PATH.write_text(json.dumps(final_metrics, indent=2), encoding="utf-8")

    results["selected_model"] = best_name
    results["model_path"] = str(MODEL_PATH)
    results["metrics_path"] = str(METRICS_PATH)
    results["test_roc_auc"] = final_metrics["test_roc_auc"]
    return results


if __name__ == "__main__":
    training_results = train()
    print(training_results["selected_model"])
    for name in ("logistic_regression", "random_forest"):
        print(
            name,
            f"validation ROC-AUC={training_results[name]['validation_roc_auc']:.4f}",
        )
    print(f"holdout test ROC-AUC={training_results['test_roc_auc']:.4f}")
