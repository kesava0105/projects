import pandas as pd

from train import FEATURE_COLUMNS, build_pipeline, load_data
from sklearn.linear_model import LogisticRegression


def test_dataset_has_required_columns():
    data = load_data()
    assert set(FEATURE_COLUMNS).issubset(data.columns)
    assert "Machine failure" in data.columns


def test_pipeline_fit_and_predict():
    data = load_data().sample(300, random_state=42)
    pipeline = build_pipeline(LogisticRegression(max_iter=500))
    pipeline.fit(data[FEATURE_COLUMNS], data["Machine failure"])
    probabilities = pipeline.predict_proba(data[FEATURE_COLUMNS].iloc[:10])[:, 1]
    assert len(probabilities) == 10
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
