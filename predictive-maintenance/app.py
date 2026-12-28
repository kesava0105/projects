from pathlib import Path
import json

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "failure_model.joblib"


class MachineReading(BaseModel):
    type: str = Field(alias="Type")
    air_temperature_k: float = Field(alias="Air temperature [K]")
    process_temperature_k: float = Field(alias="Process temperature [K]")
    rotational_speed_rpm: float = Field(alias="Rotational speed [rpm]")
    torque_nm: float = Field(alias="Torque [Nm]")
    tool_wear_min: float = Field(alias="Tool wear [min]")

    model_config = {"populate_by_name": True}

    model_config = {
        "populate_by_name": True,
        "json_schema_extra": {
            "example": {
                "Type": "M",
                "Air temperature [K]": 298.1,
                "Process temperature [K]": 308.6,
                "Rotational speed [rpm]": 1551,
                "Torque [Nm]": 42.8,
                "Tool wear [min]": 0,
            }
        },
    }


app = FastAPI(
    title="Predictive Maintenance API",
    description="Predict machine failure probability from sensor readings.",
)


@app.get("/health")
def health():
    model_ready = MODEL_PATH.exists()
    return {
        "status": "ok" if model_ready else "model_not_ready",
        "model_ready": model_ready,
    }


@app.get("/metrics")
def metrics():
    metrics_path = PROJECT_ROOT / "models" / "metrics.json"
    if not metrics_path.exists():
        raise HTTPException(status_code=503, detail="Metrics are unavailable. Run python train.py.")
    return json.loads(metrics_path.read_text(encoding="utf-8"))


@app.post("/predict")
def predict(reading: MachineReading):
    if not MODEL_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Model is not trained. Run python train.py first.",
        )

    artifact = joblib.load(MODEL_PATH)
    data = pd.DataFrame(
        [{
            "Type": reading.type,
            "Air temperature [K]": reading.air_temperature_k,
            "Process temperature [K]": reading.process_temperature_k,
            "Rotational speed [rpm]": reading.rotational_speed_rpm,
            "Torque [Nm]": reading.torque_nm,
            "Tool wear [min]": reading.tool_wear_min,
        }]
    )
    probability = float(artifact["model"].predict_proba(data)[0, 1])
    threshold = float(artifact.get("decision_threshold", 0.5))
    return {
        "failure_probability": round(probability, 6),
        "prediction": "Failure" if probability >= threshold else "No Failure",
        "model": artifact["model_name"],
        "decision_threshold": threshold,
    }
