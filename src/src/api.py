
import sys
import json
from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from features import create_features
from validation import validate_input

app = FastAPI(
    title="Precision Irrigation API",
    description="Predicts agricultural water requirements",
    version="1.0"
)

MODEL_PATH = ROOT / "artifacts" / "final_model.joblib"
METADATA_PATH = ROOT / "artifacts" / "model_metadata.json"


class IrrigationInput(BaseModel):
    record_id: str = "API_001"
    field_area: float
    soil_moisture: float
    forecast_temperature: float
    forecast_rainfall: float
    wind_speed: float
    crop_stage: int
    irrigation_efficiency: float
    sandy_soil: int


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "Precision Irrigation API"
    }


@app.post("/predict")
def predict(request: IrrigationInput):
    try:
        if not MODEL_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail="Trained model is not available"
            )

        data = pd.DataFrame([request.model_dump()])

        validate_input(data)

        featured = create_features(data)

        model = joblib.load(MODEL_PATH)

        with open(METADATA_PATH, "r") as file:
            metadata = json.load(file)

        features = metadata["features"]

        prediction = model.predict(featured[features])[0]

        return {
            "record_id": request.record_id,
            "predicted_water_requirement_m3": round(
                max(0, float(prediction)), 2
            )
        }

    except HTTPException:
        raise

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
