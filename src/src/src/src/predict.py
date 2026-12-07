
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from features import create_features
from validation import validate_input

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "artifacts" / "final_model.joblib"
METADATA_PATH = ROOT / "artifacts" / "model_metadata.json"


def predict_file(input_path, output_path):
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Run training first."
        )

    data = pd.read_csv(input_path)

    # Validate the incoming data
    validate_input(data)

    # Preserve record IDs
    if "record_id" in data.columns:
        record_ids = data["record_id"]
    else:
        record_ids = pd.Series(
            [f"record_{i+1}" for i in range(len(data))]
        )

    # Apply the same feature engineering
    featured = create_features(data)

    # Load model and metadata
    model = joblib.load(MODEL_PATH)

    with open(METADATA_PATH, "r") as file:
        metadata = json.load(file)

    features = metadata["features"]

    predictions = model.predict(featured[features])

    result = pd.DataFrame({
        "record_id": record_ids,
        "predicted_water_requirement_m3": predictions
    })

    result.to_csv(output_path, index=False)

    print("Predictions saved to:", output_path)
    print(result.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Predict irrigation water requirement"
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Input CSV file"
    )

    parser.add_argument(
        "--output",
        required=True,
        help="Output prediction CSV file"
    )

    args = parser.parse_args()

    predict_file(args.input, args.output)
