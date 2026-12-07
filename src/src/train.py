
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"

TARGET = "water_requirement_m3"

BASE_FEATURES = [
    "field_area", "soil_moisture",
    "forecast_temperature", "forecast_rainfall",
    "wind_speed", "crop_stage",
    "irrigation_efficiency", "sandy_soil"
]

FEATURES = BASE_FEATURES + [
    "evaporative_demand",
    "effective_rainfall",
    "soil_water_deficit",
    "area_per_efficiency"
]


def load_split(version, split):
    return pd.read_csv(
        PROCESSED / f"{version.lower()}_{split}.csv"
    )


def calculate_metrics(actual, predicted):
    return {
        "RMSE": float(np.sqrt(
            mean_squared_error(actual, predicted)
        )),
        "MAE": float(mean_absolute_error(actual, predicted)),
        "R2": float(r2_score(actual, predicted))
    }


def main():
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    # Combine training and validation data from both versions
    train = pd.concat([
        load_split("V1", "train"),
        load_split("V2", "train")
    ], ignore_index=True)

    validation = pd.concat([
        load_split("V1", "validation"),
        load_split("V2", "validation")
    ], ignore_index=True)

    X_train = train[FEATURES]
    y_train = train[TARGET]

    X_val = validation[FEATURES]
    y_val = validation[TARGET]

    models = {}

    # Ridge baseline uses original features only
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train[BASE_FEATURES], y_train)
    models["Ridge_Baseline"] = (ridge, BASE_FEATURES)

    # Extra Trees model
    extra = ExtraTreesRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    )
    extra.fit(X_train, y_train)
    models["ExtraTrees"] = (extra, FEATURES)

    # Tune Random Forest using training data only
    forest = RandomForestRegressor(
        random_state=42,
        n_jobs=-1
    )

    search = GridSearchCV(
        forest,
        {
            "n_estimators": [100, 200],
            "max_depth": [None, 10, 20],
            "min_samples_split": [2, 5]
        },
        scoring="neg_root_mean_squared_error",
        cv=3,
        n_jobs=-1
    )

    search.fit(X_train, y_train)
    models["Tuned_RandomForest"] = (search.best_estimator_, FEATURES)

    # Compare models on validation data
    validation_results = []

    for name, (model, columns) in models.items():
        predictions = model.predict(X_val[columns])
        metrics = calculate_metrics(y_val, predictions)

        validation_results.append({
            "model": name,
            **metrics
        })

    results = pd.DataFrame(validation_results)
    results.to_csv(
        REPORTS / "validation_model_comparison.csv",
        index=False
    )

    # Select best model using validation RMSE only
    best_name = results.sort_values("RMSE").iloc[0]["model"]
    best_model, best_features = models[best_name]

    joblib.dump(
        best_model,
        ARTIFACTS / "final_model.joblib"
    )

    metadata = {
        "model_name": best_name,
        "features": best_features,
        "target": TARGET,
        "selection_metric": "Validation RMSE",
        "random_forest_best_parameters": search.best_params_
    }

    with open(ARTIFACTS / "model_metadata.json", "w") as file:
        json.dump(metadata, file, indent=4)

    # Evaluate only after model selection: locked test sets
    test_results = []

    for version in ["V1", "V2"]:
        test = load_split(version, "test")
        predictions = best_model.predict(test[best_features])

        test_results.append({
            "dataset": version,
            **calculate_metrics(test[TARGET], predictions)
        })

    pooled_test = pd.concat([
        load_split("V1", "test"),
        load_split("V2", "test")
    ], ignore_index=True)

    pooled_predictions = best_model.predict(
        pooled_test[best_features]
    )

    test_results.append({
        "dataset": "Pooled",
        **calculate_metrics(
            pooled_test[TARGET],
            pooled_predictions
        )
    })

    pd.DataFrame(test_results).to_csv(
        REPORTS / "locked_test_results.csv",
        index=False
    )

    # Optional MLflow experiment tracking
    try:
        import mlflow
        import mlflow.sklearn

        mlflow.set_experiment("Precision-Irrigation-MLOps")

        with mlflow.start_run(run_name=best_name):
            mlflow.log_param("selected_model", best_name)
            mlflow.log_param("data_versions", "V1+V2")
            mlflow.log_param("features", ",".join(best_features))

            best_metrics = results[
                results["model"] == best_name
            ].iloc[0]

            mlflow.log_metric("validation_rmse", best_metrics["RMSE"])
            mlflow.log_metric("validation_mae", best_metrics["MAE"])
            mlflow.log_metric("validation_r2", best_metrics["R2"])

            mlflow.sklearn.log_model(
                best_model,
                artifact_path="model",
                registered_model_name="PrecisionIrrigationModel"
            )

    except Exception as error:
        print("MLflow tracking/registration unavailable:", error)

    print("Selected model:", best_name)
    print("\nValidation comparison:")
    print(results.to_string(index=False))
    print("\nLocked test results:")
    print(pd.DataFrame(test_results).to_string(index=False))
    print("\nTraining completed!")


if __name__ == "__main__":
    main()
