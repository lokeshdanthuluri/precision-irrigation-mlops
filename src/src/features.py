
import pandas as pd


BASE_FEATURES = [
    "field_area",
    "soil_moisture",
    "forecast_temperature",
    "forecast_rainfall",
    "wind_speed",
    "crop_stage",
    "irrigation_efficiency",
    "sandy_soil"
]

DERIVED_FEATURES = [
    "evaporative_demand",
    "effective_rainfall",
    "soil_water_deficit",
    "area_per_efficiency"
]

def create_features(data):
    """
    Create reusable features for both model training
    and prediction.
    The target and record_id are never used as inputs.
    """

    df = data.copy()

    df["evaporative_demand"] = (
        df["forecast_temperature"] * 0.6
        + df["wind_speed"] * 0.4
    )

    df["effective_rainfall"] = (
        df["forecast_rainfall"] * 0.8
    )

    df["soil_water_deficit"] = (
        45 - df["soil_moisture"]
    ).clip(lower=0)

    df["area_per_efficiency"] = (
        df["field_area"] /
        (df["irrigation_efficiency"] / 100)
    )

    return df


def get_feature_columns(engineered=True):
    if engineered:
        return BASE_FEATURES + DERIVED_FEATURES

    return BASE_FEATURES
