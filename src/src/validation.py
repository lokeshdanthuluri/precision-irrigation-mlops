
import pandas as pd

REQUIRED_COLUMNS = [
    "field_area",
    "soil_moisture",
    "forecast_temperature",
    "forecast_rainfall",
    "wind_speed",
    "crop_stage",
    "irrigation_efficiency",
    "sandy_soil"
]

def validate_input(data):
    """
    Validate irrigation input data.
    Returns True if valid.
    Raises ValueError for invalid input.
    """

    if isinstance(data, dict):
        data = pd.DataFrame([data])

    if not isinstance(data, pd.DataFrame):
        raise ValueError("Input must be a DataFrame or dictionary")

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if data[REQUIRED_COLUMNS].isnull().any().any():
        raise ValueError("Input contains missing values")

    if not data[REQUIRED_COLUMNS].apply(
        lambda column: pd.to_numeric(
            column, errors="coerce"
        ).notnull().all()
    ).all():
        raise ValueError("All input values must be numeric")

    if (data["field_area"] <= 0).any():
        raise ValueError("Field area must be positive")

    if (
        (data["irrigation_efficiency"] < 45) |
        (data["irrigation_efficiency"] > 95)
    ).any():
        raise ValueError(
            "Irrigation efficiency must be between 45 and 95"
        )

    ranges = {
        "soil_moisture": (10, 45),
        "forecast_temperature": (20, 44),
        "forecast_rainfall": (0, 35),
        "wind_speed": (0, 30),
        "crop_stage": (1, 5),
        "sandy_soil": (0, 1)
    }

    for column, (minimum, maximum) in ranges.items():
        if not data[column].between(
            minimum, maximum
        ).all():
            raise ValueError(
                f"{column} must be between "
                f"{minimum} and {maximum}"
            )

    return True
