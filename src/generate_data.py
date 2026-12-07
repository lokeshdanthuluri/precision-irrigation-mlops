
import numpy as np
import pandas as pd
from pathlib import Path

OUTPUT_DIR = Path("data/raw")

def generate_dataset(version="V1", n=800, seed=42):
    rng = np.random.default_rng(seed)

    a, b, c, d, e, f, g = [rng.random(n) for _ in range(7)]
    h = rng.binomial(1, 0.5, n)

    if version == "V2":
        b = rng.uniform(0, 0.75, n)
        c = rng.uniform(0.25, 1, n)
        d = rng.uniform(0, 0.75, n)
        e = rng.uniform(0.25, 1, n)

    area = np.round(0.5 + 4.5*a, 2)
    moisture = np.round(10 + 35*b, 2)
    temperature = np.round(20 + 24*c, 2)
    rainfall = np.round(35*d, 2)
    wind = np.round(30*e, 2)
    crop = np.round(1 + 4*f).astype(int)
    efficiency = np.round(45 + 50*g, 2)

    a = (area - 0.5) / 4.5
    b = (moisture - 10) / 35
    c = (temperature - 20) / 24
    d = rainfall / 35
    e = wind / 30
    f = (crop - 1) / 4
    g = (efficiency - 45) / 50

    mean = 10 + area * (
        12 + 20*(1-b) + 18*c + 10*e
        + 15*f + 12*h - 20*d
    ) / (0.45 + 0.5*g)

    water = np.maximum(0, mean + rng.normal(0, 12, n))

    return pd.DataFrame({
        "record_id": [f"{version}_{i+1:04d}" for i in range(n)],
        "field_area": area,
        "soil_moisture": moisture,
        "forecast_temperature": temperature,
        "forecast_rainfall": rainfall,
        "wind_speed": wind,
        "crop_stage": crop,
        "irrigation_efficiency": efficiency,
        "sandy_soil": h,
        "water_requirement_m3": np.round(water, 2)
    })


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    v1 = generate_dataset("V1", 800, 42)
    v2 = generate_dataset("V2", 400, 43)

    v1.to_csv(OUTPUT_DIR / "irrigation_v1.csv", index=False)
    v2.to_csv(OUTPUT_DIR / "irrigation_v2.csv", index=False)

    print("Datasets generated successfully!")
