
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from generate_data import generate_dataset
from features import create_features, get_feature_columns

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
ARTIFACT_DIR = ROOT / "artifacts"

TARGET = "water_requirement_m3"
FEATURES = get_feature_columns(engineered=True)


def prepare_version(version, count, seed):
    # Generate the raw dataset
    data = generate_dataset(version, count, seed)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    data.to_csv(RAW_DIR / f"irrigation_{version.lower()}.csv",
                index=False)

    # Create reusable engineered features
    featured = create_features(data)

    # Split into 60% train, 20% validation, 20% test
    train, temporary = train_test_split(
        featured,
        test_size=0.40,
        random_state=21
    )

    validation, test = train_test_split(
        temporary,
        test_size=0.50,
        random_state=21
    )

    # Save the feature dataset
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    featured.to_csv(
        PROCESSED_DIR / f"{version.lower()}_features.csv",
        index=False
    )

    # Fit preprocessing ONLY on training data
    numeric_features = FEATURES

    preprocessor = ColumnTransformer([
        ("numeric", StandardScaler(), numeric_features)
    ])

    preprocessor.fit(train[FEATURES])

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        preprocessor,
        ARTIFACT_DIR / f"preprocessor_{version.lower()}.joblib"
    )

    # Transform all splits using the same fitted preprocessor
    for name, split in [
        ("train", train),
        ("validation", validation),
        ("test", test)
    ]:
        transformed = preprocessor.transform(split[FEATURES])

        result = pd.DataFrame(
            transformed,
            columns=FEATURES,
            index=split.index
        )

        result.insert(0, "record_id", split["record_id"])
        result[TARGET] = split[TARGET].values

        result.to_csv(
            PROCESSED_DIR / f"{version.lower()}_{name}.csv",
            index=False
        )

    print(
        f"{version}: train={len(train)}, "
        f"validation={len(validation)}, test={len(test)}"
    )


if __name__ == "__main__":
    prepare_version("V1", 800, 42)
    prepare_version("V2", 400, 43)

    print("Data preparation completed!")
