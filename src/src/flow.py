
import subprocess
import sys
from pathlib import Path

from prefect import flow, task

ROOT = Path(__file__).resolve().parents[1]


@task(name="Prepare Irrigation Datasets")
def prepare_data():
    result = subprocess.run(
        [sys.executable, str(ROOT / "src" / "prepare_data.py")],
        cwd=ROOT,
        check=True
    )
    return "Data preparation completed"


@task(name="Train and Evaluate Models")
def train_models():
    result = subprocess.run(
        [sys.executable, str(ROOT / "src" / "train.py")],
        cwd=ROOT,
        check=True
    )
    return "Model training and evaluation completed"


@flow(name="Precision Irrigation MLOps Pipeline")
def irrigation_pipeline():
    preparation = prepare_data()
    training = train_models(wait_for=[preparation])

    print(preparation)
    print(training)

    return "MLOps pipeline completed successfully"


if __name__ == "__main__":
    irrigation_pipeline()
