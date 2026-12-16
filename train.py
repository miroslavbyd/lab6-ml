import argparse
import os
from pathlib import Path

import joblib
import pandas as pd
from dotenv import load_dotenv
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

load_dotenv()


def train(max_iter):
    target = os.getenv("TARGET_COLUMN", "target")

    train_data = pd.read_csv("data/processed/train.csv")

    X_train = train_data.drop(columns=[target])
    y_train = train_data[target]

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=max_iter, random_state=int(os.getenv("RANDOM_SEED", "42"))
                ),
            ),
        ]
    )

    model.fit(X_train, y_train)

    model_dir = Path("models")
    model_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / "iris_model.joblib"
    joblib.dump(model, model_path)

    print(f"Model zapisano: {model_path}")
    print(f"MAX_ITER: {max_iter}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-iter", type=int, default=1000)
    args = parser.parse_args()

    train(args.max_iter)
