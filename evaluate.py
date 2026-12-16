import argparse
import json
import os
import sys
from pathlib import Path

import joblib
import pandas as pd
from dotenv import load_dotenv
from sklearn.metrics import accuracy_score, classification_report

load_dotenv()


def evaluate(min_accuracy):
    target = os.getenv("TARGET_COLUMN", "target")

    model_path = Path("models/iris_model.joblib")

    if not model_path.exists():
        raise FileNotFoundError("Nie znaleziono modelu.")

    test_data = pd.read_csv("data/processed/test.csv")

    X_test = test_data.drop(columns=[target])
    y_test = test_data[target]

    model = joblib.load(model_path)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(y_test, predictions, zero_division=0)

    metrics = {
        "accuracy": float(accuracy),
        "min_accuracy": float(min_accuracy),
        "passed": bool(accuracy >= min_accuracy),
        "classification_report": report,
    }

    Path("metrics.json").write_text(json.dumps(metrics, indent=4), encoding="utf-8")

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Wymagane minimum: {min_accuracy:.4f}")

    if accuracy < min_accuracy:
        print("BLAD: Model nie osiągnął wymaganego progu jakości.")
        sys.exit(1)

    print("Model osiągnął wymagany poziom jakości.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-accuracy", type=float, default=0.8)
    args = parser.parse_args()

    evaluate(args.min_accuracy)
