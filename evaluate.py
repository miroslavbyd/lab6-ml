import os
from pathlib import Path

import joblib
from dotenv import load_dotenv
from sklearn.metrics import accuracy_score, classification_report

from data_prep import load_data, split_data

load_dotenv()


def evaluate():
    data_path = os.getenv("DATA_PATH", "sklearn:iris")
    test_size = float(os.getenv("TEST_SIZE", "0.2"))
    seed = int(os.getenv("RANDOM_SEED", "42"))
    model_path = Path(os.getenv("MODEL_DIR", "models")) / os.getenv(
        "MODEL_FILE", "iris_model.joblib"
    )
    if not model_path.exists():
        raise FileNotFoundError(
            f"Nie znaleziono modelu: {model_path}. Najpierw uruchom python train.py"
        )

    df = load_data(data_path)
    _, X_test, _, y_test = split_data(df, test_size, seed)
    model = joblib.load(model_path)
    predictions = model.predict(X_test)
    # metryki accuracy_score, classification_report
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(y_test, predictions, zero_division=0)
    output_path = Path(os.getenv("RESULTS_FILE", "wyniki.txt"))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        f"EWALUACJA MODELU\n================\nAccuracy: {accuracy:.4f}\n\nRaport klasyfikacji:\n{report}",
        encoding="utf-8",
    )
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Wyniki zapisano: {output_path}")
    return accuracy, report


if __name__ == "__main__":
    evaluate()
