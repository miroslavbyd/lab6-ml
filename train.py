import os
from pathlib import Path

import joblib
from dotenv import load_dotenv
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data_prep import load_data, split_data

# wczytanie danych
load_dotenv()


# Budowa modelu
def build_model():
    model_type = os.getenv("MODEL_TYPE", "logistic_regression").lower()
    if model_type != "logistic_regression":
        raise ValueError(f"Nieobsługiwany MODEL_TYPE: {model_type}")
    max_iter = int(os.getenv("MAX_ITER", "1000"))
    return Pipeline(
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


# Trening
def train():
    data_path = os.getenv("DATA_PATH", "sklearn:iris")
    test_size = float(os.getenv("TEST_SIZE", "0.2"))
    seed = int(os.getenv("RANDOM_SEED", "42"))
    df = load_data(data_path)
    X_train, X_test, y_train, _y_test = split_data(df, test_size, seed)

    model = build_model()
    model.fit(X_train, y_train)

    model_dir = Path(os.getenv("MODEL_DIR", "models"))
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / os.getenv("MODEL_FILE", "iris_model.joblib")
    joblib.dump(model, model_path)
    print(f"Model zapisano: {model_path}")
    print(f"Liczba próbek treningowych: {len(X_train)}")
    print(f"Liczba próbek testowych: {len(X_test)}")
    return model_path


if __name__ == "__main__":
    train()
