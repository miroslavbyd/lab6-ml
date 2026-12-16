import os
from pathlib import Path

from dotenv import load_dotenv

from data_prep import load_data, split_data

load_dotenv()


def prepare():
    data_path = os.getenv("DATA_PATH", "sklearn:iris")
    test_size = float(os.getenv("TEST_SIZE", "0.2"))
    seed = int(os.getenv("RANDOM_SEED", "42"))
    target = os.getenv("TARGET_COLUMN", "target")

    df = load_data(data_path)
    X_train, X_test, y_train, y_test = split_data(df, test_size, seed)

    output = Path("data/processed")
    output.mkdir(parents=True, exist_ok=True)

    train = X_train.copy()
    train[target] = y_train
    test = X_test.copy()
    test[target] = y_test

    train.to_csv(output / "train.csv", index=False)
    test.to_csv(output / "test.csv", index=False)

    print("Dane przygotowane poprawnie.")


if __name__ == "__main__":
    prepare()
