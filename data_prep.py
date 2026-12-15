import os

import pandas as pd
from dotenv import load_dotenv
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

load_dotenv()

DEFAULT_DATA_PATH = os.getenv("DATA_PATH", "sklearn:iris")
TARGET_COLUMN = os.getenv("TARGET_COLUMN", "target")


def load_data(path):
    """Wczytuje dane z CSV lub wbudowany zbiór iris i zwraca DataFrame."""
    if path == "sklearn:iris":
        dataset = load_iris(as_frame=True)
        df = dataset.frame.copy()
        return df
    return pd.read_csv(path)


def split_data(df, test_size, seed):
    """Dzieli DataFrame na X_train, X_test, y_train, y_test."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df musi być obiektem pandas.DataFrame")
    if df.empty:
        raise ValueError("Nie można dzielić pustego DataFrame")
    if not 0 < float(test_size) < 1:
        raise ValueError("test_size musi należeć do przedziału (0, 1)")
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Brak kolumny docelowej: {TARGET_COLUMN}")
    if df[TARGET_COLUMN].isna().any():
        raise ValueError(f"Kolumna {TARGET_COLUMN} zawiera braki danych")

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    if X.empty:
        raise ValueError("Brak kolumn z cechami")
    return train_test_split(
        X, y, test_size=float(test_size), random_state=int(seed), stratify=y
    )
