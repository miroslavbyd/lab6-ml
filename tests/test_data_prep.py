import pandas as pd
import pytest

from data_prep import split_data


@pytest.fixture
def sample_df():
    # 30 próbek, po 10 dla każdej z trzech klas
    return pd.DataFrame(
        {
            "cecha_1": range(30),
            "cecha_2": [x * 2 for x in range(30)],
            "target": [0] * 10 + [1] * 10 + [2] * 10,
        }
    )


def test_split_sizes(sample_df):
    _, X_test, _, y_test = split_data(sample_df, 0.2, 42)
    assert len(X_test) == pytest.approx(len(sample_df) * 0.2, abs=1)
    assert len(y_test) == len(X_test)


def test_split_total_size(sample_df):
    X_train, X_test, y_train, y_test = split_data(sample_df, 0.25, 42)
    assert len(X_train) + len(X_test) == len(sample_df)
    assert len(y_train) + len(y_test) == len(sample_df)


def test_split_is_reproducible(sample_df):
    first = split_data(sample_df, 0.2, 42)
    second = split_data(sample_df, 0.2, 42)
    pd.testing.assert_frame_equal(first[0], second[0])
    pd.testing.assert_frame_equal(first[1], second[1])


def test_empty_dataframe_raises():
    with pytest.raises(ValueError, match="pustego"):
        split_data(pd.DataFrame(columns=["cecha", "target"]), 0.2, 42)


def test_invalid_test_size_raises(sample_df):
    with pytest.raises(ValueError, match="test_size"):
        split_data(sample_df, 1.2, 42)
