"""Тесты подготовки признаков."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from penguins.ml.data import load_data
from penguins.ml.dataset import list_parts, read_sample, split_parts
from penguins.ml.features import (
    NUMERIC,
    build_features_transformer,
    build_target_transformer,
)

PENGUIN = {
    "island": "Biscoe",
    "culmen_length_mm": 48.6,
    "culmen_depth_mm": 16.0,
    "flipper_length_mm": 230.0,
    "body_mass_g": 5800.0,
    "sex": "MALE",
}


@pytest.fixture
def data() -> pd.DataFrame:
    return load_data()


@pytest.fixture
def train(dataset: Path) -> pd.DataFrame:
    """Обучающие части первого фолда."""
    return read_sample(split_parts(list_parts(dataset))[0][0])


def test_features_have_nine_columns_without_gaps(
    train: pd.DataFrame, data: pd.DataFrame
) -> None:
    features = build_features_transformer().fit(train)

    x = features.transform(data)

    assert x.shape == (344, 9)
    assert not np.isnan(x).any()


def test_means_come_from_training_data_only(train: pd.DataFrame) -> None:
    features = build_features_transformer().fit(train)

    scaler = features.named_transformers_["numeric"]["standardscaler"]

    assert scaler.mean_ == pytest.approx(train[NUMERIC].mean().to_numpy())


def test_target_becomes_class_number(data: pd.DataFrame) -> None:
    target = build_target_transformer().fit(data)

    numbers = target.transform(pd.DataFrame({"species": ["Adelie", "Gentoo"]}))

    assert numbers.ravel().tolist() == [0, 2]


@pytest.mark.parametrize(
    ("change", "columns", "expected"),
    [
        ({"island": "Ross"}, slice(4, 7), [0, 0, 0]),
        ({"body_mass_g": None}, slice(3, 4), [0]),
    ],
    ids=["незнакомый остров", "нет массы"],
)
def test_unusual_penguin_does_not_break(
    data: pd.DataFrame, change: dict[str, object], columns: slice, expected: list[int]
) -> None:
    features = build_features_transformer().fit(data)

    row = features.transform(pd.DataFrame([PENGUIN | change]))[0]

    assert row[columns] == pytest.approx(expected)
