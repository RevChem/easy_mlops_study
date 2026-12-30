"""Тесты загрузки данных."""

from pathlib import Path

from penguins.ml.data import load_data


def test_dot_in_sex_becomes_missing(tmp_path: Path) -> None:
    path = tmp_path / "penguins.csv"
    path.write_text("species,sex\nGentoo,.\nAdelie,MALE\n")

    data = load_data(path)

    assert data["sex"].isna().tolist() == [True, False]


def test_real_dataset_has_expected_values() -> None:
    data = load_data()

    assert set(data["species"]) == {"Adelie", "Chinstrap", "Gentoo"}
    assert set(data["sex"].dropna()) == {"MALE", "FEMALE"}
