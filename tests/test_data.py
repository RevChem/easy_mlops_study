"""Тесты загрузки данных."""

from pathlib import Path

from penguins.ml.data import load_data, read_chunks


def test_dot_in_sex_becomes_missing(tmp_path: Path) -> None:
    path = tmp_path / "penguins.csv"
    path.write_text("species,sex\nGentoo,.\nAdelie,MALE\n")

    data = load_data(path)

    assert data["sex"].isna().tolist() == [True, False]


def test_real_dataset_has_expected_values() -> None:
    data = load_data()

    assert set(data["species"]) == {"Adelie", "Chinstrap", "Gentoo"}
    assert set(data["sex"].dropna()) == {"MALE", "FEMALE"}


def test_file_is_read_in_chunks() -> None:
    sizes = [len(chunk) for chunk in read_chunks(rows=100)]

    assert sizes == [100, 100, 100, 44]


def test_types_do_not_depend_on_content(tmp_path: Path) -> None:
    path = tmp_path / "penguins.csv"
    path.write_text("body_mass_g,sex\n3750,\n3800,\n")

    [chunk] = read_chunks(path)

    assert chunk.dtypes.astype(str).to_dict() == {
        "body_mass_g": "float64",
        "sex": "object",
    }
