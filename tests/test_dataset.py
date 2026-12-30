"""Тесты подготовки датасета."""

from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pytest

from penguins.ml.data import load_data, read_chunks
from penguins.ml.dataset import list_parts, prepare, read_sample, split_parts


def test_every_row_is_kept_once(dataset: Path) -> None:
    prepared = read_sample(list_parts(dataset))
    columns = list(prepared.columns)

    expected = load_data()[columns].sort_values(columns, ignore_index=True)
    pd.testing.assert_frame_equal(
        prepared.sort_values(columns, ignore_index=True), expected
    )


def test_chunk_size_does_not_change_species_shares(tmp_path: Path) -> None:
    prepare(read_chunks(rows=50), tmp_path / "prepared")

    for path in list_parts(tmp_path / "prepared"):
        species = pd.read_parquet(path)["species"].value_counts()
        assert species["Adelie"] in (15, 16)
        assert species["Chinstrap"] in (6, 7)
        assert species["Gentoo"] in (12, 13)


def test_every_part_is_in_test_once(dataset: Path) -> None:
    paths = list_parts(dataset)

    folds = split_parts(paths)

    assert len(folds) == 5
    assert sorted(path for _, test in folds for path in test) == paths
    for train, test in folds:
        assert sorted(train + test) == paths


def test_sample_reads_only_needed_parts(dataset: Path) -> None:
    assert len(read_sample(list_parts(dataset), rows=60)) < 80


def test_failed_preparation_leaves_no_dataset(tmp_path: Path) -> None:
    def broken() -> Iterator[pd.DataFrame]:
        yield load_data()
        raise ConnectionError("нет сети")

    with pytest.raises(ConnectionError):
        prepare(broken(), tmp_path / "prepared")

    assert not (tmp_path / "prepared").exists()


def test_ready_dataset_is_not_overwritten(dataset: Path) -> None:
    with pytest.raises(FileExistsError):
        prepare(read_chunks(), dataset)
