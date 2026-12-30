"""Общие настройки тестов."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from prefect.settings import PREFECT_LOCAL_STORAGE_PATH, temporary_settings
from prefect.testing.utilities import prefect_test_harness

from penguins.ml.data import read_chunks
from penguins.ml.dataset import prepare


@pytest.fixture(scope="session")
def prefect_server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Поднимает временный Prefect-сервер с отдельной папкой для результатов."""
    storage = tmp_path_factory.mktemp("prefect-results")
    with (
        temporary_settings({PREFECT_LOCAL_STORAGE_PATH: storage}),
        prefect_test_harness(),
    ):
        yield


@pytest.fixture(scope="session")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Папка с подготовленным датасетом, одна на все тесты."""
    folder = tmp_path_factory.mktemp("data") / "prepared"
    prepare(read_chunks(), folder)
    return folder
