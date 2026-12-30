"""Тесты общих задач: лог и повторы."""

from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest
from structlog.testing import capture_logs

from penguins.flows.tasks import load_dataset
from penguins.ml.data import DATASET

FAST = load_dataset.with_options(retry_delay_seconds=0)


def test_load_dataset_writes_log() -> None:
    with capture_logs() as logs:
        load_dataset.fn(DATASET)

    assert logs == [
        {
            "event": "dataset_loaded",
            "log_level": "info",
            "path": str(DATASET),
            "rows": 344,
        }
    ]


@pytest.mark.usefixtures("prefect_server")
def test_temporary_error_is_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    load = Mock(side_effect=[ConnectionError("нет сети"), pd.DataFrame({"a": [1]})])
    monkeypatch.setattr("penguins.flows.tasks.load_data", load)

    assert len(FAST(DATASET)) == 1
    assert load.call_count == 2


@pytest.mark.usefixtures("prefect_server")
def test_permanent_error_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    load = Mock(side_effect=FileNotFoundError("nope.csv"))
    monkeypatch.setattr("penguins.flows.tasks.load_data", load)

    with pytest.raises(FileNotFoundError):
        FAST(Path("nope.csv"))
    assert load.call_count == 1
