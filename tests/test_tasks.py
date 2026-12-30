"""Тесты общих задач: лог и повторы."""

from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest
from structlog.testing import capture_logs

from penguins.flows.tasks import load_totals
from penguins.ml.data import DATASET

FAST = load_totals.with_options(retry_delay_seconds=0)


def test_load_totals_writes_log() -> None:
    with capture_logs() as logs:
        load_totals.fn(DATASET)

    assert logs == [
        {
            "event": "dataset_read",
            "log_level": "info",
            "path": str(DATASET),
            "rows": 344,
        }
    ]


@pytest.mark.usefixtures("prefect_server")
def test_temporary_error_is_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    chunk = pd.DataFrame({"species": ["Gentoo"], "body_mass_g": [5000.0]})
    read = Mock(side_effect=[ConnectionError("нет сети"), [chunk]])
    monkeypatch.setattr("penguins.flows.tasks.read_chunks", read)

    assert len(FAST(DATASET)) == 1
    assert read.call_count == 2


@pytest.mark.usefixtures("prefect_server")
def test_permanent_error_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    read = Mock(side_effect=FileNotFoundError("nope.csv"))
    monkeypatch.setattr("penguins.flows.tasks.read_chunks", read)

    with pytest.raises(FileNotFoundError):
        FAST(Path("nope.csv"))
    assert read.call_count == 1
