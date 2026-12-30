"""Тесты логов."""

import json
import logging

import pytest
import structlog

from penguins.logs import configure_logging


def test_json_format(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("LOG_FORMAT", "json")
    monkeypatch.setattr(logging.getLogger("penguins"), "handlers", [])

    configure_logging()
    structlog.get_logger("penguins.flows.tasks").info("dataset_loaded", rows=344)

    line = json.loads(capsys.readouterr().out)
    assert line["event"] == "dataset_loaded"
    assert line["level"] == "info"
    assert line["logger"] == "penguins.flows.tasks"
    assert line["rows"] == 344
