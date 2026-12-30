"""Задачи Prefect, общие для всех флоу."""

from pathlib import Path
from typing import Any

import pandas as pd
import structlog
from prefect import task
from prefect.client.schemas.objects import State
from prefect.tasks import exponential_backoff

from penguins.ml.data import read_chunks

# Именованный логгер для модуля penguins.flows.tasks
log = structlog.get_logger("penguins.flows.tasks")

TEMPORARY_ERRORS = (ConnectionError, TimeoutError)


def is_temporary(_task: Any, _task_run: Any, state: State) -> bool:
    """Разрешает повтор, только если ошибка может пройти сама."""
    error = state.result(raise_on_failure=False)
    return isinstance(error, TEMPORARY_ERRORS)


@task(
    retries=3,
    retry_delay_seconds=exponential_backoff(backoff_factor=2),
    retry_jitter_factor=0.5,
    retry_condition_fn=is_temporary,
    timeout_seconds=3600,
)
def load_totals(path: Path) -> pd.DataFrame:
    """Складывает массу по видам, читая файл кусками."""
    totals: list[pd.DataFrame] = []
    rows = 0
    for chunk in read_chunks(path):
        totals.append(chunk.groupby("species")["body_mass_g"].agg(["sum", "count"]))
        rows += len(chunk)
    log.info("dataset_read", path=str(path), rows=rows)
    return pd.concat(totals).groupby(level=0).sum()
