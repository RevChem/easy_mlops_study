"""Задачи Prefect, общие для всех флоу."""

from pathlib import Path
from typing import Any

import pandas as pd
import structlog
from prefect import task
from prefect.client.schemas.objects import State
from prefect.tasks import exponential_backoff

from penguins.ml.data import load_data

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
    timeout_seconds=60,
)
def load_dataset(path: Path) -> pd.DataFrame:
    """Загружает данные, при временном сбое пробует ещё три раза."""
    data = load_data(path)
    log.info("dataset_loaded", path=str(path), rows=len(data))
    return data
