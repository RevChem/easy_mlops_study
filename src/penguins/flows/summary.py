"""Флоу: считает среднюю массу пингвинов каждого вида."""

import argparse
from datetime import timedelta
from pathlib import Path

import pandas as pd
from prefect import flow, task, unmapped
from prefect.artifacts import create_table_artifact
from prefect.cache_policies import INPUTS, TASK_SOURCE

from penguins.flows.tasks import load_totals
from penguins.ml.data import DATASET


@task(
    task_run_name="average-mass-{species}",
    cache_policy=INPUTS + TASK_SOURCE,
    cache_expiration=timedelta(days=1),
    persist_result=True,
)
def average_mass(totals: pd.DataFrame, species: str) -> int:
    """Считает среднюю массу одного вида в граммах."""
    masses = totals["sum"] / totals["count"]
    return round(float(masses[species]))


@flow(name="summary", log_prints=True)
def summary(dataset: Path = DATASET) -> dict[str, int]:
    """Считает среднюю массу каждого вида."""
    totals = load_totals(dataset)
    species = list(totals.index)
    masses = average_mass.map(unmapped(totals), species).result()

    result = dict(zip(species, masses, strict=True))  # сопоставляем вид -> масса
    print("Средняя масса:", result)  # выводим результат в консоль
    create_table_artifact(  # сохраняем таблицу как артефакт
        [{"species": name, "mass": mass} for name, mass in result.items()],
        key="penguins-mass",  # ключ артефакта
        description="Средняя масса по видам.",  # описание артефакта
    )
    return result  # возвращаем словарь вид -> средняя масса


def main() -> None:
    """Запускает флоу из командной строки."""
    parser = argparse.ArgumentParser(description=summary.description)
    parser.add_argument("--dataset", type=Path, default=DATASET, help="путь к данным")
    args = parser.parse_args()
    summary(dataset=args.dataset)


if __name__ == "__main__":
    main()
