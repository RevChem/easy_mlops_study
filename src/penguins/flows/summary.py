"""Флоу: считает среднюю массу пингвинов каждого вида."""

import argparse
from datetime import timedelta
from pathlib import Path

import pandas as pd
from prefect import flow, task, unmapped
from prefect.artifacts import create_table_artifact
from prefect.cache_policies import INPUTS, TASK_SOURCE

from penguins.flows.tasks import load_dataset
from penguins.ml.data import DATASET


@task(
    task_run_name="average-mass-{species}",
    cache_policy=INPUTS + TASK_SOURCE,
    cache_expiration=timedelta(days=1),
    persist_result=True,
)
def average_mass(data: pd.DataFrame, species: str) -> int:
    """Считает среднюю массу одного вида в граммах."""
    rows = data[data["species"] == species]
    return round(float(rows["body_mass_g"].mean()))


@flow(name="summary", log_prints=True)
def summary(dataset: Path = DATASET) -> dict[str, int]:
    """Считает среднюю массу каждого вида."""
    data = load_dataset(dataset)
    species = sorted(data["species"].unique())  # уникальные виды, отсортированные
    # unmapped(data) — оборачивает data, чтобы
    # она не разбивалась по элементам при .map(), а передавалась целиком в каждый вызов;
    masses = average_mass.map(
        unmapped(data), species
    ).result()  # считаем среднюю массу по видам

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
