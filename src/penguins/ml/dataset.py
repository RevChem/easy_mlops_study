"""Датасет для обучения: перемешанные части, каждая помещается в память."""

import argparse
import shutil
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import structlog

from penguins.logs import configure_logging
from penguins.ml.data import DATASET, read_chunks
from penguins.ml.features import CATEGORICAL, NUMERIC, TARGET

log = structlog.get_logger("penguins.ml.dataset")

PREPARED = Path("data/prepared")  # Куда пишется результат
PARTS = 10  # Число частей
SAMPLE_ROWS = 100_000

SCHEMA = pa.schema(
    [(name, pa.string()) for name in [TARGET, *CATEGORICAL]]
    + [(name, pa.float64()) for name in NUMERIC]
)


def prepare(
    chunks: Iterable[pd.DataFrame], folder: Path, parts: int = PARTS, seed: int = 42
) -> None:
    """Раскладывает строки по частям и перемешивает каждую часть."""
    if folder.exists():
        raise FileExistsError(f"Папка {folder} уже есть, укажите другую")
    draft = folder.with_name(f"{folder.name}.tmp")
    shutil.rmtree(draft, ignore_errors=True)
    draft.mkdir(parents=True)

    random = np.random.default_rng(seed)
    seen: Counter[str] = Counter()
    paths = [draft / f"part-{number:04}.arrow" for number in range(parts)]
    writers = [pa.ipc.new_stream(str(path), SCHEMA) for path in paths]
    for chunk in chunks:
        shuffled = chunk.sample(frac=1, random_state=random)
        # Пингвины каждого вида раздаются частям по кругу, как карты.
        number = shuffled[TARGET].map(seen) + shuffled.groupby(TARGET).cumcount()
        seen.update(shuffled[TARGET])
        for part, rows in shuffled.groupby(number % parts):
            table = pa.Table.from_pandas(rows, SCHEMA, preserve_index=False)
            writers[int(part)].write_table(table)
    for writer in writers:
        writer.close()

    for path in paths:
        with pa.OSFile(str(path)) as file:
            rows = pa.ipc.open_stream(file).read_pandas()
        shuffled = rows.sample(frac=1, random_state=random)
        shuffled.to_parquet(path.with_suffix(".parquet"), index=False)
        path.unlink()
    draft.rename(folder)
    log.info("dataset_prepared", folder=str(folder), parts=parts, rows=seen.total())


def list_parts(folder: Path) -> list[Path]:
    """Возвращает пути к частям датасета."""
    paths = sorted(folder.glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"В {folder} нет датасета, выполните just prepare")
    return paths


def read_part(path: Path) -> pd.DataFrame:
    """Читает одну часть. Пропуск всегда NaN: None трансформеры не заполняют."""
    data = pd.read_parquet(path)
    return data.where(data.notna(), np.nan)


def split_parts(
    paths: list[Path], folds: int = 5
) -> list[tuple[list[Path], list[Path]]]:
    """Делит части на пары «обучение, тест». В тесте каждая часть один раз."""
    if len(paths) < folds:
        raise ValueError(f"Частей {len(paths)}, а фолдов {folds}")
    tests = [paths[fold::folds] for fold in range(folds)]
    return [([path for path in paths if path not in test], test) for test in tests]


def read_sample(paths: list[Path], rows: int = SAMPLE_ROWS) -> pd.DataFrame:
    """Читает столько частей, чтобы набралось нужное число строк."""
    sample: list[pd.DataFrame] = []
    for path in paths:
        sample.append(read_part(path))
        if sum(map(len, sample)) >= rows:
            break
    return pd.concat(sample, ignore_index=True)


def main() -> None:
    """Готовит датасет из командной строки."""
    configure_logging()
    parser = argparse.ArgumentParser(description="Подготовить датасет")
    parser.add_argument("source", type=Path, nargs="?", default=DATASET)
    parser.add_argument("folder", type=Path, nargs="?", default=PREPARED)
    parser.add_argument("--parts", type=int, default=PARTS)
    args = parser.parse_args()
    prepare(read_chunks(args.source), args.folder, args.parts)


if __name__ == "__main__":
    main()
