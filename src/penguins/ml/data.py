"""Чтение исходного файла с данными о пингвинах."""

from collections.abc import Hashable, Iterator
from pathlib import Path

import numpy as np
import pandas as pd

DATASET = Path("data/penguins.csv")
CHUNK_ROWS = 100_000

TYPES: dict[Hashable, str] = {
    "species": "object",
    "island": "object",
    "sex": "object",
    "culmen_length_mm": "float64",
    "culmen_depth_mm": "float64",
    "flipper_length_mm": "float64",
    "body_mass_g": "float64",
}


def read_chunks(path: Path = DATASET, rows: int = CHUNK_ROWS) -> Iterator[pd.DataFrame]:
    """Читает файл кусками. В памяти находится только один из них."""
    with pd.read_csv(path, chunksize=rows, dtype=TYPES) as chunks:
        for chunk in chunks:
            chunk["sex"] = chunk["sex"].replace(".", np.nan)
            yield chunk


def load_data(path: Path = DATASET) -> pd.DataFrame:
    """Читает файл целиком. Только для маленьких файлов: ноутбук и тесты."""
    return pd.concat(read_chunks(path), ignore_index=True)
