"""Загрузка и очистка данных о пингвинах."""

from pathlib import Path

import numpy as np
import pandas as pd

DATASET = Path("data/penguins.csv")


def load_data(path: Path = DATASET) -> pd.DataFrame:
    """Загружает данные и заменяет ошибочную точку в поле sex на пропуск."""
    data = pd.read_csv(path)
    data["sex"] = data["sex"].replace(".", np.nan)
    return data
