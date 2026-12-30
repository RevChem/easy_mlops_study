"""Подготовка признаков: таблица превращается в матрицу чисел без пропусков."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

NUMERIC = ["culmen_length_mm", "culmen_depth_mm", "flipper_length_mm", "body_mass_g"]
CATEGORICAL = ["island", "sex"]
TARGET = "species"


def build_features_transformer() -> ColumnTransformer:
    """Создаёт трансформер признаков: из 6 столбцов получается 9 чисел."""
    numeric = make_pipeline(SimpleImputer(strategy="mean"), StandardScaler())
    categorical = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore"),
    )
    return ColumnTransformer(
        [
            ("numeric", numeric, NUMERIC),
            ("categorical", categorical, CATEGORICAL),
        ],
    )


def build_target_transformer() -> ColumnTransformer:
    """Создаёт трансформер ответа: название вида превращается в номер."""
    return ColumnTransformer([("species", OrdinalEncoder(), [TARGET])])
