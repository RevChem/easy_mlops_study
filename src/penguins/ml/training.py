"""Обучение и оценка нейросети. В памяти находится одна часть датасета."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import structlog
import torch
from sklearn.compose import ColumnTransformer
from torch import nn
from torch.utils.data import DataLoader, IterableDataset

from penguins.logs import configure_logging
from penguins.ml.dataset import (
    PREPARED,
    list_parts,
    read_part,
    read_sample,
    split_parts,
)
from penguins.ml.features import build_features_transformer, build_target_transformer
from penguins.ml.network import PenguinsNetwork, save

log = structlog.get_logger("penguins.ml.training")

MODEL_PATH = Path("models/penguins.pt")


class PenguinBatches(IterableDataset[tuple[torch.Tensor, torch.Tensor]]):
    """Готовые батчи из частей датасета, каждую эпоху в новом порядке."""

    def __init__(
        self,
        paths: list[Path],
        features: ColumnTransformer,
        target: ColumnTransformer,
        batch_size: int = 32,
        seed: int = 42,
    ) -> None:
        """Запоминает, что читать и чем готовить. Данные пока не читает."""
        self.paths = paths
        self.features = features
        self.target = target
        self.batch_size = batch_size
        self.random = np.random.default_rng(seed)

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Читает части по одной и отдаёт батчи."""
        rest = pd.DataFrame()
        for number in self.random.permutation(len(self.paths)):
            part = read_part(self.paths[number])
            shuffled = part.sample(frac=1, random_state=self.random)
            rows = pd.concat([rest, shuffled]) if len(rest) else shuffled
            # Неполный батч в конце части дополнится строками следующей.
            full = len(rows) - len(rows) % self.batch_size
            yield from self.to_batches(rows[:full])
            rest = rows[full:]
        yield from self.to_batches(rest)

    def to_batches(
        self, rows: pd.DataFrame
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Превращает строки таблицы в тензоры и режет их на батчи."""
        if rows.empty:
            return
        x = torch.as_tensor(self.features.transform(rows), dtype=torch.float32)
        y = torch.as_tensor(self.target.transform(rows), dtype=torch.long).reshape(-1)
        yield from zip(x.split(self.batch_size), y.split(self.batch_size), strict=True)


def fit_transformers(paths: list[Path]) -> tuple[ColumnTransformer, ColumnTransformer]:
    """Считает средние и категории по выборке из частей."""
    sample = read_sample(paths)
    features = build_features_transformer().fit(sample)
    target = build_target_transformer().fit(sample)
    return features, target


def train(
    model: PenguinsNetwork,
    batches: PenguinBatches,
    *,
    epochs: int = 50,
    learning_rate: float = 0.01,
) -> Iterator[float]:
    """Обучает сеть и после каждой эпохи отдаёт её среднюю ошибку."""
    loader = DataLoader(batches, batch_size=None)
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

    for _ in range(epochs):
        total_loss, rows = 0.0, 0
        for x, y in loader:
            optimizer.zero_grad()
            loss = loss_function(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
            rows += len(y)
        yield total_loss / rows


def evaluate(model: PenguinsNetwork, batches: PenguinBatches) -> dict[str, float]:
    """Считает потери и точность на данных, которых сеть не видела."""
    total_loss, correct, rows = 0.0, 0, 0
    model.eval()
    with torch.inference_mode():
        for x, y in batches:
            logits = model(x)
            total_loss += nn.functional.cross_entropy(logits, y, reduction="sum").item()
            correct += int((logits.argmax(dim=1) == y).sum())
            rows += len(y)
    return {"test_loss": total_loss / rows, "test_accuracy": correct / rows}


def main() -> None:
    """Обучает сеть на одном разделении данных и сохраняет её."""
    configure_logging()
    train_paths, test_paths = split_parts(list_parts(PREPARED))[0]
    features, target = fit_transformers(train_paths)
    model = PenguinsNetwork()

    batches = PenguinBatches(train_paths, features, target)
    for epoch, loss in enumerate(train(model, batches), start=1):
        if epoch % 10 == 0:
            log.info("epoch_finished", epoch=epoch, train_loss=loss)

    metrics = evaluate(model, PenguinBatches(test_paths, features, target))
    save(model, MODEL_PATH)
    log.info("model_saved", path=str(MODEL_PATH), **metrics)


if __name__ == "__main__":
    main()
