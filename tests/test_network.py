"""Тесты нейросети и обучения."""

from pathlib import Path

import numpy as np
import pytest
import torch

from penguins.ml.dataset import list_parts, split_parts
from penguins.ml.network import PenguinsNetwork, load, save
from penguins.ml.training import PenguinBatches, evaluate, fit_transformers, train


@pytest.fixture
def batches(dataset: Path) -> tuple[PenguinBatches, PenguinBatches]:
    """Батчи первого фолда: обучение и тест."""
    train_paths, test_paths = split_parts(list_parts(dataset))[0]
    features, target = fit_transformers(train_paths)
    return (
        PenguinBatches(train_paths, features, target),
        PenguinBatches(test_paths, features, target),
    )


@pytest.fixture
def x() -> np.ndarray:
    """Пять строк по девять признаков."""
    return np.random.default_rng(42).normal(size=(5, 9))


def test_batches_are_full_and_cover_all_rows(
    batches: tuple[PenguinBatches, PenguinBatches],
) -> None:
    first, second = list(batches[0]), list(batches[0])

    *full, last = [len(y) for _, y in first]
    assert set(full) == {32}
    assert sum(full) + last == 344 - sum(len(y) for _, y in batches[1])
    assert not torch.equal(first[0][0], second[0][0])


def test_probabilities_sum_to_one(x: np.ndarray) -> None:
    probabilities = PenguinsNetwork().predict(x)

    assert probabilities.shape == (5, 3)
    assert probabilities.sum(axis=1) == pytest.approx(1)


def test_loss_goes_down_and_model_learns(
    batches: tuple[PenguinBatches, PenguinBatches],
) -> None:
    model = PenguinsNetwork()

    losses = list(train(model, batches[0]))

    assert len(losses) == 50
    assert losses[-1] < losses[0] / 2
    assert evaluate(model, batches[1])["test_accuracy"] > 0.9


def test_same_seed_gives_same_model(dataset: Path) -> None:
    paths = list_parts(dataset)
    models = [PenguinsNetwork(), PenguinsNetwork()]
    for model in models:
        batches = PenguinBatches(paths, *fit_transformers(paths))
        list(train(model, batches, epochs=2))

    for a, b in zip(models[0].parameters(), models[1].parameters(), strict=True):
        assert torch.equal(a, b)


def test_saved_model_gives_same_answers(x: np.ndarray, tmp_path: Path) -> None:
    model = PenguinsNetwork(seed=7)
    save(model, tmp_path / "model.pt")

    restored = load(tmp_path / "model.pt")

    assert np.array_equal(model.predict(x), restored.predict(x))
