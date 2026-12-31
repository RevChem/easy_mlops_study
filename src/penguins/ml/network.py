"""Нейросеть, которая определяет вид пингвина."""

from pathlib import Path

import numpy as np
import torch
from torch import nn


class PenguinsNetwork(nn.Module):
    """Полносвязная сеть: 9 входов, слои 10 и 8, 3 выхода."""

    def __init__(self, inputs: int = 9, classes: int = 3, seed: int = 42) -> None:
        """Создаёт слои и задаёт начальные веса."""
        super().__init__()
        self.inputs = inputs
        self.classes = classes
        self.layers = nn.Sequential(
            nn.Linear(inputs, 10),
            nn.ReLU(),
            nn.Linear(10, 8),
            nn.ReLU(),
            nn.Linear(8, classes),
        )
        generator = torch.Generator().manual_seed(seed)
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight, generator=generator)
                nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Возвращает логиты: по одному числу на каждый вид."""
        logits: torch.Tensor = self.layers(x)
        return logits

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Возвращает вероятность каждого вида."""
        self.eval()
        with torch.inference_mode():
            logits = self(torch.as_tensor(x, dtype=torch.float32))
            probabilities: np.ndarray = torch.softmax(logits, dim=1).numpy()
        return probabilities


def save(model: PenguinsNetwork, path: Path) -> None:
    """Сохраняет размеры и веса сети."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "inputs": model.inputs,
            "classes": model.classes,
            "weights": model.state_dict(),
        },
        path,
    )


def load(path: Path) -> PenguinsNetwork:
    """Загружает сеть, сохранённую функцией save."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = PenguinsNetwork(checkpoint["inputs"], checkpoint["classes"])
    model.load_state_dict(checkpoint["weights"])
    model.eval()
    return model
