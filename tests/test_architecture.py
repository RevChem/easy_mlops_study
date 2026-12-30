"""Границы слоёв: код обучения не знает, кто и как его запускает."""

import ast
from pathlib import Path

import pytest

PACKAGE = Path("src/penguins")
FORBIDDEN = {
    "ml": ("prefect", "penguins.flows"),
}


def imported_names(path: Path) -> set[str]:
    """Имена всех модулей, которые импортирует файл."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text("utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


@pytest.mark.parametrize("layer", FORBIDDEN)
def test_layer_does_not_import_outer_code(layer: str) -> None:
    for path in (PACKAGE / layer).rglob("*.py"):
        for name in imported_names(path):
            assert not name.startswith(FORBIDDEN[layer]), f"{path}: {name}"
