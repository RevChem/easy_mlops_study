"""Тесты флоу summary."""

from pathlib import Path

import pandas as pd
import pytest

from penguins.flows.summary import average_mass, summary


def test_average_mass_uses_only_one_species() -> None:
    data = pd.DataFrame(
        {
            "species": ["Adelie", "Adelie", "Gentoo"],
            "body_mass_g": [3000.0, 4000.0, 9000.0],
        }
    )

    assert average_mass.fn(data, "Adelie") == 3500


@pytest.mark.usefixtures("prefect_server")
def test_flow_returns_mass_of_every_species() -> None:
    assert summary() == {"Adelie": 3701, "Chinstrap": 3733, "Gentoo": 5076}


@pytest.mark.usefixtures("prefect_server")
def test_flow_fails_without_file() -> None:
    with pytest.raises(FileNotFoundError):
        summary(dataset=Path("nope.csv"))
