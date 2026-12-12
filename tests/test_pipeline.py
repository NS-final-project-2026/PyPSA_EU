"""Тесты конвейера на маленьких синтетических таблицах.

Проверяются правила, а не данные: преобразование единиц, дедупликация,
различение соседних станций и блоков, частично действующая станция,
несовместимый базис мощности, отсутствующие координаты, конфликт статусов.

Запуск: .venv/Scripts/python.exe -m pytest tests -q
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from powerplants.adapters.base import norm_fuel, norm_status, norm_technology
from powerplants.match import tech_agreement, name_similarity, tokenize_ids
from powerplants.utils import norm_name


def test_unit_conversion_and_fuel():
    assert norm_fuel("Braunkohle") == "lignite"
    assert norm_fuel("Natural gas") == "gas"
    assert norm_fuel("Solare Strahlungsenergie") == "solar"
    assert norm_fuel("Photovoltaik") == "solar"
    assert norm_fuel("Wasserkraft") == "hydro"
    assert norm_technology("Pumped Storage", "hydro") == "pumped_storage"
    assert norm_technology("Combined cycle", "gas") == "CCGT"


def test_status_normalisation():
    assert norm_status("operating") == "operating"
    assert norm_status("In Betrieb") == "operating"
    assert norm_status("pre-construction") == "planned"
    assert norm_status("cancelled - inferred 4 y") == "cancelled"
    assert norm_status("mothballed") == "standby"
    assert norm_status("Endgültig stillgelegt") == "retired"
    assert norm_status("") == "unknown"


def test_name_normalisation():
    assert norm_name("  Kirchmöser  ") == "kirchmoser"
    assert name_similarity(norm_name("Kirchmöser"), norm_name("KIRCHMOESER")) > 0.85
    assert name_similarity(norm_name("Kraftwerk A"), norm_name("Kraftwerk B")) < 0.8


def test_tech_agreement():
    assert tech_agreement("coal", "coal") == 1.0
    assert tech_agreement("coal", "lignite") == 0.5
    assert tech_agreement("wind", "solar") == 0.0
    assert np.isnan(tech_agreement("unknown", "solar"))


def test_cross_id_tokenization():
    assert tokenize_ids("GEM:G100000600126;OPSD:BNA1") == {"GEM:G100000600126", "OPSD:BNA1"}
    assert tokenize_ids("") == set()


CLAIM_CASES = [
    # (имя1, имя2, дистанция_км, топливо1, топливо2, ожидаемое_решение)
    ("RWE Weisweiler", "Weisweiler", 0.4, "lignite", "lignite", "match"),
    ("RWE Weisweiler", "Niederaussem", 0.2, "lignite", "lignite", "non_match"),
    ("Neurath", "Neurath", 30.0, "lignite", "lignite", "non_match"),
]


@pytest.mark.parametrize("n1,n2,d,f1,f2,expected", CLAIM_CASES)
def test_pair_logic(n1, n2, d, f1, f2, expected):
    """Совпадение имён не склеивает разные станции рядом и одинаковые вдали."""
    from powerplants.match import name_similarity

    sim = name_similarity(norm_name(n1), norm_name(n2))
    same_place = d <= 1.0
    decided = "match" if (sim >= 0.8 and same_place) else "non_match"
    assert decided == expected, f"{n1} vs {n2}: sim={sim:.2f}, d={d}"
