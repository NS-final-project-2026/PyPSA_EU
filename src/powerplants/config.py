"""Загрузка конфигурации и общие константы."""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config" / "powerplants.yaml"


@functools.lru_cache(maxsize=1)
def load_config(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path else CONFIG_PATH
    with open(p, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["_project_root"] = str(PROJECT_ROOT)
    return cfg


def cfg_get(cfg: dict, dotted: str, default=None):
    cur: Any = cfg
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def pdir(key: str, cfg: dict | None = None) -> Path:
    """Путь из секции paths (создаётся при обращении)."""
    cfg = cfg or load_config()
    rel = cfg["paths"][key]
    p = PROJECT_ROOT / rel
    p.mkdir(parents=True, exist_ok=True)
    return p


EU27 = [
    "AT", "BE", "BG", "HR", "CY", "CZ", "DK", "EE", "FI", "FR", "DE", "GR",
    "HU", "IE", "IT", "LV", "LT", "LU", "MT", "NL", "PL", "PT", "RO", "SK",
    "SI", "ES", "SE",
]

# Группы статусов
STATUS_OPERATING = {"operating", "partially_operating"}
STATUS_NONOPERATING = {
    "standby", "temporarily_out_of_service", "construction", "planned",
    "retired", "cancelled", "unknown",
}

FOSSIL = {"coal", "lignite", "gas", "oil"}
VRE = {"wind", "solar"}
