"""Адаптер Beyond Fossil Fuels — Europe Coal Plants Database (уголь, ЕС)."""

from __future__ import annotations

from pathlib import Path

from ..config import load_config
from ..utils import get_logger
from .storage import adapt_beyondcoal

log = get_logger("adapter.beyondcoal")


def adapt(path: str | Path, cfg: dict | None = None):
    return adapt_beyondcoal(path, cfg or load_config())
