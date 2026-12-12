"""Служебные функции: хеши, нормализация названий, единицы, геометрия."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import sys
import unicodedata
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

try:  # необязательно
    from unidecode import unidecode
except Exception:  # pragma: no cover
    def unidecode(s):  # type: ignore
        return s


LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s | %(message)s"


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter(LOG_FORMAT, datefmt="%H:%M:%S"))
        logger.addHandler(h)
        logger.setLevel(logging.INFO)
    return logger


# --------------------------------------------------------------------------- #
# Файлы
# --------------------------------------------------------------------------- #
def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def write_csv(df: pd.DataFrame, path: str | Path, **kw) -> Path:
    """CSV: UTF-8, запятая, пустые поля вместо NaN, без индекса."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8", na_rep="", lineterminator="\n", **kw)
    return path


def read_json(path: str | Path, default=None):
    p = Path(path)
    if not p.exists():
        return default
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def write_json(obj, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2)
    return path


# --------------------------------------------------------------------------- #
# Названия
# --------------------------------------------------------------------------- #
_PUNCT_RE = re.compile(r"[^\w\s]+", re.UNICODE)
_WS_RE = re.compile(r"\s+")

# Слова, не несущие идентичности объекта (в разных языках)
_GENERIC_TOKENS = {
    "power", "plant", "station", "pp", "hpp", "tpp", "spp", "gpp", "chp",
    "kraftwerk", "heizkraftwerk", "kohlekraftwerk", "gaskraftwerk",
    "wasserkraftwerk", "pumpspeicherkraftwerk", "kernkraftwerk",
    "centrale", "centralele", "central", "electric", "electrique", "electrica",
    "электростанция", "гэс", "тэс", "тэц", "аэс", "станция",
}


def norm_name(name) -> str:
    """Нормализованное представление названия для сопоставления.

    Unicode NFKC -> удаление диакритики (unidecode) -> casefold ->
    пунктуация в пробел -> схлопывание пробелов.
    Исходное название сохраняется отдельно и не изменяется.
    """
    if name is None or (isinstance(name, float) and math.isnan(name)):
        return ""
    s = str(name)
    s = unicodedata.normalize("NFKC", s)
    s = unidecode(s)
    s = s.casefold()
    s = s.replace("ß", "ss")
    s = _PUNCT_RE.sub(" ", s)
    s = _WS_RE.sub(" ", s).strip()
    return s


def strip_generic(norm: str) -> str:
    """Убирает общие слова (power plant и т.п.) для сравнения."""
    if not norm:
        return ""
    toks = [t for t in norm.split() if t not in _GENERIC_TOKENS]
    return " ".join(toks) if toks else norm


def norm_code_list(value) -> str:
    """';'-список кодов (для quality_flags/source)."""
    if value is None:
        return ""
    if isinstance(value, (list, tuple, set)):
        items = [str(v) for v in value]
    else:
        items = str(value).split(";")
    seen, out = set(), []
    for it in items:
        it = it.strip()
        if it and it not in seen:
            seen.add(it)
            out.append(it)
    return ";".join(out)


# --------------------------------------------------------------------------- #
# Геометрия
# --------------------------------------------------------------------------- #
EARTH_R_KM = 6371.0088


def haversine_km(lat1, lon1, lat2, lon2):
    """Геодезическое расстояние, км (векторизовано)."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_R_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def valid_coords(lat, lon) -> np.ndarray:
    lat = pd.to_numeric(lat, errors="coerce")
    lon = pd.to_numeric(lon, errors="coerce")
    ok = lat.notna() & lon.notna()
    ok &= lat.between(-90, 90) & lon.between(-180, 180)
    ok &= ~((lat == 0) & (lon == 0))
    return ok.to_numpy()


def in_bounding_box(lat, lon, bbox) -> np.ndarray:
    s, w, n, e = bbox
    lat = pd.to_numeric(lat, errors="coerce")
    lon = pd.to_numeric(lon, errors="coerce")
    ok = lat.between(s, n) & lon.between(w, e)
    return ok.fillna(False).to_numpy()


# --------------------------------------------------------------------------- #
# Числа
# --------------------------------------------------------------------------- #
def to_num(series, unit_scale: float = 1.0) -> pd.Series:
    """Приведение к float с поддержкой десятичной запятой."""
    if series.dtype.kind in "if":
        s = series.astype(float)
    else:
        s = series.astype(str).str.replace("\u00a0", "", regex=False)
        s = s.str.replace(",", ".", regex=False).str.strip()
        s = pd.to_numeric(s, errors="coerce")
    return s * unit_scale


def safe_div(a, b, default=0.0):
    try:
        if b in (0, None) or (isinstance(b, float) and math.isnan(b)):
            return default
        return a / b
    except Exception:
        return default
