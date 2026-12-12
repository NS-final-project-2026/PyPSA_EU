"""Вспомогательные функции: контрольные суммы, манифест источников, IO."""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from . import config

SOURCE_FIELDS = [
    "source_id", "url", "local_path", "downloaded_at_utc", "data_year", "version",
    "size_bytes", "sha256", "license", "status", "notes",
]


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def is_valid_tiff(path: Path) -> tuple[bool, str]:
    """Проверяет, что файл — читаемый GeoTIFF, а не HTML-страница ошибки."""
    try:
        import rasterio
    except ImportError:  # pragma: no cover
        return False, "rasterio не установлен"
    try:
        with rasterio.open(path) as ds:
            _ = ds.width, ds.height, ds.crs, ds.transform
            if ds.width <= 0 or ds.height <= 0:
                return False, "нулевые размеры растра"
            return True, f"{ds.driver} {ds.width}x{ds.height} {ds.crs}"
    except Exception as exc:  # noqa: BLE001
        return False, f"не читается как TIFF: {exc}"


def rel(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(config.PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)


def read_sources() -> list[dict]:
    path = config.PROCESSED_DIR / "sources.csv"
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write_sources(rows: Iterable[dict]) -> Path:
    path = config.PROCESSED_DIR / "sources.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted({r["source_id"]: r for r in rows}.values(), key=lambda r: r["source_id"])
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=SOURCE_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in SOURCE_FIELDS})
    return path


def upsert_source(rows: list[dict], **kw) -> list[dict]:
    """Добавляет/обновляет запись манифеста. Возвращает новый список."""
    rows = [r for r in rows if r["source_id"] != kw["source_id"]]
    rows.append({k: kw.get(k, "") for k in SOURCE_FIELDS})
    return rows


def dump_json(path: Path, obj) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1, default=str)
    return path


def load_json(path: Path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)
