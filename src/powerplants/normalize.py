"""Стадия 2: нормализация исходных записей.

Каждый файл обрабатывается своим адаптером; результат приводится к единой
схеме (adapters.base.RECORD_COLUMNS) и сохраняется без потери первичных полей
(оригинальное имя, значение и единицы мощности, исходный статус, топливо).

Артефакты:
  intermediate/source_records.parquet
  reports/source_profiles.csv
  reports/source_schema_mapping.csv
  reports/source_exceptions.csv
  reports/normalize_log.json
"""

from __future__ import annotations

import json
import traceback
from pathlib import Path

import pandas as pd

from .adapters import ADAPTERS
from .adapters.base import RECORD_COLUMNS
from .config import load_config, pdir
from .sources import MODELBLOCKS_FILES, SOURCES
from .utils import get_logger, write_csv, write_json

log = get_logger("normalize")


def _paths_for(src: dict, raw: Path) -> list[tuple[str, Path]]:
    """(source_id_effective, path).

    Modelblocks — архивные копии трекеров GEM (та же семья и версия, что и
    свежие файлы) — как независимый источник не используются. Из архива
    берётся только TZ-SAM.gpkg (стабильная версия TransitionZero).
    """
    sid = src["source_id"]
    if sid.startswith("modelblocks"):
        return []
    if sid == "tz_sam_2024q1_polygons":
        archive = raw / "modelblocks" / "TZ-SAM.gpkg"
        if archive.exists():
            return [(sid, archive)]
    return [(sid, raw / src.get("subdir", "") / src["filename"])]


def adapter_handles(filename: str) -> bool:
    return filename.lower().endswith((".xlsx", ".csv", ".gpkg", ".zip")) and not filename.startswith("EIA")


def run_normalize(**_) -> dict:
    cfg = load_config()
    raw = pdir("raw", cfg)
    inter = pdir("intermediate", cfg)
    rep = pdir("reports", cfg)

    frames: list[pd.DataFrame] = []
    unit_frames: list[pd.DataFrame] = []
    profiles: list[dict] = []
    schema_rows: list[dict] = []
    exceptions: list[pd.DataFrame] = []
    log_entries: list[dict] = []

    for src in SOURCES:
        module = ADAPTERS.get(src["source_id"])
        if module is None:
            log.info("[%s] пропуск: не источник станций (%s)", src["source_id"], src["dataset_name"])
            log_entries.append({"source_id": src["source_id"], "status": "skipped_reference",
                                "reason": "агрегат/контрольные данные — не источник объектов"})
            continue

        for sid, path in _paths_for(src, raw):
            if not path.exists():
                log.warning("[%s] файл отсутствует: %s", sid, path)
                log_entries.append({"source_id": sid, "status": "missing_file",
                                    "path": str(path)})
                continue
            log.info("[%s] нормализация %s", sid, path.name)
            try:
                res = module.adapt(path, {**cfg, "_source_id": sid})
            except Exception as exc:  # noqa: BLE001
                log.error("[%s] ошибка адаптера: %s", sid, exc)
                log_entries.append({"source_id": sid, "status": "adapter_error",
                                    "error": f"{type(exc).__name__}: {exc}",
                                    "traceback": traceback.format_exc()[-1500:]})
                continue

            frame = res.frame
            frame["source_id"] = sid
            frames.append(frame)
            profiles.append({**res.profile, "source_id": sid,
                             "file": path.name, "bytes": path.stat().st_size})
            for m in res.schema_map:
                schema_rows.append({"source_id": sid, **m})
            if res.extra.get("units") is not None and len(res.extra["units"]):
                u = res.extra["units"].copy()
                u["source_id"] = sid
                unit_frames.append(u)
            if res.exceptions is not None and len(res.exceptions):
                exc = res.exceptions.copy()
                exc["source_id"] = sid
                exceptions.append(exc)
            log_entries.append({"source_id": sid, "status": "ok",
                                "rows": int(len(frame)),
                                "with_coords": res.profile.get("rows_with_coords"),
                                "with_capacity": res.profile.get("rows_with_capacity")})
            log.info("[%s] ok: %d записей, с координатами %d", sid, len(frame),
                     res.profile.get("rows_with_coords", 0))

    if not frames:
        raise RuntimeError("ни один источник не нормализован")

    records = pd.concat(frames, ignore_index=True)
    for col in RECORD_COLUMNS:
        if col not in records.columns:
            records[col] = ""
    records = records[RECORD_COLUMNS]

    # --- страна по координатам (Natural Earth): заполнение и проверка ----
    geo_path = raw / "geo" / "ne_50m_admin_0_countries.geojson"
    if geo_path.exists():
        from .geo import assign_countries

        has_xy = records["lat"].notna() & records["lon"].notna()
        if has_xy.any():
            assigned = assign_countries(records.loc[has_xy, "lat"],
                                        records.loc[has_xy, "lon"], geo_path)
            geo_iso = pd.Series("", index=records.index, dtype="object")
            geo_iso.loc[records.index[has_xy]] = assigned
            empty = records["country"].fillna("").eq("") & geo_iso.ne("")
            records.loc[empty, "country"] = geo_iso[empty]
            records.loc[empty, "country_src"] = (
                records.loc[empty, "country_src"].fillna("").astype(str) + " (geo)"
            ).str.strip()
            both = records["country"].fillna("").ne("") & geo_iso.ne("")
            mismatch = both & (records["country"] != geo_iso)
            records.loc[mismatch, "quality_flags"] = (
                records.loc[mismatch, "quality_flags"].fillna("").astype(str) + ";country_geo_mismatch"
            ).str.strip(";")
            log.info("Страна по координатам: заполнено %d, расхождений %d",
                     int(empty.sum()), int(mismatch.sum()))

    out = inter / "source_records.parquet"
    records.to_parquet(out, index=False)
    log.info("source_records.parquet: %d записей, %d колонок", len(records), records.shape[1])

    if unit_frames:
        units = pd.concat(unit_frames, ignore_index=True)
        units.to_parquet(inter / "source_units.parquet", index=False)
        log.info("source_units.parquet: %d блоков", len(units))

    prof = pd.DataFrame(profiles)
    write_csv(prof, rep / "source_profiles.csv")
    write_csv(pd.DataFrame(schema_rows), rep / "source_schema_mapping.csv")
    if exceptions:
        exc_df = pd.concat(exceptions, ignore_index=True)
    else:
        exc_df = pd.DataFrame(columns=["source_id", "source_record_id", "reason"])
    write_csv(exc_df, rep / "source_exceptions.csv")
    write_json(log_entries, rep / "normalize_log.json")

    by_family = records.groupby("source_family").size().to_dict()
    return {
        "records": int(len(records)),
        "sources": int(records["source_id"].nunique()),
        "by_family": by_family,
        "with_coords": int((records["lat"].notna() & records["lon"].notna()).sum()),
        "with_capacity": int(records["capacity_mw_src"].notna().sum()),
    }
