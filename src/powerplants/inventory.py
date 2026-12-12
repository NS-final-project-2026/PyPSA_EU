"""Стадия 1: инвентаризация исходных файлов.

Создаёт:
  reports/sources_manifest.csv — реестр источников/файлов/версий/лицензий/sha256
  reports/inventory.md          — человекочитаемая сводка
Не скачивает ничего заново: только фиксирует фактическое состояние raw/.
"""

from __future__ import annotations

import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .config import load_config, pdir
from .sources import MODELBLOCKS_FILES, SOURCES
from .utils import get_logger, human_bytes, read_json, sha256_file, write_csv

log = get_logger("inventory")

MANIFEST_COLUMNS = [
    "source_id", "source_family", "dataset_name", "version", "publisher",
    "source_url", "retrieved_at", "reference_date", "local_path", "sha256",
    "license", "coverage", "minimum_capacity", "record_granularity",
    "download_status", "notes",
]


def _zip_inner_summary(path: Path) -> str | None:
    try:
        with zipfile.ZipFile(path) as zf:
            infos = zf.infolist()
        total = sum(i.file_size for i in infos)
        biggest = sorted(infos, key=lambda i: i.file_size, reverse=True)[:5]
        parts = "; ".join(f"{i.filename} ({human_bytes(i.file_size)})" for i in biggest)
        return f"{len(infos)} файлов, распаковано {human_bytes(total)}: {parts}"
    except Exception as exc:  # noqa: BLE001
        return f"zip не читается: {exc}"


def run_inventory(**_) -> dict:
    cfg = load_config()
    raw = pdir("raw", cfg)
    rep = pdir("reports", cfg)
    dl_log = read_json(raw / "download_log.json", default={}) or {}

    rows = []
    total_bytes = 0
    for src in SOURCES:
        files: list[tuple[str, Path]] = []
        if src["source_id"].startswith("modelblocks"):
            for fn in MODELBLOCKS_FILES:
                files.append((src["source_id"], raw / src["subdir"] / fn))
        else:
            files.append((src["source_id"], raw / src.get("subdir", "") / src["filename"]))

        for sid, path in files:
            entry = dl_log.get(f"{sid}:{path.name}") if sid.startswith("modelblocks") else dl_log.get(sid, {})
            entry = entry or {}
            exists = path.exists()
            size = path.stat().st_size if exists else 0
            if exists:
                total_bytes += size
            digest = sha256_file(path) if exists else ""
            status = entry.get("status") if exists else "missing"
            if exists and status in (None, "failed"):
                status = "present (вручную)"
            notes = src.get("notes", "") or ""
            if path.suffix == ".zip" and exists:
                notes = (notes + "; " if notes else "") + _zip_inner_summary(path)
            if not exists and entry.get("error"):
                notes = (notes + "; " if notes else "") + f"ошибка загрузки: {entry['error']}"
            rows.append(
                {
                    "source_id": sid,
                    "source_family": src["source_family"],
                    "dataset_name": src["dataset_name"],
                    "version": src["version"],
                    "publisher": src["publisher"],
                    "source_url": entry.get("url") or src["source_url"].replace("{file}", path.name),
                    "retrieved_at": entry.get("retrieved_at") or "",
                    "reference_date": src.get("reference_date", ""),
                    "local_path": str(path.relative_to(cfg["_project_root"])).replace("\\", "/"),
                    "sha256": digest,
                    "license": src.get("license", ""),
                    "coverage": src.get("coverage", ""),
                    "minimum_capacity": src.get("minimum_capacity", ""),
                    "record_granularity": src.get("record_granularity", ""),
                    "download_status": status,
                    "notes": notes,
                }
            )

    manifest = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    out = write_csv(manifest, rep / "sources_manifest.csv")
    log.info("sources_manifest.csv: %d файлов, %s", len(manifest), human_bytes(total_bytes))

    present = manifest[manifest.download_status != "missing"]
    missing = manifest[manifest.download_status == "missing"]
    lines = [
        "# Инвентаризация источников",
        "",
        f"Дата инвентаризации: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"Файлов на месте: **{len(present)}** / {len(manifest)}; объём {human_bytes(total_bytes)}",
        "",
        "| source_id | семья | версия | дата | файл | статус | источник |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in manifest.itertuples():
        lines.append(
            f"| {r.source_id} | {r.source_family} | {r.version} | {r.reference_date} | "
            f"{Path(r.local_path).name} | {r.download_status} | {r.publisher} |"
        )
    if len(missing):
        lines += ["", "## Отсутствующие файлы", ""]
        lines += [f"- {r.source_id}: {r.dataset_name} ({r.source_url})" for r in missing.itertuples()]
    (rep / "inventory.md").write_text("\n".join(lines), encoding="utf-8")
    return {"files": len(manifest), "missing": len(missing), "bytes": total_bytes}
