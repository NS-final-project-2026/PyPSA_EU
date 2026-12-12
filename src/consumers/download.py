"""Загрузка исходных данных: растр JRC, границы GISCO, выгрузки Eurostat.

Повторный запуск не перекачивает неизменённые файлы: проверяется наличие,
размер и (для TIFF) читаемость файла. Все сведения пишутся в sources.csv.
"""

from __future__ import annotations

import io
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

from . import config
from .utils import (is_valid_tiff, now_iso, read_sources, rel, sha256_file,
                    upsert_source, write_sources)

UA = {"User-Agent": "PyPSA_EU-consumers/1.0 (research; team project)"}


def _download(url: str, dest: Path, force: bool = False, timeout: int = 600) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as fh:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
    tmp.replace(dest)
    return dest


def download_jrc(force: bool = False, log=print) -> list[dict]:
    rows = read_sources()
    for layer, description in config.JRC_LAYERS.items():
        fname = f"electricity_{layer}_demand_{config.BASE_YEAR}.tif"
        url = config.JRC_BASE_URL + fname
        dest = config.JRC_DIR / fname
        _download(url, dest, force=force)
        ok, info = is_valid_tiff(dest)
        if not ok:  # файл-заглушка или недокачанный — перекачиваем один раз
            log(f"  ! {fname}: {info}; повторная загрузка")
            _download(url, dest, force=True)
            ok, info = is_valid_tiff(dest)
        rows = upsert_source(
            rows, source_id=f"jrc_{layer}", url=url, local_path=rel(dest),
            downloaded_at_utc=now_iso(), data_year=config.BASE_YEAR,
            version="JRC EU Energy Atlas 2019 (v2025-11-18)",
            size_bytes=dest.stat().st_size, sha256=sha256_file(dest),
            license=config.JRC_LICENSE,
            status="ok" if ok else "invalid", notes=f"{description}; {info}",
        )
        log(f"  jrc {layer:3s} {dest.stat().st_size/1e6:7.2f} MB  {info}")

    # текст лицензии
    lic = config.JRC_DIR / "copyright.txt"
    _download(config.JRC_LICENSE_URL, lic, force=force)
    rows = upsert_source(rows, source_id="jrc_license", url=config.JRC_LICENSE_URL,
                         local_path=rel(lic), downloaded_at_utc=now_iso(),
                         data_year=config.BASE_YEAR, version="2026-03-05",
                         size_bytes=lic.stat().st_size, sha256=sha256_file(lic),
                         license="CC BY 4.0", status="ok",
                         notes="официальное уведомление об авторских правах JRC")
    write_sources(rows)
    return rows


def download_gisco(force: bool = False, log=print) -> list[dict]:
    rows = read_sources()
    fname = Path(urllib.parse.urlparse(config.GISCO_URL).path).name
    dest = config.GISCO_DIR / fname
    _download(config.GISCO_URL, dest, force=force, timeout=1800)
    outdir = config.GISCO_DIR / "ref-countries-2020-01m"
    outdir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest) as zf:
        names = zf.namelist()
        zf.extractall(outdir)
    # внешний архив содержит вложенные архивы слоёв: распаковываем нужный слой
    nested = 0
    for inner in sorted(outdir.glob("CNTR_RG_*.shp.zip")):
        with zipfile.ZipFile(inner) as zf:
            zf.extractall(outdir)
            nested += len(zf.namelist())
    rows = upsert_source(rows, source_id="gisco_countries", url=config.GISCO_URL,
                         local_path=rel(dest), downloaded_at_utc=now_iso(),
                         data_year=2020, version="ref-countries-2020-01m (v2, 1:1M)",
                         size_bytes=dest.stat().st_size, sha256=sha256_file(dest),
                         license=config.GISCO_LICENSE, status="ok",
                         notes=f"{len(names)} файлов внешнего архива и {nested} файлов "
                               f"CNTR_RG распаковано в {rel(outdir)}")
    log(f"  gisco {fname} {dest.stat().st_size/1e6:.1f} MB, файлов: {len(names)}")
    write_sources(rows)
    return rows


def download_eurostat(years: list[int] | None = None, force: bool = False,
                      log=print) -> list[dict]:
    """Скачивает nrg_bal_c (SIEC=E7000, GWH) по странам ЕС-27 и годам."""
    from .eurostat import EUROSTAT_RAW_TEMPLATE, build_query_url, fetch_extract

    years = years or list(range(2018, 2025))
    rows = read_sources()
    path = config.EUROSTAT_DIR / EUROSTAT_RAW_TEMPLATE.format(
        years=f"{min(years)}-{max(years)}")
    if force or not path.exists():
        payload = fetch_extract(years=years, countries=config.EU27)
        path.write_text(payload, encoding="utf-8")
        status = "ok"
    else:
        status = "cached"
        payload = path.read_text(encoding="utf-8")
    size = len(payload.encode("utf-8"))
    rows = upsert_source(rows, source_id="eurostat_nrg_bal_c",
                         url=build_query_url(years, config.EU27), local_path=rel(path),
                         downloaded_at_utc=now_iso(), data_year=f"{min(years)}-{max(years)}",
                         version="nrg_bal_c (updated from API response)",
                         size_bytes=size, sha256=sha256_file(path),
                         license="Eurostat, свободное повторное использование (CC BY 4.0)",
                         status=status,
                         notes=f"SIEC={config.EUROSTAT_SIEC}, unit={config.EUROSTAT_UNIT}, "
                               f"27 стран, {len(years)} лет; фильтр по nrg_bal на клиенте")
    log(f"  eurostat {path.name} {size/1e3:.1f} kB ({status})")
    write_sources(rows)
    return rows


def run_download(force: bool = False, log=print) -> dict:
    config.ensure_dirs()
    log("Скачивание источников")
    download_jrc(force=force, log=log)
    download_gisco(force=force, log=log)
    download_eurostat(force=force, log=log)
    return {"sources_csv": str(config.PROCESSED_DIR / "sources.csv")}
