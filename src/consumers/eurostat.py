"""Eurostat nrg_bal_c: выгрузка, разбор, сверка с JRC и коэффициенты актуализации."""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

from . import config

EUROSTAT_RAW_TEMPLATE = "nrg_bal_c_siecE7000_GWH_eu27_{years}.json"
UA = {"User-Agent": "PyPSA_EU-consumers/1.0 (research; team project)"}


def build_query_url(years: list[int], countries: list[str],
                    unit: str = config.EUROSTAT_UNIT) -> str:
    q = [("format", "JSON"), ("lang", "EN"), ("siec", config.EUROSTAT_SIEC), ("unit", unit)]
    q += [("geo", c if c != "GR" else "EL") for c in countries]
    q += [("time", str(y)) for y in years]
    return config.EUROSTAT_API + "?" + urllib.parse.urlencode(q)


def fetch_extract(years: list[int], countries: list[str], timeout: int = 600) -> str:
    """Скачивает срез nrg_bal_c и возвращает тело ответа (JSON-текст)."""
    url = build_query_url(years, countries)
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8")


def parse_jsonstat(payload: str | dict) -> dict:
    """Разбирает ответ JSON-stat 2.0 в плоский словарь.

    Возвращает dict с ключами: values {(bal, geo, year): float|None}, labels,
    status, updated, query_url. Индексация плоского массива выполняется по
    порядку измерений из поля ``id`` (последнее измерение меняется быстрее всех).
    """
    d = json.loads(payload) if isinstance(payload, str) else payload
    dims = d["id"]
    sizes = d["size"]
    cats = {dim: d["dimension"][dim]["category"] for dim in dims}
    inv = {}
    for dim in dims:
        inv[dim] = {i: code for code, i in cats[dim]["index"].items()}
    labels = {dim: cats[dim].get("label", {}) for dim in dims}

    # множители для перевода плоского индекса в кортеж индексов измерений
    strides = {}
    acc = 1
    for dim, size in reversed(list(zip(dims, sizes))):
        strides[dim] = acc
        acc *= size

    status = d.get("status") or {}
    out: dict[tuple, float | None] = {}
    for key, val in d.get("value", {}).items():
        k = int(key)
        idx = {}
        for dim in dims:
            idx[dim] = (k // strides[dim]) % sizes[dims.index(dim)]
        out[(inv["nrg_bal"][idx["nrg_bal"]], inv["geo"][idx["geo"]],
             inv["time"][idx["time"]])] = val
    # помеченные, но отсутствующие значения
    for key, flag in status.items():
        k = int(key)
        idx = {dim: (k // strides[dim]) % sizes[dims.index(dim)] for dim in dims}
        rec = (inv["nrg_bal"][idx["nrg_bal"]], inv["geo"][idx["geo"]],
               inv["time"][idx["time"]])
        out.setdefault(rec, None)
    return {"values": out, "labels": labels, "status": status,
            "updated": d.get("updated"), "id": dims, "size": sizes,
            "unit": list(cats["unit"]["index"]), "siec": list(cats["siec"]["index"])}


def load_extract() -> dict:
    """Читает сохранённую выгрузку (файл с максимальным охватом лет)."""
    files = sorted(config.EUROSTAT_DIR.glob("nrg_bal_c_siecE7000_GWH_eu27_*.json"))
    if not files:
        raise FileNotFoundError(
            "Нет выгрузки Eurostat. Запустите: python -m consumers download")
    return parse_jsonstat(files[-1].read_text(encoding="utf-8"))


def sectors_table(extract: dict | None = None) -> pd.DataFrame:
    """Таблица по странам и годам: секторы JRC-совместимого разреза, ГВт·ч/год."""
    ext = extract or load_extract()
    vals = ext["values"]
    rows = []
    for (bal, geo, year), v in vals.items():
        rows.append({"nrg_bal": bal, "geo": config.CODE_NORMALIZATION.get(geo, geo),
                     "year": int(year), "value_gwh": v if v is not None else float("nan")})
    df = pd.DataFrame(rows)
    wide = (df.pivot_table(index=["geo", "year"], columns="nrg_bal",
                           values="value_gwh", aggfunc="first")
              .reset_index())
    wide.columns.name = None
    for col in config.EUROSTAT_BALANCES:
        if col not in wide.columns:
            wide[col] = float("nan")

    def comb(cols: list[str]) -> pd.Series:
        present = [c for c in cols if c in wide.columns]
        return wide[present].sum(axis=1, min_count=len(present))

    out = pd.DataFrame({"country": wide["geo"], "year": wide["year"]})
    out["eurostat_industrial_mwh"] = comb(config.EUROSTAT_SECTOR_MAP["ind"]) * 1e3
    out["eurostat_other_mwh"] = comb(config.EUROSTAT_SECTOR_MAP["oth"]) * 1e3
    out["eurostat_transport_mwh"] = comb(config.EUROSTAT_SECTOR_MAP["tra"]) * 1e3
    out["eurostat_transformation_mwh"] = comb(config.EUROSTAT_SECTOR_MAP["tri"]) * 1e3
    out["eurostat_total_mwh"] = comb(config.EUROSTAT_SECTOR_MAP["tot"]) * 1e3
    out["eurostat_other_nsp_mwh"] = comb(["FC_OTH_NSP_E"]) * 1e3
    out["eurostat_final_mwh"] = (out["eurostat_industrial_mwh"]
                                 + out["eurostat_other_mwh"]
                                 + out["eurostat_transport_mwh"])
    return out.sort_values(["country", "year"]).reset_index(drop=True)


def completeness_by_year(table: pd.DataFrame) -> pd.DataFrame:
    """Полнота данных по годам: сколько стран имеют все три конечных сектора."""
    cols = ["eurostat_industrial_mwh", "eurostat_other_mwh", "eurostat_transport_mwh"]
    rows = []
    for year, grp in table.groupby("year"):
        have = grp[cols].notna().all(axis=1)
        eu = grp[grp["country"].isin(config.EU27)]
        rows.append({"year": int(year), "countries_total": len(grp),
                     "countries_complete": int(have.sum()),
                     "eu27_complete": int(eu[cols].notna().all(axis=1).sum()),
                     "eu27_present": int(eu["country"].nunique())})
    return pd.DataFrame(rows).sort_values("year")


def latest_complete_year(table: pd.DataFrame, minimum: int = 2019) -> int | None:
    """Последний год, в котором все 27 стран ЕС имеют полные конечные секторы."""
    comp = completeness_by_year(table)
    ok = comp[(comp["eu27_complete"] == 27) & (comp["eu27_present"] == 27)
              & (comp["year"] >= minimum)]
    return int(ok["year"].max()) if len(ok) else None



def wide_jrc(jrc: pd.DataFrame) -> pd.DataFrame:
    """Длинная таблица consumption_by_country_sector → широкая по секторам.

    На входе допустимы и длинный формат (energy_mwh по строкам секторов),
    и уже широкий (столбцы ``<sector>_mwh``).
    """
    if "energy_mwh" in jrc.columns:
        e = jrc[(jrc["year"] == config.BASE_YEAR) & (jrc["method"] == "jrc_2019")]
        w = e.pivot_table(index="country", columns="sector", values="energy_mwh",
                          aggfunc="sum")
        w.columns = [f"{c}_mwh" for c in w.columns]
        return w.reset_index()
    return jrc.copy()


def compare_with_jrc(eurostat: pd.DataFrame, jrc: pd.DataFrame,
                     year: int = config.BASE_YEAR) -> pd.DataFrame:
    """Сверка сумм JRC (по ячейкам) с Eurostat для года year.

    jrc: таблица consumption_by_country_sector.csv из build_dataset.
    """
    j = wide_jrc(jrc)
    j = j[j["country"].isin(config.EU27)]     # сверка — только по странам датасета
    e = eurostat[(eurostat["year"] == year) & eurostat["country"].isin(config.EU27)]
    m = j.merge(e, on="country", how="outer", suffixes=("", "_eu"))
    for sec, col_e in [("industrial", "eurostat_industrial_mwh"),
                       ("other", "eurostat_other_mwh"),
                       ("transport", "eurostat_transport_mwh"),
                       ("final", "eurostat_final_mwh"),
                       ("transformation", "eurostat_transformation_mwh"),
                       ("total", "eurostat_total_mwh")]:
        col_j = f"{sec}_mwh"
        m[f"diff_{sec}_mwh"] = m[col_j] - m[col_e]
        m[f"rel_diff_{sec}"] = m[f"diff_{sec}_mwh"] / m[col_e]
    return m.sort_values("country").reset_index(drop=True)


def scaling_factors(eurostat: pd.DataFrame, jrc: pd.DataFrame, year: int,
                    jrc_year: int = config.BASE_YEAR) -> pd.DataFrame:
    """alpha[c,s] = Eurostat[c,s,Y] / sum_JRC[c,s,2019] с контролем применимости."""
    j = wide_jrc(jrc)
    # коэффициенты нужны только для стран, входящих в основной датасет (ЕС-27):
    # для остальных территорий официальной статистики в задаче нет
    j = j[j["country"].isin(config.EU27)]
    e = eurostat[eurostat["year"] == year]
    m = j.merge(e, on="country", how="left")
    rows = []
    for sec in ("industrial", "other", "transport"):
        for _, r in m.iterrows():
            num = r[f"eurostat_{sec}_mwh"]
            den = r[f"{sec}_mwh"]
            status, alpha = "", float("nan")
            if pd.isna(num):
                status = "no_eurostat"
            elif pd.isna(den):
                status = "no_jrc"
            elif den == 0 and num == 0:
                status = "both_zero"
                alpha = 1.0
            elif den == 0:
                status = "jrc_zero_eurostat_nonzero"
            elif num == 0:
                status = "eurostat_zero"
                alpha = 0.0
            else:
                alpha = num / den
                status = "ok"
            rows.append({"country": r["country"], "sector": sec, "year": year,
                         "jrc_year": jrc_year, "jrc_mwh": den, "eurostat_mwh": num,
                         "alpha": alpha, "status": status})
    return pd.DataFrame(rows)


def run_eurostat(log=print) -> dict:
    """Сверка 2019 и подготовка коэффициентов актуализации."""
    table = sectors_table()
    comp = completeness_by_year(table)
    year = latest_complete_year(table)
    comp.to_csv(config.PROCESSED_DIR / "eurostat_completeness_by_year.csv", index=False)

    jrc_path = config.PROCESSED_DIR / "consumption_by_country_sector.csv"
    cmp_df = None
    fac_df = None
    if jrc_path.exists():
        jrc = pd.read_csv(jrc_path)
        cmp_df = compare_with_jrc(table, jrc, config.BASE_YEAR)
        cmp_df.to_csv(config.PROCESSED_DIR / "eurostat_vs_jrc_2019.csv", index=False)
        if year:
            fac_df = scaling_factors(table, jrc, year)
            fac_df.to_csv(config.PROCESSED_DIR / "scaling_factors.csv", index=False)
    log(f"  годы в выгрузке: {table['year'].min()}–{table['year'].max()}, "
        f"последний полный общий год: {year}")
    return {"latest_complete_year": year, "table": table, "compare": cmp_df,
            "factors": fac_df}
