"""Актуализация датасета на последний полный год Eurostat (масштабирование JRC)."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from . import config, eurostat as eurostat_mod

USABLE = {"ok", "both_zero", "eurostat_zero"}
SECTORS = ("industrial", "other", "transport")


def scaled_name(year: int):
    return config.PROCESSED_DIR / f"consumers_eu_{year}_scaled.csv"


def build_scaled(year: int | None = None, log=print) -> dict:
    config.ensure_dirs()
    t0 = time.time()
    euro = eurostat_mod.run_eurostat(log=lambda *a, **k: None)
    table = euro["table"]
    year = year or euro["latest_complete_year"]
    if year is None:
        raise RuntimeError("Не найден общий год с полными данными Eurostat по всем 27 странам")

    jrc = pd.read_csv(config.PROCESSED_DIR / "consumption_by_country_sector.csv")
    fac = eurostat_mod.scaling_factors(table, jrc, year)
    fac.to_csv(config.PROCESSED_DIR / "scaling_factors.csv", index=False)

    usable = fac[fac["status"].isin(USABLE)]
    blocked = fac[~fac["status"].isin(USABLE)]
    alpha = {(r.country, r.sector): r.alpha for r in usable.itertuples()}
    blocked_keys = {(r.country, r.sector) for r in blocked.itertuples()}
    alpha_map = {sec: {c: v for (c, s), v in alpha.items() if s == sec}
                 for sec in SECTORS}
    blocked_countries = {c for (c, _s) in blocked_keys}
    log(f"  год актуализации {year}: коэффициентов {len(alpha)}, "
        f"неприменимых {len(blocked_keys)}")

    hours = config.hours_in_year(year)
    base = config.PROCESSED_DIR / f"consumers_eu_{config.BASE_YEAR}.csv"
    out = scaled_name(year)
    tmp = out.with_suffix(".csv.part")

    sums = {s: {} for s in SECTORS}
    counts = {"rows": 0, "rows_unavailable": 0}
    first = True
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        for chunk in pd.read_csv(base, chunksize=400_000):
            counts["rows"] += len(chunk)
            a_ind = chunk["country"].map(alpha_map["industrial"]).astype("float64")
            a_oth = chunk["country"].map(alpha_map["other"]).astype("float64")
            a_tra = chunk["country"].map(alpha_map["transport"]).astype("float64")
            bad = chunk["country"].isin(blocked_countries)

            ind = chunk["industrial_mwh"].to_numpy("float64") * a_ind.to_numpy("float64")
            oth = chunk["other_mwh"].to_numpy("float64") * a_oth.to_numpy("float64")
            tra = chunk["transport_mwh"].to_numpy("float64") * a_tra.to_numpy("float64")
            # сектор без коэффициента остаётся неизвестным, а не нулевым;
            # тогда и final неизвестен (нельзя сложить известное с неизвестным)
            ind = np.where(a_ind.isna().to_numpy(), np.nan, ind)
            oth = np.where(a_oth.isna().to_numpy(), np.nan, oth)
            tra = np.where(a_tra.isna().to_numpy(), np.nan, tra)
            final = ind + oth + tra

            df = pd.DataFrame({
                "cell_id": chunk["cell_id"],
                "row": chunk["row"], "col": chunk["col"], "country": chunk["country"],
                "latitude": chunk["latitude"], "longitude": chunk["longitude"],
                "x_m": chunk["x_m"], "y_m": chunk["y_m"],
                "year": np.int16(year),
                "spatial_reference_year": np.int16(config.BASE_YEAR),
                "industrial_mwh": ind, "other_mwh": oth, "transport_mwh": tra,
                "transformation_mwh": np.nan, "non_energy_mwh": np.nan,
                "atlas_total_mwh": np.nan,
                "final_demand_mwh": final,
                "industrial_mw": ind / hours, "other_mw": oth / hours,
                "transport_mw": tra / hours, "final_demand_mw": final / hours,
                "atlas_total_mw": np.nan,
                "data_status": np.where(bad, "scaling_unavailable", "scaled_ok"),
                "estimate_method": "eurostat_scaled_jrc",
                "alpha_industrial": a_ind.to_numpy("float64"),
                "alpha_other": a_oth.to_numpy("float64"),
                "alpha_transport": a_tra.to_numpy("float64"),
            })
            counts["rows_unavailable"] += int(bad.sum())
            df.to_csv(fh, header=first, index=False, float_format="%.12g")
            first = False
            for sec in SECTORS:
                g = df.groupby("country")[f"{sec}_mwh"].sum(min_count=1)
                for c, v in g.items():
                    prev = sums[sec].get(c, 0.0)
                    sums[sec][c] = float("nan") if (pd.isna(prev) or pd.isna(v)) \
                        else prev + float(v)
            del chunk

    tmp.replace(out)

    base_cells = (jrc[(jrc["method"] == "jrc_2019") & (jrc["sector"] == "industrial")]
                  .set_index("country")[["cells", "cells_with_positive_demand"]])
    rows = []
    for sec in SECTORS:
        for c, v in sums[sec].items():
            cells = int(base_cells.loc[c, "cells"]) if c in base_cells.index else None
            pos = (int(base_cells.loc[c, "cells_with_positive_demand"])
                   if c in base_cells.index else None)
            rows.append({"country": c, "year": year, "method": "eurostat_scaled_jrc",
                         "sector": sec, "cells": cells,
                         "cells_with_positive_demand": pos,
                         "energy_toe": v / config.TOE_TO_MWH,
                         "energy_mwh": v, "power_mw": v / hours,
                         "dataset_membership": "eu27"})
    for c in {r["country"] for r in rows}:
        parts = [sums[s].get(c, 0.0) for s in SECTORS]
        v = float("nan") if any(pd.isna(p) for p in parts) else float(sum(parts))
        cells = int(base_cells.loc[c, "cells"]) if c in base_cells.index else None
        pos = (int(base_cells.loc[c, "cells_with_positive_demand"])
               if c in base_cells.index else None)
        rows.append({"country": c, "year": year, "method": "eurostat_scaled_jrc",
                     "sector": "final", "cells": cells,
                     "cells_with_positive_demand": pos,
                     "energy_toe": v / config.TOE_TO_MWH,
                     "energy_mwh": v, "power_mw": v / hours,
                     "dataset_membership": "eu27"})
    cons = pd.read_csv(config.PROCESSED_DIR / "consumption_by_country_sector.csv")
    cons = cons[cons["method"] != "eurostat_scaled_jrc"]
    pd.concat([cons, pd.DataFrame(rows)], ignore_index=True).to_csv(
        config.PROCESSED_DIR / "consumption_by_country_sector.csv", index=False)

    # сверка с Eurostat
    e = table[table["year"] == year].set_index("country")
    chk = []
    for sec in (*SECTORS, "final"):
        col = f"eurostat_{sec}_mwh"
        for c in totals_countries(rows, sec):
            got = get_tot(rows, c, sec)
            want = float(e.loc[c, col])
            rel = (abs(got - want) / want if want else (0.0 if got == 0 else float("nan")))
            chk.append({"country": c, "sector": sec, "scaled_mwh": got,
                        "eurostat_mwh": want, "rel_error": rel,
                        "within_1e-8": bool(rel == rel and rel < 1e-8)})
    chk_df = pd.DataFrame(chk)
    chk_df.to_csv(config.PROCESSED_DIR / "scaled_vs_eurostat.csv", index=False)
    finite = chk_df["rel_error"].dropna()
    worst = float(finite.max()) if len(finite) else float("nan")
    n_unknown = int(chk_df["rel_error"].isna().sum())
    log(f"  файл: {out} ({counts['rows']:,} строк за {time.time()-t0:.0f} c); "
        f"макс. отн. отклонение от Eurostat {worst:.2e}; "
        f"неопределимых пар страна-сектор: {n_unknown}")
    return {"path": str(out), "year": year, "counts": counts,
            "max_rel_error": worst, "blocked": sorted(blocked_keys),
            "n_unknown": n_unknown}


def totals_countries(rows: list[dict], sector: str) -> list[str]:
    return sorted({r["country"] for r in rows if r["sector"] == sector})


def get_tot(rows: list[dict], country: str, sector: str) -> float:
    for r in rows:
        if r["country"] == country and r["sector"] == sector:
            return float(r["energy_mwh"])
    return float("nan")


def run_rescale(years: list[int] | None = None, log=print) -> dict:
    return build_scaled(log=log)
