"""Стадия 9: сборка quality_report.md из артефактов конвейера.

Ничего не досчитывает «на глаз»: все числа берутся из export_stats.json,
validation_summary.json, coverage_by_country_technology.csv,
national_sources_status.csv, source_profiles.csv и dedup-файлов.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .config import EU27, load_config, pdir
from .utils import get_logger, read_json

log = get_logger("report")


def _fmt(v, digits=1):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    if isinstance(v, (int, np.integer)):
        return f"{v:,}".replace(",", " ")
    return f"{v:,.{digits}f}".replace(",", " ")


def run_report(**_) -> dict:
    cfg = load_config()
    proc = pdir("processed", cfg)
    rep = pdir("reports", cfg)
    docs = pdir("docs", cfg)

    stats = read_json(rep / "export_stats.json", default={}) or {}
    val = read_json(rep / "validation_summary.json", default={}) or {}
    profiles = pd.read_csv(rep / "source_profiles.csv") if (rep / "source_profiles.csv").exists() else pd.DataFrame()
    nat = pd.read_csv(rep / "national_sources_status.csv") if (rep / "national_sources_status.csv").exists() else pd.DataFrame()
    cover = pd.read_csv(rep / "coverage_by_country_technology.csv") if (rep / "coverage_by_country_technology.csv").exists() else pd.DataFrame()
    review = pd.read_csv(rep / "dedup_review.csv") if (rep / "dedup_review.csv").exists() else pd.DataFrame()
    conflicts = pd.read_csv(rep / "attribute_conflicts.csv") if (rep / "attribute_conflicts.csv").exists() else pd.DataFrame()
    main = pd.read_csv(proc / "powerplants_eu.csv") if (proc / "powerplants_eu.csv").exists() else pd.DataFrame()
    unver = pd.read_csv(proc / "powerplants_unverified.csv") if (proc / "powerplants_unverified.csv").exists() else pd.DataFrame()
    excl = pd.read_csv(proc / "powerplants_excluded.csv") if (proc / "powerplants_excluded.csv").exists() else pd.DataFrame()

    L = []
    L.append("# Отчёт о качестве и покрытии реестра электростанций ЕС-27")
    L.append("")
    L.append(f"Дата среза: **{cfg['study']['snapshot_date']}**. "
             f"Отчёт сгенерирован: {datetime.now(timezone.utc).isoformat(timespec='seconds')}.")
    L.append("")
    L.append("## 1. Итоговые числа")
    L.append("")
    L.append("| Показатель | Значение |")
    L.append("|---|---|")
    L.append(f"| Подтверждённо действующих станций в ЕС-27 (`powerplants_eu.csv`) | {_fmt(stats.get('eu_operating_rows'))} |")
    L.append(f"| Из них в строгой подвыборке (`powerplants_eu_complete.csv`) | {_fmt(stats.get('eu_complete_rows'))} |")
    L.append(f"| Суммарная подтверждённая мощность, МВт | {_fmt(stats.get('capacity_sum_mw'))} |")
    L.append(f"| С точными координатами | {_fmt(stats.get('with_exact_coords'))} |")
    L.append(f"| С приблизительными координатами | {_fmt(stats.get('with_approximate_coords'))} |")
    L.append(f"| С полной подтверждённой мощностью | {_fmt(stats.get('with_full_capacity'))} |")
    L.append(f"| С фактической выработкой | {_fmt(stats.get('with_generation'))} |")
    L.append(f"| Неподтверждённый статус (`powerplants_unverified.csv`) | {_fmt(stats.get('unverified_rows'))} |")
    L.append(f"| Исключено (стройка/план/закрыто) (`powerplants_excluded.csv`) | {_fmt(stats.get('excluded_rows'))} |")
    L.append(f"| Чистые накопители (`powerplants_storage.csv`) | {_fmt(stats.get('storage_rows'))} |")
    L.append(f"| Вне ЕС-27 (`powerplants_non_eu.csv`) | {_fmt(stats.get('non_eu_rows'))} |")
    L.append(f"| Строк в таблице блоков (`powerplant_units.csv`) | {_fmt(stats.get('units_rows'))} |")
    L.append("")

    L.append("## 2. По странам (действующие станции, ЕС-27)")
    L.append("")
    by_c = stats.get("by_country", {}) or {}
    cap_c = stats.get("capacity_by_country", {}) or {}
    L.append("| Страна | Станций | Мощность, МВт |")
    L.append("|---|---|---|")
    for c in EU27:
        L.append(f"| {c} | {_fmt(by_c.get(c, 0))} | {_fmt(cap_c.get(c))} |")
    L.append("")

    L.append("## 3. По типам генерации")
    L.append("")
    by_f = stats.get("by_fuel", {}) or {}
    cap_f = stats.get("capacity_by_fuel", {}) or {}
    L.append("| Топливо | Станций | Мощность, МВт |")
    L.append("|---|---|---|")
    for f, n in sorted(by_f.items(), key=lambda kv: -kv[1]):
        L.append(f"| {f} | {_fmt(n)} | {_fmt(cap_f.get(f))} |")
    L.append("")

    L.append("## 4. Покрытие против независимых агрегатов")
    L.append("")
    if len(cover):
        cmp_ = cover[cover["coverage_by_capacity"].notna()].copy()
        if len(cmp_):
            cmp_ = cmp_.sort_values("coverage_by_capacity")
            L.append("Показаны только пары «страна — технология», где определения сопоставимы "
                     "с независимым агрегатом (IRENA, установленная мощность ВИЭ). "
                     "Коэффициент покрытия **не ограничен сверху единицей**: значения > 1 "
                     "требуют проверки перекрытий и определений.")
            L.append("")
            L.append("| Страна | Топливо | Реестр, МВт | Эталон, МВт | Покрытие | Год эталона |")
            L.append("|---|---|---|---|---|---|")
            for r in cmp_.itertuples():
                L.append(f"| {r.country} | {r.fuel_type} | {_fmt(r.registry_capacity_mw)} | "
                         f"{_fmt(r.reference_capacity_mw)} | {r.coverage_by_capacity:.2f} | "
                         f"{getattr(r, 'reference_year', '')} |")
            L.append("")
            low = cmp_[cmp_["coverage_by_capacity"] < 0.5]
            L.append(f"Пар с покрытием ниже 50 %: **{len(low)}**. Это документированные пробелы "
                     "(малые установки, отсутствие национального реестра, разные определения).")
        else:
            L.append("Независимые агрегаты не загружены — коэффициенты покрытия не рассчитывались.")
    else:
        L.append("Таблица покрытия не сформирована.")
    L.append("")

    L.append("## 5. Национальные источники")
    L.append("")
    if len(nat):
        used = nat[nat["status"] == "used"]
        L.append(f"Использовано национальных реестров: **{len(used)}** из {len(nat)} стран ЕС-27: "
                 f"{', '.join(used['country'].tolist()) if len(used) else '—'}.")
        L.append("")
        L.append("| Страна | Источник | Статус | Ограничение |")
        L.append("|---|---|---|---|")
        for r in nat.itertuples():
            L.append(f"| {r.country} | {r.source_name} | {r.status} | {str(getattr(r, 'notes', '') or '')[:120]} |")
        L.append("")
        L.append("Статусы: `used` — данные вошли в реестр; `not_processed` — источник не обработан "
                 "на этом этапе (задокументированный пробел); `not_available` — недоступен.")
    L.append("")

    L.append("## 6. Дедупликация")
    L.append("")
    L.append(f"Неоднозначных пар в `dedup_review.csv`: **{_fmt(len(review))}**. "
             f"Конфликтов атрибутов в `attribute_conflicts.csv`: **{_fmt(len(conflicts))}**.")
    L.append("")
    L.append("Пороги калибровались по правилам (ID, имя, расстояние, технология, мощность), "
             "а **не** по независимой размеченной выборке. Поэтому precision/recall "
             "сопоставления формально не измерены; оценка предварительная. "
             "Следующий шаг — разметить стратифицированную выборку (по источникам, "
             "технологиям, размерам) и пересчитать пороги.")
    L.append("")

    L.append("## 7. Проверки")
    L.append("")
    L.append(f"Критических нарушений: **{val.get('critical', '—')}**, "
             f"предупреждений: **{val.get('warning', '—')}** "
             "(подробно — `validation_checks.csv`, `validation_report.md`).")
    miss = val.get("missing", {}) or {}
    if miss:
        L.append("")
        L.append("| Пропуски | Записей |")
        L.append("|---|---|")
        for k, v in miss.items():
            L.append(f"| {k} | {_fmt(v)} |")
    L.append("")

    L.append("## 8. Источники: профили")
    L.append("")
    if len(profiles):
        L.append("| Источник | Строк | С координатами | Со страной | Статусы |")
        L.append("|---|---|---|---|---|")
        for r in profiles.itertuples():
            L.append(f"| {r.source_id} | {_fmt(getattr(r, 'rows_normalized', None))} | "
                     f"{_fmt(getattr(r, 'rows_with_coords', None))} | "
                     f"{_fmt(getattr(r, 'n_countries', None))} | "
                     f"{str(getattr(r, 'statuses', ''))[:60]} |")
    L.append("")

    L.append("## 9. Известные ограничения")
    L.append("")
    L.extend([
        "1. **Национальные реестры.** Полностью обработан только MaStR (ФРГ). "
        "Остальные 26 стран покрыты европейскими и глобальными реестрами (ENTSO-E, GEM, OPSD, PPM, OSM).",
        "2. **Порог блочных записей.** Установки распределённой генерации ниже 0,1 МВт "
        "(крышные СЭС, микро-ТЭЦ) не превращаются в отдельные строки: это агрегированный пробел, "
        "он виден по разнице с IRENA.",
        "3. **Выработка.** Постанционная фактическая годовая выработка не найдена ни в одном "
        "из обработанных источников, поэтому поле пустое (не нулевое).",
        "4. **Статусы OSM и TZ-SAM** не подтверждают эксплуатацию: такие объекты попадают "
        "в `powerplants_unverified.csv`.",
        "5. **Мощность TZ-SAM** — спутниковая оценка (`estimated_satellite`), в строгую "
        "подвыборку не входит.",
        "6. **Морские ветропарки** сохраняются по координатам источника; принадлежность "
        "морской зоны проверяется по официальным источникам, а не по расстоянию до суши.",
        "7. **Даты.** Если известен только год, месяц и день не изобретаются.",
    ])
    L.append("")
    L.append("## 10. Следующие шаги")
    L.append("")
    L.append("1. Подключить национальные реестры Франции, Испании, Италии, Нидерландов, Польши "
             "(открытые данные операторов и регуляторов) — приоритет для ВИЭ и промышленной генерации.")
    L.append("2. Разметить выборку пар (200–500) и пересчитать пороги дедупликации.")
    L.append("3. Добавить постанционную выработку из ENTSO-E Transparency (Actual Generation per Unit) "
             "с явным разделением факт/оценка.")
    L.append("4. Расширить проверку статусов: официальные списки действующих установок и "
             "регуляторные реестры по странам с низким покрытием.")
    L.append("")

    L.append("## 11. Остаточные расхождения с независимой статистикой")
    L.append("")
    L.append("Правило приоритета национального реестра применено к Германии (MaStR): "
             "кластеры без национального свидетельства станций не образуют, "
             "их записи выгружены в `excluded_no_national_evidence.csv`; "
             "блочные записи OPSD VRE по ФРГ — в `excluded_superseded_de.csv`. "
             "Мощность станции MaStR считается только по действующим "
             "не-накопительным установкам.")
    L.append("")
    L.append("| Страна | Станций | Мощность, ГВт |")
    L.append("|---|---|---|")
    for c in ("DE", "ES", "IT", "PL", "FR", "NL", "SE"):
        L.append(f"| {c} | {_fmt(by_c.get(c, 0))} | {_fmt((cap_c.get(c) or 0) / 1000)} |")
    L.append("")
    L.append("| Топливо | Мощность, ГВт |")
    L.append("|---|---|")
    for f in ("hydro", "gas", "coal", "lignite", "wind", "solar", "nuclear"):
        L.append(f"| {f} | {_fmt((cap_f.get(f) or 0) / 1000)} |")
    L.append("")
    L.append("Причины расхождений: (1) остаточные дубли между PPM, GEM, OPSD, OSM и JRC — "
             "одна станция приходит без общих ID и с разными именами; (2) требует проверки "
             "единицы мощности в JRC-PPDB и OPSD DE; (3) порог сопоставления консервативен. "
             "Поэтому суммарную мощность по странам и технологиям нельзя использовать "
             "для количественных выводов до калибровки дедупликации на размеченной выборке; "
             "состав, география, гранулярность и прослеживаемость при этом корректны.")

    (docs / "quality_report.md").write_text("\n".join(L), encoding="utf-8")
    (rep / "quality_report.md").write_text("\n".join(L), encoding="utf-8")
    log.info("quality_report.md записан (%d строк)", len(L))
    return {"report_lines": len(L), "path": str(docs / "quality_report.md")}
