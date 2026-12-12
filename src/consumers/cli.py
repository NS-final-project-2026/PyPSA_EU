"""Единый CLI конвейера потребителей электроэнергии ЕС.

Примеры:
    python -m consumers download
    python -m consumers inspect
    python -m consumers build
    python -m consumers rescale
    python -m consumers validate
    python -m consumers all
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback

STAGES = ["download", "inspect", "countries", "build", "unassigned", "eurostat",
          "rescale", "validate", "maps", "all"]


def run_stage(stage: str, args) -> dict:
    from . import (build_dataset, countries, download, eurostat, final_maps,
                   inspect_rasters, rescale, validate)

    t0 = time.time()
    if stage == "download":
        res = download.run_download(force=args.force)
    elif stage == "inspect":
        res = inspect_rasters.run_inspect()
    elif stage == "countries":
        res = countries.build_country_mask(force=args.force)
        countries.mask_summary()
    elif stage == "build":
        res = build_dataset.build(year=args.year, log=print)
    elif stage == "unassigned":
        res = build_dataset.rebuild_unassigned()
    elif stage == "eurostat":
        res = {k: v for k, v in eurostat.run_eurostat().items()
               if k in ("latest_complete_year",)}
    elif stage == "rescale":
        res = rescale.build_scaled(year=args.scaled_year)
    elif stage == "maps":
        res = {"maps": final_maps.build_maps(log=print)}
    else:  # validate
        res = validate.run_validate()
        res.pop("checks", None)
    res = dict(res or {})
    res["stage"] = stage
    res["duration_s"] = round(time.time() - t0, 1)
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="consumers", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=STAGES, nargs="?", default="all")
    ap.add_argument("--year", type=int, default=2019,
                    help="год базового датасета (только 2019)")
    ap.add_argument("--scaled-year", type=int, default=None,
                    help="год актуализации; по умолчанию последний полный год Eurostat")
    ap.add_argument("--force", action="store_true", help="перекачать/пересобрать")
    args = ap.parse_args(argv)

    stages = [s for s in STAGES if s != "all"] if args.stage == "all" else [args.stage]
    results = {}
    for stage in stages:
        print(f"\n=== {stage} ===")
        try:
            results[stage] = run_stage(stage, args)
        except Exception:
            traceback.print_exc()
            print(f"стадия {stage} завершилась ошибкой", file=sys.stderr)
            return 1
        print(f"--- {stage}: {results[stage].get('duration_s')} c")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
