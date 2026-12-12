"""Единая точка запуска конвейера.

Примеры:
    python -m powerplants.cli download
    python -m powerplants.cli inventory
    python -m powerplants.cli normalize
    python -m powerplants.cli match
    python -m powerplants.cli resolve
    python -m powerplants.cli validate
    python -m powerplants.cli export
    python -m powerplants.cli all
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback

STAGES = ["download", "inventory", "normalize", "match", "resolve", "supplement",
          "validate", "export", "report"]


def run(stage: str, **kw) -> dict:
    import importlib

    module = {
        "download": "powerplants.download",
        "inventory": "powerplants.inventory",
        "normalize": "powerplants.normalize",
        "match": "powerplants.match",
        "resolve": "powerplants.resolve",
        "supplement": "powerplants.supplement",
        "validate": "powerplants.validate",
        "export": "powerplants.export",
        "report": "powerplants.report",
    }[stage]
    mod = importlib.import_module(module)
    fn = getattr(mod, f"run_{stage}")
    t0 = time.time()
    res = fn(**kw)
    res = res or {}
    res["stage"] = stage
    res["duration_s"] = round(time.time() - t0, 1)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="powerplants", description=__doc__)
    ap.add_argument("stage", choices=STAGES + ["all"])
    ap.add_argument("--force", action="store_true", help="перекачать файлы")
    ap.add_argument("--only", nargs="*", default=None, help="только эти source_id")
    ap.add_argument("--countries", nargs="*", default=None)
    args = ap.parse_args(argv)

    results = {}
    stages = STAGES if args.stage == "all" else [args.stage]
    for stage in stages:
        kw = {}
        if stage == "download":
            kw = {"force": args.force, "only": args.only}
        if stage == "supplement":
            kw = {"countries": args.countries}
        print(f"\n=== {stage.upper()} ===", flush=True)
        try:
            results[stage] = run(stage, **kw)
        except Exception:
            traceback.print_exc()
            results[stage] = {"error": True}
            if stage in {"validate"}:
                return 2
    for stage, res in results.items():
        print(f"{stage:12s} {res}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
