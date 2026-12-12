"""Стадия 0: загрузка источников (идемпотентная, с проверкой целостности).

Пишет Data/powerplants/raw/download_log.json — журнал загрузок:
source_id, url, local_path, bytes, sha256, retrieved_at, status, error.
"""

from __future__ import annotations

import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from .config import load_config, pdir
from .sources import MODELBLOCKS_FILES, SOURCES, SOURCES_BY_ID
from .utils import get_logger, human_bytes, read_json, sha256_file, write_json

log = get_logger("download")

CURL = shutil.which("curl") or "curl"


def _curl(url: str, dest: Path, cfg: dict) -> tuple[bool, str]:
    """Скачивание через curl: докачка, таймауты, ретраи."""
    net = cfg["network"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        CURL, "-L", "--fail", "--silent", "--show-error",
        "--connect-timeout", "30",
        "--max-time", str(net.get("max_time_s", 7200)),
        "--retry", str(net["retries"]), "--retry-delay", str(net["backoff_s"]),
        "--retry-all-errors", "-C", "-",
        "-A", net["user_agent"],
        "-o", str(dest),
        "-w", "%{http_code} %{size_download}",
        url,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = (proc.stdout or "").strip()
    err = (proc.stderr or "").strip()
    if proc.returncode != 0:
        return False, f"curl exit {proc.returncode}: {err[:300]} ({out})"
    return True, out


def _remote_size(url: str, cfg: dict) -> int | None:
    """Content-Length удалённого файла (None, если не сообщается)."""
    cmd = [CURL, "-sIL", "--max-time", "60", "-A", cfg["network"]["user_agent"], url]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    size = None
    for line in (proc.stdout or "").splitlines():
        if line.lower().startswith("content-length:"):
            try:
                size = int(line.split(":", 1)[1].strip())
            except ValueError:
                pass
    return size


def _download_one(url: str, dest: Path, cfg: dict, force: bool = False) -> dict:
    if force and dest.exists():
        dest.unlink()
    if dest.exists() and dest.stat().st_size > 0:
        expected = _remote_size(url, cfg)
        actual = dest.stat().st_size
        if expected is None or expected == actual:
            return {
                "status": "cached",
                "bytes": actual,
                "sha256": sha256_file(dest),
                "retrieved_at": None,
            }
        log.warning("  %s: размер %d != %d (удалённый) — перекачиваю",
                    dest.name, actual, expected)
        dest.unlink()

    ok, info = _curl(url, dest, cfg)
    if not ok or not dest.exists() or dest.stat().st_size == 0:
        return {"status": "failed", "bytes": 0, "sha256": None, "error": info}
    return {
        "status": "downloaded",
        "bytes": dest.stat().st_size,
        "sha256": sha256_file(dest),
        "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "curl": info,
    }


def download_all(force: bool = False, only: list[str] | None = None) -> dict:
    cfg = load_config()
    raw = pdir("raw", cfg)
    log_path = raw / "download_log.json"
    state = read_json(log_path, default={}) or {}

    for src in SOURCES:
        sid = src["source_id"]
        if only and sid not in only:
            continue
        subdir = src.get("subdir", "")
        if sid.startswith("modelblocks"):
            for fname in MODELBLOCKS_FILES:
                url = src["source_url"].format(file=fname)
                dest = raw / subdir / fname
                entry = _download_one(url, dest, cfg, force=force)
                state[f"{sid}:{fname}"] = {
                    "source_id": sid,
                    "file": fname,
                    "url": url,
                    "local_path": str(dest.relative_to(raw.parent.parent)),
                    **entry,
                }
                log.info("[%s/%s] %s %s", sid, fname, entry["status"], human_bytes(entry.get("bytes", 0)))
            continue

        dest = raw / subdir / src["filename"]
        entry = _download_one(src["source_url"], dest, cfg, force=force)
        state[sid] = {
            "source_id": sid,
            "url": src["source_url"],
            "local_path": str(dest.relative_to(raw.parent.parent)),
            **entry,
        }
        log.info("[%s] %s %s", sid, entry["status"], human_bytes(entry.get("bytes", 0)))
        write_json(state, log_path)  # сохраняем прогресс после каждого файла

    write_json(state, log_path)
    ok = sum(1 for v in state.values() if v["status"] in {"downloaded", "cached"})
    bad = [k for k, v in state.items() if v["status"] == "failed"]
    log.info("Готово: %d файлов на месте, ошибок: %d %s", ok, len(bad), bad or "")
    return state


def run_download(force: bool = False, only: list[str] | None = None) -> dict:
    state = download_all(force=force, only=only)
    bad = [k for k, v in state.items() if v["status"] == "failed"]
    return {"files": len(state), "failed": len(bad), "failed_ids": bad}
