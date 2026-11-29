"""Rotating, UTF-8 file logging for every part of the pipeline.

- ``logs/clipper.log``  — everything (INFO+), 5 files x 5 MB
- ``logs/errors.log``   — ERROR and above only
- console output is opt-in via :func:`setup_console` (used by the CLI).
"""
from __future__ import annotations

import logging
import re
import sys
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

from . import paths

__all__ = ["get_logger", "setup_console", "tail", "prune_old_logs"]

_FORMAT = "%(asctime)s %(levelname)-7s %(name)-18s %(message)s"
_DATEFMT = "%Y-%m-%d %H:%M:%S"
_configured = False


def _attach_file_handlers() -> None:
    global _configured
    if _configured:
        return
    logs_dir = paths.dir("logs")
    logs_dir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter(_FORMAT, _DATEFMT)

    main = RotatingFileHandler(
        logs_dir / "clipper.log", maxBytes=5 * 1024 * 1024, backupCount=5, encoding="utf-8"
    )
    main.setLevel(logging.INFO)
    main.setFormatter(fmt)

    err = RotatingFileHandler(
        logs_dir / "errors.log", maxBytes=5 * 1024 * 1024, backupCount=5, encoding="utf-8"
    )
    err.setLevel(logging.ERROR)
    err.setFormatter(fmt)

    root = logging.getLogger("cg")
    root.setLevel(logging.INFO)
    root.propagate = False
    root.addHandler(main)
    root.addHandler(err)
    _configured = True


def get_logger(name: str) -> logging.Logger:
    """Return ``cg.<name>`` with file handlers attached."""
    _attach_file_handlers()
    short = name.removeprefix("cg.")
    return logging.getLogger(f"cg.{short}")


def setup_console(level: int = logging.INFO) -> None:
    """Add a compact stdout handler (CLI/demo runs only).

    Console streams default to the legacy codepage (cp1252), where characters
    like ``→`` or ``₹`` raise ``UnicodeEncodeError`` *inside logging* — which
    Python swallows into a "--- Logging error ---" traceback on stderr.  The
    file handlers stay UTF-8 (the real record); the console gets a
    ``backslashreplace`` errors policy so a stray glyph is escaped, not lost.
    """
    root = logging.getLogger("cg")
    _attach_file_handlers()
    if any(getattr(h, "_cg_console", False) for h in root.handlers):
        return
    stream = sys.stdout
    if hasattr(stream, "reconfigure"):
        try:
            stream.reconfigure(errors="backslashreplace")
        except (ValueError, OSError):
            pass
    h = logging.StreamHandler(stream)
    h.setLevel(level)
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%H:%M:%S"))
    h._cg_console = True  # type: ignore[attr-defined]
    root.addHandler(h)


def tail(n: int = 120, path: Path | None = None) -> list[str]:
    """Last ``n`` lines of clipper.log (used by the dashboard / reports)."""
    p = path or (paths.dir("logs") / "clipper.log")
    if not p.exists():
        return []
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    return lines[-n:]


#: ``clipper.log.3`` / ``errors.log.1`` — the files RotatingFileHandler creates.
_ROTATED = re.compile(r"^(?P<base>.+)\.log\.(?P<n>\d+)$")


def prune_old_logs(keep_days: int | None = None, logs_dir: Path | None = None,
                   now: float | None = None) -> list[Path]:
    """Delete rotated log files older than ``retention.keep_logs_days``.

    Only files matching ``<name>.log.<N>`` are candidates, so the *active*
    ``clipper.log`` / ``errors.log`` can never be deleted even if it looks old
    (its mtime is rewritten on every write anyway).  Age is measured by mtime,
    not by the ``.N`` suffix, because rotation order and age are unrelated.

    Returns the paths removed.  ``keep_days <= 0`` disables the sweep.
    """
    if keep_days is None:
        from . import settings      # local import: settings imports nothing from logs

        keep_days = settings.load().retention.keep_logs_days
    if not keep_days or keep_days <= 0:
        return []
    folder = logs_dir or paths.dir("logs")
    if not folder.exists():
        return []
    cutoff = (now if now is not None else time.time()) - keep_days * 86400
    removed: list[Path] = []
    for f in sorted(folder.iterdir()):
        if not f.is_file() or not _ROTATED.match(f.name):
            continue
        try:
            mtime = f.stat().st_mtime
        except OSError:
            continue
        if mtime < cutoff:
            try:
                f.unlink()
                removed.append(f)
            except OSError:
                pass
    if removed:
        get_logger("logs").info("pruned %d rotated log file(s) older than %d days",
                                len(removed), keep_days)
    return removed
