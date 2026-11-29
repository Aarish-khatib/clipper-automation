"""Recurring scheduler for the clipper pipeline (pure Python, no admin rights).

Two supported modes:

**Built-in loop (recommended)** — start ``start_clipper.bat`` once (or let the
Windows task created by ``register_task.ps1`` do it at logon).  The process stays
resident, sleeps between runs, and runs the pipeline at every ``schedule.run_times``
plus once at startup if today's target has not been met yet.

**One-shot** — ``python -m cg.scheduler --once`` runs a single cycle; point
Windows Task Scheduler at it if you prefer that.

Failure policy: one crash never kills the loop; the run is logged, jobs that were
mid-flight are recovered by ``pipeline.run_daily`` on the next cycle.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

from . import db, logs, paths, pipeline, settings

log = logs.get_logger("scheduler")

__all__ = ["next_run_at", "run_once", "loop", "status"]

LOCK_NAME = "scheduler.lock"


# --------------------------------------------------------------------------- #
# schedule maths                                                               #
# --------------------------------------------------------------------------- #
def _parse_hhmm(value: str) -> tuple[int, int]:
    hh, _, mm = value.partition(":")
    return int(hh), int(mm)


def next_run_at(times: list[str], now: datetime | None = None) -> datetime:
    """Next wall-clock run time strictly after ``now`` (timezone-aware)."""
    tz = settings.tzinfo()
    now = now or datetime.now(tz)
    candidates: list[datetime] = []
    for value in times or ["09:00"]:
        hh, mm = _parse_hhmm(value)
        for day_offset in (0, 1):
            d = (now + timedelta(days=day_offset)).replace(hour=hh, minute=mm, second=0,
                                                           microsecond=0, tzinfo=tz)
            if d > now:
                candidates.append(d)
    if not candidates:
        hh, mm = _parse_hhmm((times or ["09:00"])[0])
        return (now + timedelta(days=1)).replace(hour=hh, minute=mm, second=0, microsecond=0)
    return min(candidates)


# --------------------------------------------------------------------------- #
# one cycle                                                                    #
# --------------------------------------------------------------------------- #
def run_once(discover_first: bool = True) -> dict[str, Any]:
    started = datetime.now(settings.tzinfo())
    db.set_kv("scheduler_last_start", started.isoformat())
    try:
        summary = pipeline.run_daily(discover_first=discover_first)
        ok = True
    except Exception as exc:                                        # noqa: BLE001
        ok = False
        summary = {"error": str(exc), "traceback": traceback.format_exc()[-3000:]}
        log.exception("scheduler: run crashed: %s", exc)
        db.set_kv("last_error", str(exc)[:500])
    finished = datetime.now(settings.tzinfo())
    payload = {"started": started.isoformat(), "finished": finished.isoformat(), "ok": ok,
               "summary": summary}
    (paths.dir(".keep/queue") / f"last-run.json").write_text(json.dumps(payload, indent=2,
                                                                 default=str), encoding="utf-8")
    # daily report is best-effort: never fail the run because a report failed
    try:
        from . import report

        report.write_daily(ok=ok)
    except Exception as exc:                                        # noqa: BLE001
        log.warning("scheduler: report failed: %s", exc)
    return payload


# --------------------------------------------------------------------------- #
# resident loop                                                                #
# --------------------------------------------------------------------------- #
def _lock_path() -> Path:
    return paths.data() / "database" / LOCK_NAME


def _acquire_lock() -> bool:
    """Refuse to start a second scheduler (two loops would double-run jobs)."""
    p = _lock_path()
    if p.exists():
        try:
            pid = int(p.read_text(encoding="utf-8").strip() or "0")
        except ValueError:
            pid = 0
        if pid and _pid_alive(pid):
            log.error("scheduler: another scheduler is already running (pid %d)", pid)
            return False
        log.warning("scheduler: removing stale lock (pid %d gone)", pid)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(str(__import__("os").getpid()), encoding="utf-8")
    return True


def _pid_alive(pid: int) -> bool:
    if sys.platform.startswith("win"):
        try:
            out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                                 capture_output=True, text=True, timeout=20)
            return str(pid) in (out.stdout or "")
        except (OSError, subprocess.SubprocessError):
            return False
    try:
        import os

        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _release_lock() -> None:
    try:
        _lock_path().unlink()
    except OSError:
        pass


def _run_guarded(run_fn: Callable[[], Any]) -> bool:
    """Run one cycle; return False if it raised.

    A crashed run must never terminate the resident loop — an unattended
    machine that stops scheduling at 02:00 looks exactly like "zero output
    today" and nobody notices for days.  ``run_once`` already catches most
    errors itself; this guard also covers the scheduling path and any
    reassigned ``run_once``.
    """
    try:
        run_fn()
        return True
    except Exception:                                              # noqa: BLE001
        log.exception("scheduler: run crashed — loop keeps running")
        return False


def loop(poll_seconds: int = 300, run_at_start: bool = True,
         run_fn: Callable[[], Any] | None = None) -> None:
    """Blocking loop: sleep until the next configured run time, then run.

    ``run_fn`` defaults to :func:`run_once`; tests inject a fake so the clock
    can be driven without waiting for real hours to pass.
    """
    run_fn = run_fn or run_once
    cfg = settings.load()
    log.info("scheduler: loop started, run times %s (%s)", cfg.schedule.run_times, cfg.timezone)
    if not _acquire_lock():
        return
    try:
        if run_at_start:
            _run_guarded(run_fn)
        while True:
            nxt = _sleep_until_next(cfg.schedule.run_times, poll_seconds)
            _run_guarded(run_fn)
            # Re-read the schedule only *between* runs: a mid-wait reload would
            # silently move the trigger out from under an imminent run time.
            cfg = settings.load()
            cfg_next = next_run_at(cfg.schedule.run_times)
            if cfg_next > nxt:
                nxt = cfg_next
    except KeyboardInterrupt:
        log.info("scheduler: stopped by user")
    finally:
        _release_lock()


def _sleep_until_next(times: list[str], poll_seconds: int = 300) -> datetime:
    """Block (in bounded steps) until the next run time has passed; return it.

    The remaining time is recomputed on every step.  Computing it once and
    looping on the stale value never terminates: once wall-clock passes ``nxt``
    the stale ``remaining`` stays positive while ``max(5, ...)`` caps the sleep
    at 5 s, so the loop spins forever and the pipeline never runs again.
    """
    tz = settings.tzinfo()
    nxt = next_run_at(times)
    while True:
        remaining = (nxt - datetime.now(tz)).total_seconds()
        if remaining <= 0:
            return nxt
        time.sleep(min(poll_seconds, max(5.0, remaining)))


def status() -> dict[str, Any]:
    cfg = settings.load()
    return {
        "run_times": cfg.schedule.run_times,
        "timezone": cfg.timezone,
        "next_run": next_run_at(cfg.schedule.run_times).isoformat(),
        "last_start": db.get_kv("scheduler_last_start"),
        "paused": pipeline.is_paused(),
        "lock_present": _lock_path().exists(),
    }


# --------------------------------------------------------------------------- #
# self check                                                                   #
# --------------------------------------------------------------------------- #
def _selftest() -> None:  # pragma: no cover
    from datetime import timezone

    tz = timezone(timedelta(hours=5, minutes=30))
    now = datetime(2026, 10, 24, 8, 0, tzinfo=tz)
    assert next_run_at(["09:00", "21:00"], now).hour == 9
    now = datetime(2026, 10, 24, 9, 0, tzinfo=tz)          # exactly on time -> next slot
    assert next_run_at(["09:00", "21:00"], now).hour == 21
    now = datetime(2026, 10, 24, 22, 0, tzinfo=tz)         # after both -> tomorrow 09:00
    nxt = next_run_at(["09:00", "21:00"], now)
    assert nxt.day == 25 and nxt.hour == 9
    now = datetime(2026, 10, 24, 20, 59, tzinfo=tz)
    assert next_run_at(["21:00"], now).hour == 21
    print("scheduler selftest OK")


if __name__ == "__main__":  # pragma: no cover
    import argparse

    ap = argparse.ArgumentParser(description="clippergod scheduler")
    ap.add_argument("--once", action="store_true", help="run one cycle and exit")
    ap.add_argument("--no-discover", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
    elif a.status:
        print(json.dumps(status(), indent=2))
    elif a.once:
        logs.setup_console()
        print(json.dumps(run_once(discover_first=not a.no_discover), indent=2, default=str))
    else:
        logs.setup_console()
        loop()
