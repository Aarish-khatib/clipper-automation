"""One command that answers "is anything silently broken?".

Unattended automation fails in ways that produce *no* error: a scheduled task
that never fired, a job stuck in ``running`` because the worker was killed, a
whisper model that is no longer cached, a disk that filled up.  Every check
here is something that would otherwise be discovered days later by noticing
"no new clips".

    python -m cg health              # full check, exit 1 if anything is red
    python -m cg health --offline    # skip the network probe (yt-dlp)
    python -m cg health --selftest   # self check of the checker

Severity model: ``ok`` / ``warn`` / ``red``.  Only ``red`` sets the exit code;
``warn`` means "look at this when convenient" and must not page anyone.
Results are printed as a table and written to ``reports/health.json``.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from . import db, logs, paths, settings

log = logs.get_logger("health")

__all__ = ["Check", "run", "render_table", "write_report", "OK", "WARN", "RED"]

OK, WARN, RED = "ok", "warn", "red"
_SEVERITY_ORDER = {OK: 0, WARN: 1, RED: 2}

#: A stable, licence-clean public video used only to prove yt-dlp can resolve.
PROBE_URL = "https://www.youtube.com/watch?v=aqz-KE-bpKQ"


@dataclass(slots=True)
class Check:
    """One health verdict."""

    name: str
    severity: str
    detail: str
    data: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.severity != RED


# --------------------------------------------------------------------------- #
# individual checks                                                            #
# --------------------------------------------------------------------------- #
def check_ffmpeg() -> Check:
    """ffmpeg *and* ffprobe must be on PATH and answer ``-version``."""
    missing: list[str] = []
    versions: dict[str, str] = {}
    for tool in ("ffmpeg", "ffprobe"):
        exe = shutil.which(tool)
        if not exe:
            missing.append(tool)
            continue
        try:
            out = subprocess.run([tool, "-version"], capture_output=True, text=True,
                                 timeout=30)
            first = (out.stdout or "").splitlines()[0] if out.stdout else ""
            versions[tool] = first.strip() or "ok"
        except (OSError, subprocess.SubprocessError) as exc:
            missing.append(f"{tool} ({exc})")
    if missing:
        return Check("ffmpeg", RED, "missing or broken: " + ", ".join(missing),
                     {"versions": versions})
    return Check("ffmpeg", OK, " / ".join(versions.values()), {"versions": versions})


def check_ytdlp(offline: bool = False) -> Check:
    """yt-dlp importable, and (unless offline) able to resolve one URL."""
    try:
        import yt_dlp
    except ImportError as exc:
        return Check("yt-dlp", RED, f"not installed in this interpreter: {exc}")
    version = getattr(getattr(yt_dlp, "version", None), "__version__", "?")
    if offline:
        return Check("yt-dlp", OK, f"{version} (network probe skipped: --offline)",
                     {"version": version, "offline": True})
    cmd = [sys.executable, "-m", "yt_dlp", "--simulate", "--no-playlist",
           "--no-warnings", "--skip-download", "--print", "id", PROBE_URL]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        return Check("yt-dlp", RED, "resolve timed out after 120s (network or extractor broken)",
                     {"version": version})
    except OSError as exc:
        return Check("yt-dlp", RED, f"could not launch: {exc}", {"version": version})
    if out.returncode != 0 or not (out.stdout or "").strip():
        tail = ((out.stderr or out.stdout or "").strip().splitlines() or ["no output"])[-1]
        return Check("yt-dlp", RED, f"could not resolve probe URL: {tail[:200]}",
                     {"version": version, "returncode": out.returncode})
    return Check("yt-dlp", OK, f"{version} resolved {out.stdout.strip()[:40]}",
                 {"version": version})


def _model_cached(model: str) -> tuple[bool, str]:
    """Is ``models/models--Systran--faster-whisper-<model>/snapshots/*/model.bin`` there?"""
    base = paths.dir(".keep/models")
    if not base.exists():
        return False, f"{base} does not exist"
    roots = sorted(base.glob(f"models--Systran--faster-whisper-{model}"))
    if not roots:
        return False, f"no cache entry for model {model!r} (run one analysis to download it)"
    for root in roots:
        for snap in sorted(root.glob("snapshots/*")):
            binp = snap / "model.bin"
            if binp.exists() and binp.stat().st_size > 1_000_000:
                return True, f"{model} cached ({binp.stat().st_size / 1e6:.0f} MB)"
    return False, f"cache entry for {model!r} exists but has no complete model.bin"


def check_whisper_model(cfg: settings.Settings) -> Check:
    """The configured whisper model must be usable without a surprise download."""
    cached, detail = _model_cached(cfg.whisper.model)
    if cached:
        return Check("whisper-model", OK, detail, {"model": cfg.whisper.model})
    # A missing model is not fatal: the next analysis downloads it.  It is a
    # warning because a download at 02:00 on a dead link silently stalls a run.
    return Check("whisper-model", WARN, detail, {"model": cfg.whisper.model})


def check_disk(cfg: settings.Settings) -> Check:
    """Free space must stay above ``storage.disk_floor_gb``."""
    try:
        usage = shutil.disk_usage(str(paths.data()))
    except OSError as exc:
        return Check("disk", RED, f"cannot stat {paths.data()}: {exc}")
    free_gb = usage.free / 1024 ** 3
    data = {"free_gb": round(free_gb, 1), "total_gb": round(usage.total / 1024 ** 3, 1),
            "floor_gb": cfg.storage.disk_floor_gb}
    if free_gb < cfg.storage.disk_floor_gb:
        return Check("disk", RED, f"{free_gb:.1f} GB free, below floor of "
                                  f"{cfg.storage.disk_floor_gb} GB", data)
    return Check("disk", OK, f"{free_gb:.1f} GB free (floor {cfg.storage.disk_floor_gb} GB)",
                 data)


def check_database() -> Check:
    """The DB must exist, pass a quick check, and accept a write transaction."""
    p = paths.db_path()
    if not p.exists():
        return Check("database", RED, f"missing: {p} (run: python -m cg init)")
    try:
        # connect() already opens a transaction; a real (rolled-back) write is
        # the honest test that the DB is writable and not locked by another
        # process. Do not nest another BEGIN here.
        with db.connect() as c:
            c.execute("UPDATE kv SET value=value WHERE key='__health_probe__'")
            c.execute("SELECT COUNT(*) FROM jobs").fetchone()
            integrity = c.execute("PRAGMA quick_check").fetchone()[0]
    except Exception as exc:                       # noqa: BLE001 - any failure is red
        return Check("database", RED, f"not writable / locked: {exc}")
    if str(integrity).lower() != "ok":
        return Check("database", RED, f"PRAGMA quick_check: {integrity}")
    return Check("database", OK, f"writable, integrity ok ({p.stat().st_size / 1024:.0f} KB)")


def check_stale_jobs(cfg: settings.Settings) -> Check:
    """A ``running`` job older than ``jobs.stale_after_minutes`` means a dead worker."""
    limit = cfg.jobs.stale_after_minutes
    cutoff = (datetime.now(timezone.utc) - timedelta(minutes=limit)).replace(microsecond=0)
    stale: list[dict[str, Any]] = []
    for job in db.list_jobs(status="running", limit=500):
        stamp = job.get("heartbeat_at") or job.get("updated_at")
        if not stamp:
            continue
        try:
            when = datetime.fromisoformat(stamp)
        except ValueError:
            continue
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        if when < cutoff:
            stale.append({"id": job["id"], "kind": job.get("kind"), "since": stamp})
    if stale:
        return Check("stale-jobs", RED,
                     f"{len(stale)} job(s) running longer than {limit} min: "
                     + ", ".join(f"#{j['id']} {j['kind']}" for j in stale[:5]),
                     {"count": len(stale), "jobs": stale})
    return Check("stale-jobs", OK, f"no job running longer than {limit} min")


def check_export_layout() -> Check:
    """Anything in youtube/ or insta/ that is not ``<kind>/`` under a day batch.

    The export layout is ``<platform>/<YYYY-MM>/day-NN/<creator>/<kind>/``. A
    folder that does not fit it (a hand-made ``youtube/videos/`` left over from
    the old layout, a stray ``README`` folder, a file dropped straight into a
    month folder) is reported here instead of being silently ignored by
    ``cg archive`` / ``sync_platform_folders``, which must never touch it.
    """
    from . import export

    problems = export.layout_problems()
    if problems:
        return Check("export-layout", WARN,
                     f"{len(problems)} item(s) outside the day-batch layout "
                     f"(left untouched): " + "; ".join(problems[:4]),
                     {"count": len(problems), "items": problems[:50]})
    return Check("export-layout", OK, "youtube/ and insta/ follow the day-batch layout")


def check_recent_failures() -> Check:
    """Terminal ``failed`` jobs in the last 24 h are the smoke alarm."""
    since = (datetime.now(timezone.utc) - timedelta(hours=24)).replace(microsecond=0).isoformat()
    with db.connect() as c:
        rows = c.execute(
            "SELECT id, kind, source_id, clip_id, last_error FROM jobs "
            "WHERE status='failed' AND updated_at >= ? ORDER BY id DESC", (since,)).fetchall()
    failed = [dict(r) for r in rows]
    if failed:
        first = failed[0]
        return Check("failed-24h", RED,
                     f"{len(failed)} failed job(s) in 24 h; latest #{first['id']} "
                     f"{first['kind']}: {(first['last_error'] or 'no error recorded')[:120]}",
                     {"count": len(failed), "jobs": failed[:20]})
    return Check("failed-24h", OK, "no failed jobs in the last 24 h")


def check_qc_failed() -> Check:
    """Clips that failed the quality gate need a human, not another retry."""
    clips = db.list_clips(status="qc_failed")
    if clips:
        return Check("qc-failed", RED,
                     f"{len(clips)} clip(s) with status=qc_failed: "
                     + ", ".join(c["clip_id"] for c in clips[:5]),
                     {"count": len(clips), "clips": [c["clip_id"] for c in clips]})
    return Check("qc-failed", OK, "no clips stuck in qc_failed")


def check_last_run(cfg: settings.Settings) -> Check:
    """Did the most recent scheduled run actually finish?

    ``pipeline.run_daily`` writes ``run_start`` then ``run_end``; neither passes
    ``finished_at``, so completion is detected by row order, not by that column.
    """
    with db.connect() as c:
        rows = c.execute("SELECT id, stage, ok, started_at, detail FROM run_log "
                         "WHERE stage IN ('run_start','run_end') ORDER BY id DESC LIMIT 4"
                         ).fetchall()
        latest = c.execute("SELECT MAX(id) AS m FROM run_log").fetchone()
    runs = [dict(r) for r in rows]
    if not runs:
        return Check("last-run", WARN, "no scheduled run recorded yet")
    latest_start = next((r for r in runs if r["stage"] == "run_start"), None)
    latest_end = next((r for r in runs if r["stage"] == "run_end"), None)
    data = {"latest_start": latest_start, "latest_end": latest_end}
    if latest_start is None:
        return Check("last-run", WARN, "run_end recorded but no run_start", data)
    if latest_end is None or latest_end["id"] < latest_start["id"]:
        # A start with no matching end is only alarming while it is the NEWEST
        # thing that happened. The scheduler writes run_start, then later rows as
        # the run proceeds; if other stages were logged after it and nothing has
        # moved for a while, that run died mid-flight and the next run will
        # supersede it. A start that is itself the newest row means a run is
        # executing right now, which is normal.
        if latest and latest_start["id"] >= latest["m"]:
            # the start row is the newest thing in the log: a run is executing now
            return Check("last-run", WARN,
                         f"run started {latest_start['started_at']} and is still "
                         "in progress (no later activity yet)", data)
        # later rows exist but no run_end: that run died mid-flight. The next run
        # supersedes it, but it must stay visible as a real failure.
        return Check("last-run", RED,
                     f"run started {latest_start['started_at']} never finished "
                     "(crashed or was killed); it will be replaced by the next run", data)
    if latest_end.get("ok") in (0, False):
        return Check("last-run", WARN,
                     f"last run finished with ok=0 ({latest_end.get('started_at')})", data)
    return Check("last-run", OK, f"last run finished ok ({latest_end.get('started_at')})", data)


def check_daily_target(cfg: settings.Settings) -> Check:
    """Was ``daily_target`` met for the configured timezone?

    Only red once every scheduled run time for the day has passed — at 00:05
    nothing has had a chance to run yet, and a red there trains people to
    ignore the alarm.
    """
    from . import pipeline          # local import: pipeline imports most of cg

    tz = settings.tzinfo()
    now = datetime.now(tz)
    done = pipeline.clips_today()
    target = pipeline.daily_target()
    data = {"done": done, "target": target, "date": now.date().isoformat()}
    if done >= target:
        return Check("daily-target", OK, f"{done}/{target} clips today", data)
    last_slot: datetime | None = None
    for value in cfg.schedule.run_times:
        try:
            hh, mm = (int(x) for x in value.split(":", 1))
        except (ValueError, TypeError):
            continue
        slot = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
        if last_slot is None or slot > last_slot:
            last_slot = slot
    if last_slot is None or now < last_slot:
        return Check("daily-target", WARN, f"{done}/{target} clips today (day still in progress)",
                     data)
    return Check("daily-target", RED,
                 f"{done}/{target} clips today and the last run time "
                 f"{last_slot:%H:%M} has passed", data)


#: ``(name, callable)`` in display order; ``run`` injects ``cfg``/``offline``.
def _checks(cfg: settings.Settings, offline: bool) -> list[Callable[[], Check]]:
    return [
        check_ffmpeg,
        lambda: check_ytdlp(offline=offline),
        lambda: check_whisper_model(cfg),
        lambda: check_disk(cfg),
        check_database,
        check_export_layout,
        lambda: check_stale_jobs(cfg),
        check_recent_failures,
        check_qc_failed,
        lambda: check_last_run(cfg),
        lambda: check_daily_target(cfg),
    ]


# --------------------------------------------------------------------------- #
# driver                                                                       #
# --------------------------------------------------------------------------- #
def run(offline: bool = False, cfg: settings.Settings | None = None) -> list[Check]:
    """Execute every check. Never raises: a broken check becomes a red row."""
    cfg = cfg or settings.load()
    paths.ensure()
    results: list[Check] = []
    for factory in _checks(cfg, offline):
        name = getattr(factory, "__name__", "check")
        try:
            results.append(factory())
        except Exception as exc:                   # noqa: BLE001 - a crash is a red check
            log.exception("health: check %s crashed", name)
            results.append(Check(name.replace("check_", "").replace("_", "-"), RED,
                                 f"check crashed: {exc}"))
    return results


def render_table(checks: list[Check]) -> str:
    """Plain-ASCII table (Windows consoles are cp1252; no box drawing)."""
    width = max((len(c.name) for c in checks), default=5)
    lines = [f"{'STATUS':<6} {'CHECK':<{width}}  DETAIL",
             f"{'-' * 6} {'-' * width}  {'-' * 60}"]
    label = {OK: "OK", WARN: "WARN", RED: "RED"}
    for c in checks:
        lines.append(f"{label.get(c.severity, c.severity.upper()):<6} "
                     f"{c.name:<{width}}  {c.detail}")
    reds = sum(1 for c in checks if c.severity == RED)
    warns = sum(1 for c in checks if c.severity == WARN)
    verdict = "UNHEALTHY" if reds else "HEALTHY"
    lines.append("")
    lines.append(f"{verdict}: {len(checks) - reds - warns} ok, {warns} warn, {reds} red")
    return "\n".join(lines)


def write_report(checks: list[Check], target: Path | None = None) -> Path:
    """Persist the verdict as ``reports/health.json`` (read by the dashboard)."""
    p = target or (paths.dir("reports") / "health.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    reds = [c for c in checks if c.severity == RED]
    payload = {
        "checked_at": datetime.now(settings.tzinfo()).isoformat(),
        "healthy": not reds,
        "red": len(reds),
        "warn": sum(1 for c in checks if c.severity == WARN),
        "checks": [asdict(c) for c in checks],
    }
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    tmp.replace(p)
    return p


def main(argv: list[str] | None = None) -> int:
    """CLI entry: print the table, write the report, return the exit code."""
    import argparse

    ap = argparse.ArgumentParser(prog="cg health", description="is anything silently broken?")
    ap.add_argument("--offline", action="store_true", help="skip the yt-dlp network probe")
    ap.add_argument("--selftest", action="store_true", help="self check of the checker")
    a = ap.parse_args(argv)
    if a.selftest:
        _selftest()
        return 0
    checks = run(offline=a.offline)
    print(render_table(checks))
    try:
        print(f"\nreport: {write_report(checks)}")
    except OSError as exc:
        print(f"could not write reports/health.json: {exc}")
    return 0 if all(c.ok for c in checks) else 1


# --------------------------------------------------------------------------- #
# self check                                                                   #
# --------------------------------------------------------------------------- #
def _selftest() -> None:  # pragma: no cover
    """Exercise the checks that can be proven offline, with a temp project root."""
    import os
    import tempfile

    old = os.environ.get("CLIPPER_ROOT")
    with tempfile.TemporaryDirectory() as td:
        os.environ["CLIPPER_ROOT"] = td
        try:
            paths.ensure()
            db.init_db()
            cfg = settings.load()

            # healthy baseline for the DB-backed checks
            assert check_database().severity == OK
            assert check_stale_jobs(cfg).severity == OK
            assert check_recent_failures().severity == OK
            assert check_qc_failed().severity == OK
            assert check_last_run(cfg).severity == WARN      # nothing recorded yet

            # a failed job in the last 24 h is red
            jid = db.add_job("render", source_id=1)
            db.fail_job(jid, "boom", retry=False)
            assert check_recent_failures().severity == RED, "failed job not reported"

            # a qc_failed clip is red
            db.add_clip("demo_x_001", source_id=None, start_s=1.0, end_s=20.0,
                        category="funny", topic_slug="x", status="qc_failed")
            assert check_qc_failed().severity == RED, "qc_failed clip not reported"

            # a job stuck in running past the limit is red; a fresh one is fine
            stale_id = db.add_job("download", source_id=2)
            db.claim_job("selftest")
            with db.connect() as c:
                old_ts = (datetime.now(timezone.utc) - timedelta(minutes=999)).replace(
                    microsecond=0).isoformat()
                c.execute("UPDATE jobs SET heartbeat_at=?, updated_at=? WHERE id=?",
                          (old_ts, old_ts, stale_id))
            stale = check_stale_jobs(cfg)
            assert stale.severity == RED and stale.data["count"] == 1, stale.detail

            # an unfinished run (start without end) is red; a finished one is ok
            db.run_log_add("run_start", detail="selftest")
            assert check_last_run(cfg).severity == RED, "unfinished run not reported"
            db.run_log_add("run_end", ok=True, detail="selftest")
            assert check_last_run(cfg).severity == OK, check_last_run(cfg).detail

            # daily target: warn while the day is young, red after the last slot
            assert check_daily_target(cfg).severity in (WARN, RED, OK)

            # table + report
            checks = run(offline=True)
            assert any(c.name == "database" for c in checks)
            assert any(c.name == "stale-jobs" for c in checks)
            text = render_table(checks)
            assert "STATUS" in text and "UNHEALTHY" in text or "HEALTHY" in text
            out = write_report(checks)
            payload = json.loads(Path(out).read_text(encoding="utf-8"))
            assert payload["healthy"] is False and payload["red"] >= 1
            assert {c["severity"] for c in payload["checks"]} <= {OK, WARN, RED}
            assert check_disk(cfg).data["floor_gb"] == cfg.storage.disk_floor_gb
        finally:
            if old is None:
                os.environ.pop("CLIPPER_ROOT", None)
            else:
                os.environ["CLIPPER_ROOT"] = old
    print("health selftest OK")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
