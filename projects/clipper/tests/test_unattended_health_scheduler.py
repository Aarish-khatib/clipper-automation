"""Regression tests for the unattended-operation path (Core's scope).

These pin behaviour that was *broken* and is easy to break again silently:

* ``scheduler.loop`` must keep firing after a crashed run (it used to die).
* ``scheduler.loop`` must actually reach the next run time (the wait loop used
  to spin forever on a stale ``remaining`` and never run again).
* ``logs.prune_old_logs`` must never delete the active log.
* ``health.run`` must go red on stale jobs / failed jobs and write its report.

Time is faked: no test waits for wall-clock hours.
"""
from __future__ import annotations

import os
import sys
import time
from datetime import datetime as RealDT, timedelta, timezone
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "projects" / "clipper" / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from cg import db, health, logs, paths, scheduler, settings  # noqa: E402


@pytest.fixture()
def project_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A throwaway CLIPPER_ROOT; nothing touches the real projects/clipper."""
    monkeypatch.setenv("CLIPPER_ROOT", str(tmp_path))
    paths.ensure()
    db.init_db()
    return tmp_path


class FakeClock:
    """Advanceable clock: every ``sleep`` moves time forward instantly."""

    def __init__(self, start: RealDT) -> None:
        self.now_value = start
        self.sleeps = 0

    def install(self, monkeypatch: pytest.MonkeyPatch) -> "FakeClock":
        clock = self

        class FakeDT(RealDT):
            @classmethod
            def now(cls, tz=None):                     # noqa: ANN001, ANN206
                return clock.now_value.astimezone(tz) if tz is not None else clock.now_value

        def fake_sleep(seconds: float) -> None:
            clock.sleeps += 1
            if clock.sleeps > 500:
                raise SystemExit("guard: loop spun without reaching the run time")
            clock.now_value = clock.now_value + timedelta(seconds=seconds)

        monkeypatch.setattr(scheduler, "datetime", FakeDT)
        monkeypatch.setattr(scheduler.time, "sleep", fake_sleep)
        return self


class _Stop(BaseException):
    """Raised by a fake run_fn to end the infinite loop; NOT KeyboardInterrupt,
    which loop() swallows on purpose."""


def _fake_settings(run_times: list[str]):
    class _Schedule:
        pass

    class _Cfg:
        pass

    sched = _Schedule()
    sched.run_times = run_times
    cfg = _Cfg()
    cfg.schedule = sched
    cfg.timezone = "Asia/Kolkata"
    return cfg


def test_loop_fires_at_every_run_time(project_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The loop must reach 09:00 and 21:00 IST, not spin on the first wait."""
    tz = settings.tzinfo()
    clock = FakeClock(RealDT(2026, 10, 24, 8, 0, tzinfo=tz)).install(monkeypatch)
    monkeypatch.setattr(settings, "load", lambda *a, **k: _fake_settings(["09:00", "21:00"]))
    fired: list[str] = []

    def run_fn() -> None:
        fired.append(clock.now_value.strftime("%m-%d %H:%M"))
        if len(fired) >= 3:
            raise _Stop

    with pytest.raises(_Stop):
        scheduler.loop(poll_seconds=300, run_at_start=True, run_fn=run_fn)
    # boot run at 08:00, then both scheduled slots
    assert fired == ["10-24 08:00", "10-24 09:00", "10-24 21:00"], fired


def test_loop_survives_crashing_run(project_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A pipeline exception must not terminate the resident loop."""
    tz = settings.tzinfo()
    clock = FakeClock(RealDT(2026, 10, 24, 8, 0, tzinfo=tz)).install(monkeypatch)
    monkeypatch.setattr(settings, "load", lambda *a, **k: _fake_settings(["09:00"]))
    calls: list[int] = []

    def run_fn() -> None:
        calls.append(len(calls))
        if len(calls) == 1:
            raise RuntimeError("pipeline blew up")     # the boot run
        raise _Stop

    with pytest.raises(_Stop):
        scheduler.loop(poll_seconds=300, run_at_start=True, run_fn=run_fn)
    assert len(calls) == 2, "loop exited after the first crash instead of continuing"


def test_second_scheduler_is_refused(project_root: Path) -> None:
    """Two loops must not stack; the lock is exclusive while held."""
    assert scheduler._acquire_lock() is True
    try:
        # a live pid is required for the refusal path: use our own
        scheduler._lock_path().write_text(str(os.getpid()), encoding="utf-8")
        assert scheduler._acquire_lock() is False
    finally:
        scheduler._release_lock()
    assert not scheduler._lock_path().exists()


def test_stale_lock_is_reclaimed(project_root: Path) -> None:
    """A lock left by a killed process must not stop the next start."""
    scheduler._lock_path().parent.mkdir(parents=True, exist_ok=True)
    scheduler._lock_path().write_text("999999", encoding="utf-8")   # certainly dead
    assert scheduler._acquire_lock() is True
    assert scheduler._lock_path().read_text(encoding="utf-8").strip() == str(os.getpid())
    scheduler._release_lock()


def test_crashed_job_is_recoverable(project_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A job left ``running`` by a crash is re-queued once its heartbeat is stale."""
    job_id = db.add_job("render", source_id=1)
    claimed = db.claim_job("test")
    assert claimed is not None and claimed["status"] == "running"
    assert db.recover_stale_jobs(90) == 0, "a fresh job must not be reclaimed"

    old = (RealDT.now(timezone.utc) - timedelta(minutes=120)).replace(
        microsecond=0).isoformat()
    with db.connect() as c:
        c.execute("UPDATE jobs SET heartbeat_at=?, updated_at=? WHERE id=?", (old, old, job_id))
    assert db.recover_stale_jobs(90) == 1
    row = next(j for j in db.list_jobs() if j["id"] == job_id)
    assert row["status"] == "queued"


def test_prune_logs_never_deletes_active_log(project_root: Path) -> None:
    folder = paths.dir("logs")
    folder.mkdir(parents=True, exist_ok=True)

    def make(name: str, days_old: float) -> Path:
        p = folder / name
        p.write_text("x", encoding="utf-8")
        stamp = time.time() - days_old * 86400
        os.utime(p, (stamp, stamp))
        return p

    old_rotated = make("clipper.log.2", 45)
    fresh_rotated = make("clipper.log.1", 1)
    active = make("clipper.log", 90)                  # old mtime, still the ACTIVE file
    lookalike = make("clipper.log.bak", 90)           # not a rotation name

    removed = logs.prune_old_logs(keep_days=30)
    assert removed == [old_rotated]
    assert active.exists(), "active clipper.log was deleted"
    assert fresh_rotated.exists()
    assert lookalike.exists()
    assert logs.prune_old_logs(keep_days=0) == [], "keep_days=0 must disable the sweep"


def test_health_goes_red_on_stale_and_failed_jobs(project_root: Path) -> None:
    cfg = settings.load()
    assert health.check_stale_jobs(cfg).severity == health.OK
    assert health.check_recent_failures().severity == health.OK

    job_id = db.add_job("download", source_id=7)
    db.claim_job("test")
    old = (RealDT.now(timezone.utc) - timedelta(minutes=999)).replace(
        microsecond=0).isoformat()
    with db.connect() as c:
        c.execute("UPDATE jobs SET heartbeat_at=?, updated_at=? WHERE id=?", (old, old, job_id))
    stale = health.check_stale_jobs(cfg)
    assert stale.severity == health.RED and stale.data["count"] == 1

    bad = db.add_job("render", source_id=8)
    db.fail_job(bad, "boom", retry=False)
    assert health.check_recent_failures().severity == health.RED


def test_health_report_and_exit_code(project_root: Path) -> None:
    checks = health.run(offline=True)
    report = health.write_report(checks)
    assert report.name == "health.json"
    import json

    payload = json.loads(report.read_text(encoding="utf-8"))
    assert "healthy" in payload and "checks" in payload
    assert isinstance(payload["healthy"], bool)
    assert health.main(["--offline"]) in (0, 1)
