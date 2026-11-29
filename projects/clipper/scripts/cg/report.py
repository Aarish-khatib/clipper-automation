"""Daily / weekly reports and the human-facing clip index.

Writes only into ``reports/``:

* ``reports/daily-YYYY-MM-DD.md`` — what happened yesterday/today: clips finished,
  sources reviewed, failures, storage, target progress and *why* any target was
  missed (shortfall reason comes from the pipeline summary in ``queue/``).
* ``reports/index.csv`` — the central clip index (clip id, creator, category,
  timestamps, source URL, both platform file/metadata paths, permission status).
* ``reports/weekly-YYYY-Www.md`` — 7-day rollup.
* ``reports/disk-YYYY-MM-DD.json`` — disk usage snapshot per folder.

The ``queue/index.csv`` written by :mod:`cg.export` is the queue-side view; this
module re-generates ``reports/index.csv`` from the database so both always agree.
"""
from __future__ import annotations

import csv
import json
import shutil
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from . import db, logs, paths, pipeline, settings

log = logs.get_logger("report")

__all__ = ["write_daily", "write_weekly", "write_index", "disk_snapshot", "summary"]

CSV_HEADER = [
    "clip_id", "creator", "category", "topic", "created_date", "duration_s", "source_url",
    "source_start", "source_end", "permission_status", "youtube_video", "youtube_metadata",
    "insta_video", "insta_metadata", "status",
]


def _fmt_ts(seconds: float | None) -> str:
    if seconds is None:
        return ""
    s = float(seconds)
    return f"{int(s // 3600):02d}:{int((s % 3600) // 60):02d}:{s % 60:06.3f}"


def disk_snapshot() -> dict[str, Any]:
    data = paths.data()
    usage = shutil.disk_usage(str(data))
    folders: dict[str, float] = {}
    for sub in ("youtube", "insta", ".keep/sources", ".keep/processing", ".keep/archive", "logs", ".keep/models",
                "reports", "database"):
        p = data / sub
        total = 0
        if p.exists():
            for f in p.rglob("*"):
                try:
                    if f.is_file():
                        total += f.stat().st_size
                except OSError:
                    pass
        folders[sub] = round(total / (1024 ** 3), 3)
    return {"free_gb": round(usage.free / 1024 ** 3, 1),
            "total_gb": round(usage.total / 1024 ** 3, 1),
            "used_gb": round(usage.used / 1024 ** 3, 1),
            "folders_gb": folders,
            "captured_at": datetime.now(settings.tzinfo()).isoformat()}


def _local_midnight(days_back: int = 0) -> datetime:
    """Midnight of the local day ``days_back`` days ago (owner's timezone)."""
    now = datetime.now(settings.tzinfo())
    return (now - timedelta(days=days_back)).replace(
        hour=0, minute=0, second=0, microsecond=0)


def summary(days: int = 1) -> dict[str, Any]:
    since = _local_midnight(days - 1)
    clips = db.list_clips(since=since.isoformat())
    by_category: dict[str, int] = {}
    by_creator: dict[str, int] = {}
    for c in clips:
        by_category[c.get("category") or "unknown"] = by_category.get(c.get("category") or "unknown", 0) + 1
        src = db.get_source(c["source_id"]) if c.get("source_id") else None
        creator = (src or {}).get("creator_slug", "unknown")
        by_creator[creator] = by_creator.get(creator, 0) + 1
    failed_jobs = db.list_jobs(status="failed", limit=200)
    stats = db.stats()
    return {"clips": clips, "by_category": by_category, "by_creator": by_creator,
            "failed_jobs": failed_jobs, "stats": stats, "since": since.isoformat()}


def summary_between(start: datetime, end: datetime) -> dict[str, Any]:
    """Clips created in ``[start, end)`` -- used for a report of a specific day."""
    clips = [c for c in db.list_clips(since=start.isoformat())
             if datetime.fromisoformat(c["created_at"]) < end]
    by_category: dict[str, int] = {}
    by_creator: dict[str, int] = {}
    for c in clips:
        key = c.get("category") or "unknown"
        by_category[key] = by_category.get(key, 0) + 1
        src = db.get_source(c["source_id"]) if c.get("source_id") else None
        creator = (src or {}).get("creator_slug", "unknown")
        by_creator[creator] = by_creator.get(creator, 0) + 1
    return {"clips": clips, "by_category": by_category, "by_creator": by_creator,
            "failed_jobs": db.list_jobs(status="failed", limit=200),
            "stats": db.stats(), "since": start.isoformat(), "until": end.isoformat()}


def write_index() -> Path:
    """Rewrite ``reports/index.csv`` from the database (atomic)."""
    rows = []
    for c in db.list_clips():
        src = db.get_source(c["source_id"]) if c.get("source_id") else {}
        files = {(f["platform"], f["kind"]): f["path"] for f in db.list_files(c["clip_id"])}
        rows.append({
            "clip_id": c["clip_id"],
            "creator": (src or {}).get("creator_slug", ""),
            "category": c.get("category") or "",
            "topic": c.get("topic_slug") or "",
            "created_date": (c.get("created_at") or "")[:10],
            "duration_s": c.get("duration_s") or "",
            "source_url": (src or {}).get("url", ""),
            "source_start": _fmt_ts(c.get("start_s")),
            "source_end": _fmt_ts(c.get("end_s")),
            "permission_status": c.get("permission_status") or "",
            "youtube_video": files.get(("youtube", "video"), ""),
            "youtube_metadata": files.get(("youtube", "metadata"), ""),
            "insta_video": files.get(("insta", "video"), ""),
            "insta_metadata": files.get(("insta", "metadata"), ""),
            "status": c.get("status") or "",
        })
    target = paths.dir("reports") / "index.csv"
    tmp = target.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_HEADER)
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["clip_id"]))
    tmp.replace(target)
    return target


def _shortfall_reason() -> str:
    p = paths.dir(".keep/queue") / "last-run.json"
    if not p.exists():
        return "no run recorded yet"
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except ValueError:
        return "run record unreadable"
    s = data.get("summary") or {}
    if data.get("error"):
        return f"the last run crashed: {str(data['error'])[:200]}"
    if s.get("paused"):
        return "automation is paused"
    if "shortfall" in s and s["shortfall"]:
        disc = s.get("discovery") or {}
        bits = [f"{s['shortfall']} clip(s) short"]
        if disc.get("gated"):
            bits.append(f"{disc['gated']} discovered source(s) are waiting for permission review")
        if disc.get("new"):
            bits.append(f"{disc['new']} new approved source(s) queued")
        if disc.get("errors"):
            bits.append("discovery reported: " + "; ".join(map(str, disc["errors"][:2])))
        return ", ".join(bits)
    return "target met"


def write_daily(day: str | None = None, ok: bool = True) -> Path:
    cfg = settings.load()
    tz = settings.tzinfo()
    day = day or datetime.now(tz).date().isoformat()
    today = datetime.now(tz).date().isoformat()
    # ``summary`` is "the last N days", which is only the same thing as "that day"
    # when the report is written for today. For a past date, use its exact window.
    if day == today:
        s = summary(days=1)
    else:
        start = datetime.fromisoformat(day).replace(tzinfo=tz)
        s = summary_between(start, start + timedelta(days=1))
    disk = disk_snapshot()
    (paths.dir("reports") / f"disk-{day}.json").write_text(json.dumps(disk, indent=2),
                                                           encoding="utf-8")
    target = pipeline.daily_target() if day == today else int(cfg.daily_target)
    finished = len(s["clips"])
    lines = [
        f"# clippergod daily report — {day}",
        "",
        f"- Clips finished today: **{finished} / {target}**",
        f"- Target status: {'met' if finished >= target else 'MISSED — ' + _shortfall_reason()}",
        f"- Run outcome: {'ok' if ok else 'FAILED (see logs/errors.log)'}",
        f"- Disk free: {disk['free_gb']} GB of {disk['total_gb']} GB",
        f"- Storage: youtube {disk['folders_gb']['youtube']} GB, insta "
        f"{disk['folders_gb']['insta']} GB, sources {disk['folders_gb']['.keep/sources']} GB, "
        f"models {disk['folders_gb']['.keep/models']} GB",
        "",
        "## Queue",
        f"- Sources known: {s['stats']['sources_total']} "
        f"(new {s['stats']['sources_new']}, analysed {s['stats']['sources_analyzed']}, "
        f"failed {s['stats']['sources_failed']})",
        f"- Awaiting permission review: {s['stats']['sources_pending_review']}",
        f"- Moments detected: {s['stats']['moments']} (used {s['stats']['moments_used']})",
        f"- Jobs: queued {s['stats']['jobs_queued']}, running {s['stats']['jobs_running']}, "
        f"failed {s['stats']['jobs_failed']}",
        "",
        "## Clips finished today",
    ]
    if s["clips"]:
        lines.append("| clip | creator | category | source window | uploaded? |")
        lines.append("|---|---|---|---|---|")
        for c in s["clips"]:
            src = db.get_source(c["source_id"]) if c.get("source_id") else {}
            lines.append(f"| `{c['clip_id']}` | {(src or {}).get('creator_slug', '?')} | "
                         f"{c.get('category', '')} | {_fmt_ts(c.get('start_s'))}–"
                         f"{_fmt_ts(c.get('end_s'))} | manual upload |")
    else:
        lines.append("_none_")
    lines += ["", "## Breakdown"]
    if s["by_category"]:
        lines += [f"- {k}: {v}" for k, v in sorted(s["by_category"].items())]
    else:
        lines.append("- no clips")
    if s["by_creator"]:
        lines += ["", "By creator:"] + [f"- {k}: {v}" for k, v in sorted(s["by_creator"].items())]
    if s["failed_jobs"]:
        lines += ["", "## Failures needing attention"]
        for j in s["failed_jobs"][:10]:
            lines.append(f"- job {j['id']} `{j['kind']}` (source {j.get('source_id')} / clip "
                         f"{j.get('clip_id')}): {str(j.get('last_error') or '')[:180]}")
    lines += ["", "## Next actions", "- Review `reports/index.csv` for the full clip list.",
              "- Upload finished clips: `youtube/videos/` and `insta/videos/` "
              "(matching `.txt` files sit in `metadata/`).", ""]
    p = paths.dir("reports") / f"daily-{day}.md"
    p.write_text("\n".join(lines), encoding="utf-8")
    write_index()
    log.info("report: wrote %s", p.name)
    return p


def write_weekly(day: str | None = None) -> Path:
    tz = settings.tzinfo()
    now = datetime.now(tz)
    day = day or now.date().isoformat()
    s = summary(days=7)
    lines = [
        f"# clippergod weekly report — week of {day}",
        "",
        f"- Clips finished in the last 7 days: **{len(s['clips'])}**",
        f"- Sources analysed: {s['stats']['sources_analyzed']}",
        f"- Moments detected: {s['stats']['moments']}",
        "",
        "## By category",
    ]
    lines += [f"- {k}: {v}" for k, v in sorted(s["by_category"].items())] or ["- none"]
    lines += ["", "## By creator"]
    lines += [f"- {k}: {v}" for k, v in sorted(s["by_creator"].items())] or ["- none"]
    p = paths.dir("reports") / f"weekly-{day}.md"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


# --------------------------------------------------------------------------- #
# self check                                                                   #
# --------------------------------------------------------------------------- #
def _selftest() -> None:  # pragma: no cover
    import os
    import tempfile

    old = os.environ.get("CLIPPER_ROOT")
    with tempfile.TemporaryDirectory() as td:
        os.environ["CLIPPER_ROOT"] = td
        try:
            paths.ensure()
            db.init_db()
            db.upsert_creator("demo", name="Demo", platform="youtube", status="approved",
                              evidence_url="https://example.org/policy")
            sid = db.add_source(platform="youtube", video_id="v1", creator_slug="demo",
                                title="T", url="https://youtu.be/v1", permission_state="approved")
            db.add_clip("demo_funny_moment_001", source_id=sid, start_s=10.0, end_s=41.5,
                        category="funny", topic_slug="funny_moment", permission_status="approved")
            db.add_file("demo_funny_moment_001", "youtube", "video", "youtube/videos/x.mp4")
            p = write_daily()
            text = p.read_text(encoding="utf-8")
            assert "Clips finished today: **1 /" in text, text[:300]
            assert "demo_funny_moment_001" in text
            assert "manual upload" in text
            idx = (paths.dir("reports") / "index.csv").read_text(encoding="utf-8")
            assert "clip_id,creator,category" in idx and "demo_funny_moment_001" in idx
            assert write_weekly().exists()
            assert disk_snapshot()["total_gb"] > 0
            assert _fmt_ts(3661.5) == "01:01:01.500"
        finally:
            if old is None:
                os.environ.pop("CLIPPER_ROOT", None)
            else:
                os.environ["CLIPPER_ROOT"] = old
    print("report selftest OK")


if __name__ == "__main__":  # pragma: no cover
    import sys

    if "--selftest" in sys.argv:
        _selftest()
    elif "--weekly" in sys.argv:
        print(write_weekly())
    else:
        print(write_daily())
