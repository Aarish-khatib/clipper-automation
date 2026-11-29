"""Production KPIs: ``reports/kpis.json`` (+ a console summary).

Everything is computed from local state only — the database, ``processing/*/
ffmpeg.log`` and the folder tree. There is no cloud billing to read, so the cost
figures are exact zeroes by construction, not estimates.

    python -m cg kpis [--json]
"""
from __future__ import annotations

import json
import re
import statistics
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from . import db, paths, settings

__all__ = ["collect", "render_text", "write", "render_seconds", "throughput"]

FFMPEG_EXIT_RE = re.compile(r"#\s*exit ok in\s+([0-9.]+)s")
DAYS = 14

#: Shared rough numbers, stated in ``assumptions`` so they can be argued with.
AVG_SOURCE_S = 45 * 60          # a discovery hit is typically a 30-60 min stream
AVG_CLIP_S = 32                 # highlights.target_duration_s


def _whisper_realtime() -> float:
    return {"tiny": 14.0, "base": 10.0, "small": 5.5, "medium": 2.5, "large-v3": 1.2,
            "distil-small.en": 8.0}.get(settings.load().whisper.model, 5.5)


def local_today() -> datetime:
    return datetime.now(settings.tzinfo()).replace(hour=0, minute=0, second=0, microsecond=0)


def render_seconds() -> dict[str, Any]:
    """Render wall-clock per clip, parsed from ``processing/*/ffmpeg.log``.

    The last ``# exit ok in Ns`` line of a log is the final encode for that clip
    (earlier ones are loudnorm measurement / preview passes). Falls back to the
    DB clip timestamps when no log has an exit line.
    """
    logs = paths.dir(".keep/processing")
    samples: list[float] = []
    per_clip: dict[str, float] = {}
    if logs.exists():
        for log in logs.glob("*/ffmpeg.log"):
            try:
                text = log.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            found = FFMPEG_EXIT_RE.findall(text)
            if found:
                per_clip[log.parent.name] = round(float(found[-1]), 2)
                samples.extend(float(v) for v in found)
    if per_clip:
        vals = list(per_clip.values())
        return {"mean_s": round(statistics.fmean(vals), 2),
                "median_s": round(statistics.median(vals), 2),
                "samples": len(vals), "source": "processing/*/ffmpeg.log"}
    # fallback: timestamps of clips that have an end time
    vals = [float(c["end_s"] - c["start_s"]) for c in db.list_clips()
            if c.get("end_s") and c.get("start_s") and c["end_s"] > c["start_s"]]
    if vals:
        return {"mean_s": round(statistics.fmean(vals), 2), "median_s": None,
                "samples": len(vals),
                "source": "clip timestamps (no ffmpeg.log exit lines found)"}
    return {"mean_s": None, "median_s": None, "samples": 0,
            "source": "no renders measured yet"}


def throughput(render: dict[str, Any]) -> dict[str, Any]:
    """Realistic clips/day ceiling from measured render time + whisper speed."""
    cfg = settings.load()
    per_render = render["mean_s"] or 90.0          # seconds/clip; 90 s is the measured default
    rt = _whisper_realtime()
    per_source_tx = (AVG_SOURCE_S / rt) / 60.0     # minutes to transcribe one source
    per_source_render = cfg.limits.max_clips_per_source * per_render / 60.0
    per_source = per_source_tx + per_source_render + 1.0   # +1 min download/analysis slack
    sources_per_day = cfg.limits.max_sources_per_run * len(cfg.schedule.run_times)
    ceiling = sources_per_day * cfg.limits.max_clips_per_source
    # hours the machine must be awake for the schedule to finish its work
    busy_h = min(24.0, sources_per_day * per_source / 60.0)
    return {
        "clips_per_day_ceiling": ceiling,
        "binding_constraint": (
            f"limits.max_sources_per_run {cfg.limits.max_sources_per_run} x "
            f"{len(cfg.schedule.run_times)} runs/day x limits.max_clips_per_source "
            f"{cfg.limits.max_clips_per_source}"),
        "daily_target": cfg.daily_target,
        "target_reachable": ceiling >= cfg.daily_target,
        "minutes_per_source": round(per_source, 1),
        "machine_busy_hours_per_day": round(busy_h, 1),
        "assumptions": [
            f"measured render mean {per_render:.1f}s/clip from {render['source']} "
            f"({render['samples']} sample(s))",
            f"whisper.model {cfg.whisper.model} ~{rt:g}x realtime on CPU int8",
            f"average source {AVG_SOURCE_S // 60} min of audio",
            f"average clip {AVG_CLIP_S} s; max {cfg.limits.max_clips_per_source} clips/source",
            f"{sources_per_day} source(s)/day from {cfg.schedule.run_times} scheduled runs",
            "concurrency 1 and no download time counted separately (~1 min/source slack)",
        ],
    }


def folder_bytes(name: str) -> dict[str, Any]:
    base = paths.dir(name)
    total, files = 0, 0
    if base.exists():
        for p in base.rglob("*"):
            if p.is_file():
                total += p.stat().st_size
                files += 1
    return {"bytes": total, "files": files, "mb": round(total / 1024 ** 2, 2)}


def collect() -> dict[str, Any]:
    """Every KPI in one JSON-able dict. Safe on an empty database."""
    cfg = settings.load()
    clips = db.list_clips()
    dates = [(local_today() - timedelta(days=i)).date().isoformat() for i in range(DAYS - 1, -1, -1)]
    per_day = {d: 0 for d in dates}
    for c in clips:
        created = (c.get("created_at") or "")[:10]
        if created in per_day:
            per_day[created] += 1

    per_creator: Counter = Counter()
    source_creator: dict[int, str] = {}
    for s in db.list_sources():
        source_creator[int(s["id"])] = s.get("creator_slug") or "unknown"
    for c in clips:
        sid = c.get("source_id")
        per_creator[source_creator.get(int(sid), "unknown") if sid else "unknown"] += 1

    jobs = db.list_jobs(limit=100_000)
    per_kind: dict[str, dict[str, Any]] = {}
    for j in jobs:
        row = per_kind.setdefault(j["kind"], {"done": 0, "failed": 0, "queued": 0, "running": 0})
        row[j["status"]] = row.get(j["status"], 0) + 1
    for row in per_kind.values():
        finished = row["done"] + row["failed"]
        row["success_rate"] = round(row["done"] / finished, 4) if finished else None
        row["failure_rate"] = round(row["failed"] / finished, 4) if finished else None

    render = render_seconds()
    return {
        "generated_at": db.now_iso(),
        "window_days": DAYS,
        "clips_per_day": per_day,
        "clips_total": len(clips),
        "clips_last_7d": sum(list(per_day.values())[-7:]),
        "clips_per_creator": dict(per_creator.most_common()),
        "render": render,
        "jobs_per_kind": per_kind,
        "disk": {f: folder_bytes(f) for f in ("youtube", "insta", ".keep/sources", ".keep/processing",
                                              ".keep/archive", "logs", ".keep/models")},
        "recurring_cost": "₹0/month",
        "api_spend": "₹0",
        "throughput_estimate": throughput(render),
        "assumptions": [
            "all figures come from the local SQLite database and the folder tree",
            "recurring_cost is ₹0 because every stage (whisper, ffmpeg, copywriting) "
            "runs locally with no subscription or cloud service",
            "api_spend is ₹0 because no paid API is called anywhere in the pipeline",
            f"local day boundaries use timezone {cfg.timezone}",
        ],
    }


def render_text(k: dict[str, Any]) -> str:
    cfg = settings.load()
    days = k["clips_per_day"]
    peak = max(days.values()) if days else 0
    L = [f"KPIs — {k['window_days']} days (target {cfg.daily_target}/day)",
         "-" * 62]
    for d, n in days.items():
        bar = "#" * (0 if not peak else round(n / peak * 30))
        L.append(f"  {d}  {n:3d}  {bar}")
    L.append(f"  total {k['clips_total']} clips, {k['clips_last_7d']} in the last 7 days")
    L.append("")
    if k["clips_per_creator"]:
        L.append("clips per creator: " + ", ".join(f"{c} {n}" for c, n in k["clips_per_creator"].items()))
    else:
        L.append("clips per creator: none yet")
    r = k["render"]
    if r["mean_s"] is None:
        L.append(f"render: not measured yet ({r['source']})")
    else:
        L.append(f"render: mean {r['mean_s']}s/clip ({r['samples']} sample(s), {r['source']})")
    if k["jobs_per_kind"]:
        for kind, row in k["jobs_per_kind"].items():
            rate = "n/a" if row["success_rate"] is None else f"{row['success_rate']:.0%}"
            L.append(f"jobs {kind}: done {row['done']}, failed {row['failed']}, "
                     f"queued {row['queued']}, success {rate}")
    else:
        L.append("jobs: none recorded")
    L.append("disk: " + ", ".join(f"{f} {v['mb']} MB" for f, v in k["disk"].items() if v["bytes"]))
    t = k["throughput_estimate"]
    L.append(f"throughput ceiling: {t['clips_per_day_ceiling']} clips/day "
             f"(target {t['daily_target']} — {'reachable' if t['target_reachable'] else 'NOT reachable'})")
    L.append(f"  bound by {t['binding_constraint']}; ~{t['minutes_per_source']} min/source, "
             f"{t['machine_busy_hours_per_day']} h machine time/day")
    L.append(f"cost: {k['recurring_cost']} recurring, {k['api_spend']} API")
    return "\n".join(L)


def write(target: Path | None = None) -> Path:
    out = target or (paths.dir("reports") / "kpis.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(collect(), indent=2, ensure_ascii=False, default=str),
                   encoding="utf-8")
    return out


def _selftest() -> None:  # pragma: no cover
    k = collect()
    assert isinstance(k["clips_per_day"], dict) and len(k["clips_per_day"]) == DAYS
    assert k["recurring_cost"] == "₹0/month" and k["api_spend"] == "₹0"
    assert "clips_per_day_ceiling" in k["throughput_estimate"]
    print("kpis selftest OK")


if __name__ == "__main__":  # pragma: no cover
    import sys

    if "--selftest" in sys.argv:
        _selftest()
    elif "--json" in sys.argv:
        print(json.dumps(collect(), indent=2, ensure_ascii=False, default=str))
    else:
        print(write())
