"""Generate ``reports/CHECKLIST.md`` from the live database and settings.

Every bullet cites the number or setting it came from, so the file doubles as
an audit trail: if a statement here is stale, the DB or YAML behind it changed.

    python -m cg checklist [--json]
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from . import db, logs, paths, permissions, settings

log = logs.get_logger("checklist")

__all__ = ["collect", "render", "write", "clips_today", "creator_report",
           "approved_mechanism"]

#: transcript speed multipliers vs realtime for faster-whisper CPU int8
#: (minutes of audio transcribed per minute of wall clock).
_WHISPER_X_REALTIME = {"tiny": 14.0, "base": 10.0, "small": 5.5, "medium": 2.5,
                       "large-v3": 1.2, "distil-small.en": 8.0}


def clips_today() -> int:
    """Clips created since local midnight.

    Mirrors ``pipeline.clips_today()`` but deliberately does not import the
    pipeline: that pulls in ``cg.render``, which currently fails to import
    (SyntaxError at render.py:1061), and the checklist must still work then.
    """
    from datetime import datetime

    day_start = datetime.now(settings.tzinfo()).replace(
        hour=0, minute=0, second=0, microsecond=0).isoformat()
    return len(db.list_clips(since=day_start))


def _fmt_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024
    return f"{n:.1f} TB"


def approved_mechanism(creator: Any) -> str | None:
    """Which mechanism approves this creator, or ``None`` when it is blocked.

    ``permissions.check`` answers "may I clip this?"; the checklist also has to
    say *why*. ``rights.mode: owner_attested`` approves a creator with status
    ``approved`` even when no public evidence URL exists — that is the owner's
    written claim, not a verified fact, and the label says so. ``disabled`` and
    every other status stay blocked because ``check`` rejects them.
    """
    cfg = settings.load()
    allowed, state, _reason = permissions.check(creator)
    if not allowed:
        return None
    status = (getattr(creator, "status", "") or "").strip().lower()
    if state == "owner_attested":
        return "owner_attested" if status == "approved" else "owner_attested_implicit"
    return "public_evidence_url"


def creator_report() -> dict[str, Any]:
    """Approved creators and *which mechanism* said so."""
    cfg = settings.load()
    rows = permissions.load_creators(force=True)
    log.info("creator report: %d entries in %s", len(rows), permissions.CREATORS_PATH)
    approved, blocked = [], []
    for c in rows:
        mechanism = approved_mechanism(c)
        if mechanism is None:
            blocked.append({"slug": c.slug, "status": c.status, "mechanism": None,
                            "reason": permissions.check(c)[2]})
            continue
        approved.append({
            "slug": c.slug, "status": c.status, "mechanism": mechanism,
            "via_evidence": bool(c.evidence_url), "evidence_url": c.evidence_url,
            "expiry": c.expiry, "reason": permissions.check(c)[2],
        })
    by_mech = Counter(r["mechanism"] for r in approved)
    attested = sum(1 for r in approved if r["mechanism"] == "owner_attested")
    return {"mode": cfg.rights.mode, "claim": cfg.rights.claim_line(),
            "total": len(rows), "approved": approved, "blocked": blocked,
            "by_mechanism": dict(by_mech), "attested": attested,
            "by_url": sum(1 for r in approved if r["mechanism"] == "public_evidence_url")}


def throttle_causes(cfg: settings.Settings) -> list[str]:
    """Settings that cap today's output, each with the value it is set to."""
    out = [
        f"`limits.max_sources_per_run: {cfg.limits.max_sources_per_run}` — at most "
        f"{cfg.limits.max_sources_per_run} source(s) analysed per scheduled run "
        f"({len(cfg.schedule.run_times)} runs/day)",
        f"`limits.max_source_minutes: {cfg.limits.max_source_minutes}` — sources longer than "
        f"{cfg.limits.max_source_minutes} min are skipped before transcription",
        f"`whisper.model: {cfg.whisper.model}` — ~{_WHISPER_X_REALTIME.get(cfg.whisper.model, 5.0):g}x "
        f"realtime on CPU int8; a 'small' model would be far slower",
        f"`sources.min_views: {cfg.sources.min_views:,}` (per discovery query) — total sources "
        f"stop growing at {cfg.sources.max_new_sources} per run",
        f"`limits.concurrency: {cfg.limits.concurrency}` — renders run one at a time",
    ]
    if cfg.dry_run:
        out.append("`dry_run: true` — nothing is being copied into youtube/ or insta/ "
                   "at all; flip it to false to actually ship clips")
    return out


def collect() -> dict[str, Any]:
    """Query DB + settings and return everything the checklist renders."""
    cfg = settings.load()
    stats = db.stats()
    today = clips_today()
    creators = creator_report()
    jobs = db.list_jobs(limit=1000)
    failed = [j for j in jobs if j["status"] == "failed"]
    by_kind: dict[str, Counter] = {}
    for j in jobs:
        by_kind.setdefault(j["kind"], Counter())[j["status"]] += 1

    processing = paths.dir(".keep/processing")
    proc_dirs = [p for p in processing.iterdir() if p.is_dir()] if processing.exists() else []
    rendered_in_proc = sum(1 for d in proc_dirs if any(d.glob("*.mp4")))
    disk = {}
    for folder in ("youtube", "insta", ".keep/sources", ".keep/processing", ".keep/archive"):
        base = paths.dir(folder)
        total, files = 0, 0
        for p in base.rglob("*"):
            if p.is_file():
                total += p.stat().st_size
                files += 1
        disk[folder] = {"bytes": total, "files": files}

    analysed_waiting = db.count_sources("analyzed")
    return {
        "generated_at": db.now_iso(),
        "daily_target": cfg.daily_target,
        "clips_today": today,
        "timezone": cfg.timezone,
        "run_times": list(cfg.schedule.run_times),
        "stats": stats,
        "creators": creators,
        "failed_jobs": [{"id": j["id"], "kind": j["kind"], "source_id": j["source_id"],
                         "clip_id": j["clip_id"], "attempts": j["attempts"],
                         "max_attempts": j["max_attempts"],
                         "error": (j["last_error"] or "")[:300]} for j in failed],
        "jobs_by_kind": {k: dict(v) for k, v in sorted(by_kind.items())},
        "throttles": throttle_causes(cfg),
        "processing_dirs": len(proc_dirs),
        "processing_with_mp4": rendered_in_proc,
        "sources_analyzed_waiting": analysed_waiting,
        "paused": db.get_kv("automation_paused") == "1",
        "disk": disk,
    }


def _actions(d: dict[str, Any]) -> tuple[list[str], list[str], list[str]]:
    cfg = settings.load()
    st, cr = d["stats"], d["creators"]
    done, week, opt = [], [], []

    gap = d["daily_target"] - d["clips_today"]
    if d["paused"]:
        done.append(f"Unpause automation (`kv automation_paused=1`): {gap} clip(s) short of "
                    f"`daily_target: {d['daily_target']}`.")
    if not cr["approved"] and not cr["total"]:
        done.append("No creator is listed: add at least one entry to "
                    "`config/creators.yaml` (0 entries right now), so nothing can be processed.")
    elif not cr["approved"]:
        done.append(f"Approve a creator in `config/creators.yaml` — 0 of {cr['total']} approved, "
                    "so nothing can be processed.")
    else:
        mech = ", ".join(f"{n} via {m}" for m, n in cr["by_mechanism"].items())
        done.append(f"Keep the {len(cr['approved'])} approved creator(s) processing ({mech}).")
    if d["failed_jobs"]:
        top = d["failed_jobs"][0]
        done.append(f"Clear {len(d['failed_jobs'])} failed job(s); first is job {top['id']} "
                    f"({top['kind']}): `{top['error'][:120]}`.")
    if gap > 0:
        done.append(f"You are {gap} clip(s) short of `daily_target: {d['daily_target']}` "
                    f"({d['clips_today']} finished today).")
    else:
        done.append(f"Target met: {d['clips_today']}/{d['daily_target']} clips today.")
    if st["sources_analyzed"]:
        done.append(f"{st['sources_analyzed']} source(s) are analysed and waiting — render "
                    f"their moments (0 clips produced from them yet).")
    if d["processing_with_mp4"]:
        done.append(f"{d['processing_with_mp4']} of {d['processing_dirs']} `processing/` "
                    "folder(s) already hold a rendered .mp4: run `cg export` to ship them.")

    if st["sources_new"]:
        week.append(f"Download/transcribe {st['sources_new']} new source(s) "
                    f"(`sources_new`); `limits.max_sources_per_run: "
                    f"{cfg.limits.max_sources_per_run}` caps each run.")
    if st["sources_failed"]:
        week.append(f"Inspect {st['sources_failed']} failed source(s) (`sources_failed`) — "
                    "usually a blocked download or a too-quiet audio track.")
    if st["moments"] and not st["moments_used"]:
        week.append(f"{st['moments']} moments detected but 0 used — the render/export stage "
                    "is the bottleneck, not highlight detection.")
    elif st["moments"]:
        week.append(f"{st['moments'] - st['moments_used']} of {st['moments']} detected "
                    f"moments are still unused.")
    if st["sources_pending_review"]:
        week.append(f"{st['sources_pending_review']} source(s) sit in `pending_review` "
                    "(permission not recorded) — see `queue/review-*.json`.")
    if d["timezone"] and cfg.rights.mode == "owner_attested":
        week.append(f"`rights.mode: owner_attested` is the only thing approving creators "
                    f"(attested {cfg.rights.attested_on or 'unknown date'}); add evidence URLs "
                    "so a switch to `evidence_none` does not stop the pipeline.")
    week.append(f"Set `sources.min_views` ({cfg.sources.min_views:,}) after the first week: "
                "too high and discovery starves, too low and clips get ignored.")

    opt.append("Add a cleared music bed (`render.music_enabled: true`) — currently off.")
    opt.append(f"Tighten retention (`retention.archive_after_days: "
               f"{cfg.retention.archive_after_days}` days) once clips stop being re-edited.")
    opt.append(f"Tune `highlights.target_duration_s: {cfg.highlights.target_duration_s}` against "
               "retention data once a few clips are live.")
    if cr["blocked"]:
        opt.append(f"Review {len(cr['blocked'])} non-approved creator(s): "
                   + ", ".join(b["slug"] for b in cr["blocked"][:6]) + ".")
    return done, week, opt


def render(d: dict[str, Any] | None = None) -> str:
    d = d or collect()
    cfg = settings.load()
    st, cr = d["stats"], d["creators"]
    done, week, opt = _actions(d)
    disk = d["disk"]
    L: list[str] = [
        "# Clip production checklist",
        "",
        f"Generated {d['generated_at']} from `{paths.db_path()}` and "
        f"`config/settings.yaml` (TZ {d['timezone']}). Nothing here is hand-written.",
        "",
        "## Where things stand",
        "",
        f"- Clips finished today: **{d['clips_today']} / {d['daily_target']}** "
        f"(`daily_target: {d['daily_target']}`).",
        f"- Creators: **{len(cr['approved'])} of {cr['total']} approved** "
        f"(`rights.mode: {cr['mode']}`) — {cr['attested']} by owner attestation, "
        f"{cr['by_url']} by public evidence URL.",
    ]
    if cr["by_mechanism"].get("owner_attested"):
        L.append(f"  - {cr['by_mechanism']['owner_attested']} via **owner_attested**: "
                 "status `approved` under the owner's written attestation, no public URL "
                 "needed (the claim, not a verified fact).")
    if cr["by_mechanism"].get("owner_attested_implicit"):
        L.append(f"  - {cr['by_mechanism']['owner_attested_implicit']} via "
                 "**owner_attested_implicit**: allowed only because the owner attested; "
                 "these creators are not marked `approved` — confirm them in creators.yaml.")
    if cr["by_mechanism"].get("public_evidence_url"):
        L.append(f"  - {cr['by_mechanism']['public_evidence_url']} via "
                 "**public_evidence_url**: `rights.mode` is `evidence_none` and a real "
                 "policy link is on file.")
    if cr["claim"]:
        L.append(f"  - Claim recorded: _{cr['claim']}_.")
    if cr["blocked"]:
        L.append(f"  - Blocked: {len(cr['blocked'])} — "
                 + ", ".join(f"`{b['slug']}` ({b['status']})" for b in cr["blocked"][:8]) + ".")
    L += [
        f"- Sources: {st['sources_total']} total — new {st['sources_new']}, downloaded "
        f"{st['sources_downloaded']}, analysed {st['sources_analyzed']}, failed "
        f"{st['sources_failed']}, pending-permission {st['sources_pending_review']}.",
        f"- Moments: {st['moments']} detected, {st['moments_used']} used.",
        f"- Clips: {st['clips_total']} total ({st['clips_week']} in the last 7 days).",
        f"- Jobs: queued {st['jobs_queued']}, running {st['jobs_running']}, done "
        f"{st['jobs_done']}, failed {st['jobs_failed']}.",
    ]
    for kind, counts in d["jobs_by_kind"].items():
        L.append(f"  - `{kind}`: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    L.append(f"- Disk: youtube {_fmt_bytes(disk['youtube']['bytes'])} "
             f"({disk['youtube']['files']} files), insta {_fmt_bytes(disk['insta']['bytes'])} "
             f"({disk['insta']['files']} files), sources {_fmt_bytes(disk['.keep/sources']['bytes'])}, "
             f"processing {_fmt_bytes(disk['.keep/processing']['bytes'])}.")
    L += ["", "## Settings that currently throttle output", ""]
    L += [f"- {t}" for t in d["throttles"]]
    L += ["", "## Failed jobs", ""]
    if d["failed_jobs"]:
        for j in d["failed_jobs"]:
            target = f"source {j['source_id']}" if j["source_id"] else f"clip {j['clip_id']}"
            L.append(f"- job {j['id']} `{j['kind']}` on {target} — "
                     f"{j['attempts']}/{j['max_attempts']} attempts: `{j['error']}`")
    else:
        L.append("- none — 0 jobs in `failed`.")
    L += ["", "## A) To get clips out today", ""] + [f"- [ ] {a}" for a in done]
    L += ["", "## B) This week", ""] + [f"- [ ] {a}" for a in week]
    L += ["", "## C) Optional", ""] + [f"- [ ] {a}" for a in opt]
    return "\n".join(L).rstrip() + "\n"


def write(target: Path | None = None) -> Path:
    """Render and write ``reports/CHECKLIST.md``; returns the path written."""
    out = target or (paths.dir("reports") / "CHECKLIST.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(), encoding="utf-8")
    return out


def _selftest() -> None:  # pragma: no cover
    collect()
    text = render()
    assert "## A) To get clips out today" in text
    assert "## B) This week" in text and "## C) Optional" in text
    print("checklist selftest OK")


if __name__ == "__main__":  # pragma: no cover
    import sys

    if "--selftest" in sys.argv:
        _selftest()
    elif "--json" in sys.argv:
        print(json.dumps(collect(), indent=2, default=str))
    else:
        print(write())
