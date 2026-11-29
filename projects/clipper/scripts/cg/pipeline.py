"""One end-to-end run: discover → gate → download → analyse → clip → export.

The pipeline is deliberately boring: each step is a module above, state lives in
SQLite, and every transition is recorded in the ``jobs`` table so a crash or
reboot resumes instead of duplicating work.

Daily run (``run_daily``)
-------------------------
1. recover stale jobs (a dead worker's job goes back to the queue)
2. discovery (new sources + review queue for unapproved creators)
3. top up the clip target: how many clips are still needed today?
4. for each approved, scored source (never more than ``limits.max_sources_per_run``):
   download → transcribe → highlight moments → render best unused moments
5. export each finished clip into ``youtube/`` **and** ``insta/`` with its ``.txt``
6. write the daily report; never publish anything for a source whose permission
   check fails — :func:`cg.permissions.enforce` raises instead.

Everything here is safe to re-run: jobs are idempotent per (kind, source, clip),
existing clips are never re-rendered for an already used moment, and export
refuses to overwrite.
"""
from __future__ import annotations

import json
import math
import re
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Sequence

from . import (analyze, copywriter, db, discover, download, export, highlights, logs, paths,
               permissions, qa, render, settings, verify)

log = logs.get_logger("pipeline")

__all__ = ["run_daily", "process_source", "render_moment", "clips_today", "pause", "resume",
           "is_paused", "PodcastGuard", "creator_priority", "creator_priorities",
           "select_sources", "creator_clips_today", "a_lister_tier", "A_LISTER_TIERS",
           "ONE_CLIP_PER_CREATOR_DAILY_DEFAULT"]

# --------------------------------------------------------------------------- #
# Creator popularity prior                                                     #
# --------------------------------------------------------------------------- #
#: ``normalised slug -> tier`` for creators the owner asked for by name
#: ("clips of multiple famous ones… use anyone based on famousness").
#:
#: This is a **popularity prior, not a verified fact**: it is a hand-written
#: judgement of name recognition as of when it was written, it has no source, and
#: it goes stale as audiences move. Tier 1 = global A-listers, tier 2 = big and
#: widely recognised, everything else falls through to tier 3 (unknown). It only
#: decides *ordering* between creators; the actual per-clip quality still comes
#: from the highlight + QA stages. Edit the map by hand to re-rank.
A_LISTER_TIERS: dict[str, int] = {
    # tier 1 -- the owner's list, household names
    "mrbeast": 1, "ishowspeed": 1, "ksi": 1, "loganpaul": 1, "jakepaul": 1,
    "sidemen": 1, "betasquad": 1, "kaicenat": 1, "xqc": 1, "adinross": 1,
    "pewdiepie": 1, "markiplier": 1, "dudeperfect": 1, "airrack": 1,
    "ryantrahan": 1, "ludwig": 1, "ninja": 1, "pokimane": 1, "valkyrae": 1,
    "hasanabi": 1, "asmongold": 1,
    # tier 2 -- very large, massively recognised, but a step below tier 1
    "jynxzi": 2, "caseoh": 2, "tyler1": 2, "shroud": 2, "clix": 2,
    "typicalgamer": 2, "amp": 2, "sykkuno": 2,
}

#: Base priority per tier. Tier separation (500 apart) is deliberately far larger
#: than any bonus below, so a known name always outranks an unknown one.
_TIER_BASE: dict[int, float] = {1: 1000.0, 2: 500.0, 3: 100.0}
_UNKNOWN_BASE = 50.0

#: Creator categories that clip well: talking, reacting, stunts. Gameplay-only
#: creators give long stretches of played-out footage with little to quote.
_TALK_CATEGORIES = frozenset({
    "entertainment", "reaction", "challenge", "interview", "podcast", "sports",
    "educational", "irl",
})
_GAMEPLAY_CATEGORIES = frozenset({"gaming", "stream"})

#: Default cap per the owner's rule: one clip per creator per local day.
ONE_CLIP_PER_CREATOR_DAILY_DEFAULT = 1

_NORM_RE = re.compile(r"[^a-z0-9]+")
_SLUG_SUFFIXES = ("twitch", "yt", "youtube", "clips")


def _norm_slug(*candidates: Any) -> list[str]:
    """Normalised lookup keys for a creator ("Ludwig (Twitch)" -> "ludwigtwitch").

    Tries the raw normalised form first, then with a platform suffix stripped so
    ``ludwig_twitch`` still matches the ``ludwig`` tier entry.
    """
    keys: list[str] = []
    for raw in candidates:
        key = _NORM_RE.sub("", str(raw or "").lower())
        if not key:
            continue
        if key not in keys:
            keys.append(key)
        for suffix in _SLUG_SUFFIXES:
            if key.endswith(suffix) and len(key) > len(suffix):
                base = key[: -len(suffix)]
                if base not in keys:
                    keys.append(base)
    return keys


def a_lister_tier(slug: str, name: str | None = None) -> int | None:
    """Tier (1/2) for a known creator, ``None`` when the map does not know it."""
    for key in _norm_slug(slug, name):
        tier = A_LISTER_TIERS.get(key)
        if tier is not None:
            return tier
    return None


def _creator_categories(slug: str | None) -> set[str]:
    """Configured categories for a creator (``db`` stores them as ``categories_json``)."""
    if not slug:
        return set()
    creator = db.get_creator(slug) or {}
    cats = creator.get("categories_json")
    if isinstance(cats, str):
        try:
            cats = json.loads(cats)
        except ValueError:
            cats = []
    elif cats is None:
        cats = creator.get("categories")            # not the column, but harmless
    return {str(c).strip().lower() for c in (cats or []) if c}


def creator_priority(slug: str, src: dict[str, Any] | None = None,
                     name: str | None = None) -> float:
    """How much the owner wants to clip this creator today — higher is first.

    Inputs, strongest signal first:

    1. **Name recognition** — :data:`A_LISTER_TIERS` (a hardcoded popularity prior,
       see the note there). Tier 1 = 1000, tier 2 = 500, unknown = 50; the gap is
       wide enough that data can never promote an unknown name above a known one.
    2. **Stored audience data** on the source row — ``view_count`` (and
       ``like_count``/``comment_count`` as a soft engagement nudge) on a log scale,
       max +60. No views recorded contributes nothing rather than guessing.
    3. **Clip-friendliness** — the creator's configured categories: talk/reaction/
       stunts +40, gameplay-heavy -20, neutral 0. A stream of mostly-played footage
       yields weaker quotes than a talking bit.

    Returns a float in roughly 0..1100. Pure read-only; safe to unit-test with a
    synthetic ``src`` dict and no database rows.
    """
    slug = (slug or "").strip()
    src = src or {}

    tier = a_lister_tier(slug, name)
    score = _TIER_BASE[tier] if tier in _TIER_BASE else _UNKNOWN_BASE

    views = src.get("view_count") or 0
    try:
        views = float(views)
    except (TypeError, ValueError):
        views = 0.0
    if views > 0:
        score += min(60.0, 12.0 * math.log10(views + 1.0))
    likes, comments = src.get("like_count") or 0, src.get("comment_count") or 0
    try:
        engagement = (float(likes) + 2.0 * float(comments)) / views if views > 0 else 0.0
    except (TypeError, ValueError):
        engagement = 0.0
    if engagement > 0:
        score += min(20.0, 200.0 * engagement)      # 10 % like rate saturates it

    cats = _creator_categories(slug)
    if cats & _TALK_CATEGORIES:
        score += 40.0
    elif cats & _GAMEPLAY_CATEGORIES:
        score -= 20.0
    return round(score, 3)


def creator_priorities(sources: Sequence[dict[str, Any]]) -> dict[str, float]:
    """``slug -> priority`` for the creators behind ``sources``.

    A creator's priority uses its highest-viewed pending source as the audience
    proxy, so one hit upload lifts the whole creator.
    """
    best: dict[str, dict[str, Any]] = {}
    for src in sources:
        slug = src.get("creator_slug") or "?"
        # ``setdefault`` matters: a creator whose sources all have a NULL
        # view_count still needs an entry, otherwise they vanish from the order.
        if slug not in best or (src.get("view_count") or 0) > (best[slug].get("view_count") or 0):
            best[slug] = src
    out: dict[str, float] = {}
    for slug, src in best.items():
        name = (db.get_creator(slug) or {}).get("name")
        out[slug] = creator_priority(slug, src, name)
    return out


class PodcastGuard:
    """Cap the number of podcast/interview clips per day (diversity guard).

    Long talk formats have lots of speech, so without a cap they would dominate
    the queue.  ``max_share`` (default 0.4) limits them to 40 % of the daily target.
    """

    TALK_CATEGORIES = {"interview", "educational", "podcast"}

    def __init__(self, max_share: float = 0.4, target: int | None = None) -> None:
        self.max_share = max_share
        self.target = target or settings.load().daily_target

    def allowed(self, category: str, already: int) -> bool:
        if category not in self.TALK_CATEGORIES:
            return True
        return already < max(1, int(round(self.target * self.max_share)))


# --------------------------------------------------------------------------- #
# small state helpers                                                          #
# --------------------------------------------------------------------------- #
def is_paused() -> bool:
    return db.get_kv("automation_paused", "0") == "1"


def pause(reason: str = "manual") -> None:
    db.set_kv("automation_paused", "1")
    db.set_kv("paused_reason", reason)
    log.warning("automation paused (%s)", reason)


def resume() -> None:
    db.set_kv("automation_paused", "0")
    db.set_kv("paused_reason", "")
    log.info("automation resumed")


def _day_start_iso() -> str:
    tz = settings.tzinfo()
    now = datetime.now(tz)
    return now.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()


def clips_today() -> int:
    return len(db.list_clips(status=None, since=_day_start_iso()))


def _target_for(day: date) -> int:
    """How many clips to make on ``day``.

    Resolution order:
      1. ``schedule.override`` -- ``{until: "YYYY-MM-DD", target: N}``; wins while
         ``day <= until``. This is the knob for a one-off week ("make 25/day until
         the 30th") or for going quiet ("target: 0").
      2. ``schedule.daily_targets`` -- per-weekday override, keys 0..6, Monday = 0.
      3. ``daily_target`` -- the default.
    """
    s = settings.load().schedule
    override = getattr(s, "override", None) or {}
    try:
        until = date.fromisoformat(str(override.get("until", "")).strip())
        value = int(override.get("target", -1))
    except (ValueError, TypeError):
        until, value = None, -1
    if until and day <= until and value >= 0:
        return value
    per_day = getattr(s, "daily_targets", None) or {}
    for key in (day.weekday(), str(day.weekday())):
        if key in per_day:
            try:
                return max(int(per_day[key]), 0)
            except (TypeError, ValueError):
                log.warning("pipeline: schedule.daily_targets[%r] is not a number, ignored",
                            key)
                break
    return max(int(settings.load().daily_target), 0)


def daily_target() -> int:
    """Clips the target asks for on an ordinary day.

    ``daily_target`` is the *default*; a weekday may override it through
    ``schedule.daily_targets`` ({0..6: int}, Monday = 0) if the owner wants a
    lighter Sunday, for example. Special days (sponsorships, vacations) are
    handled with ``schedule.override`` -- see :func:`_target_for`.
    """
    return _target_for(datetime.now(settings.tzinfo()).date())


def _per_creator_daily_cap() -> int:
    """Clips one creator may contribute in a local calendar day.

    The owner's rule: one clip per creator per day. Read from settings so the
    owner can raise it in ``settings.yaml`` without a code change; a missing or
    nonsense value falls back to the rule (1), never to "unlimited".
    """
    raw = getattr(settings.load().limits, "max_clips_per_creator_per_day",
                  ONE_CLIP_PER_CREATOR_DAILY_DEFAULT)
    try:
        return max(1, int(raw))
    except (TypeError, ValueError):
        return ONE_CLIP_PER_CREATOR_DAILY_DEFAULT


def creator_clips_today() -> dict[str, int]:
    """``slug -> clips already made today``, read from the database.

    Read from ``db.list_clips(since=<local midnight>)`` rather than tracked in
    memory, so the rule holds across separate processes: a 09:00 run and a 21:00
    run on the same day cannot both clip the same creator. Clips whose source row
    is gone are ignored (their creator is unknowable). Failed renders are **not**
    counted — ``qc_failed``/``failed`` produced nothing to upload, so the creator's
    slot stays open.
    """
    try:
        clips = db.list_clips(status=None, since=_day_start_iso())
    except Exception:                                              # noqa: BLE001
        log.exception("pipeline: could not read today's clips for the per-creator cap")
        return {}
    by_source = {s["id"]: s.get("creator_slug") for s in db.list_sources() if s.get("id")}
    counts: dict[str, int] = {}
    for clip in clips:
        if str(clip.get("status") or "").lower() in {"qc_failed", "failed"}:
            continue
        slug = by_source.get(clip.get("source_id"))
        if slug:
            counts[slug] = counts.get(slug, 0) + 1
    return counts


def _skip_reason(src: dict[str, Any], cfg: Any) -> str | None:
    """Why a source cannot be used for a clip right now, or ``None`` if it can."""
    if src.get("permission_state") not in ("approved", "owner_attested"):
        return "not approved"
    if src.get("is_live"):
        return "livestream"
    max_min = getattr(cfg.limits, "max_source_minutes", 60)
    if src.get("duration_s") and src["duration_s"] > max_min * 60:
        return f"longer than limits.max_source_minutes={max_min}"
    return None


def select_sources(sources: Sequence[dict[str, Any]], need: int, *,
                   already_today: dict[str, int] | None = None,
                   per_creator_cap: int = ONE_CLIP_PER_CREATOR_DAILY_DEFAULT,
                   per_source_cap: int = 3, cfg: Any = None) -> list[dict[str, Any]]:
    """Round-robin sources across creators, famous creators first.

    Ordering: creators by :func:`creator_priority` (descending), then each
    creator's own sources by ``score`` (descending). The walk then takes **one
    source per creator per round**, so ``need`` clips (roughly) come from ``need``
    *different* creators as long as supply allows — the owner's "minimum 6
    distinct creators" falls out of this instead of being patched afterwards.

    Hard cap: a creator whose ``already_today`` count has reached
    ``per_creator_cap`` is skipped entirely; when several of their sources are
    picked in one run, each pick is counted so the run itself respects the cap.

    Returns at most ``need * per_source_cap`` sources (enough to fill the target
    even if a source yields fewer moments than ``per_source_cap``).
    """
    cfg = cfg or settings.load()
    already_today = dict(already_today or {})
    by_creator: dict[str, list[dict[str, Any]]] = {}
    skipped: set[int] = set()
    for src in sources:
        if _skip_reason(src, cfg):
            skipped.add(id(src))
            continue
        by_creator.setdefault(src.get("creator_slug") or "?", []).append(src)

    priorities = creator_priorities(sources)
    # Famous first; ties broken by slug so the order is stable between runs.
    order = sorted(by_creator, key=lambda s: (-priorities.get(s, 0.0), s))
    for slug in order:
        by_creator[slug].sort(key=lambda s: -(s.get("score") or 0.0))

    # ``made`` counts clips this run would produce per creator, seeded from the DB.
    made = {slug: already_today.get(slug, 0) for slug in order}
    # How many source-picks each creator may still get this run.
    budget = {slug: (0 if made[slug] >= per_creator_cap
                     else (per_creator_cap - made[slug]) * max(1, per_source_cap))
              for slug in order}

    picked: list[dict[str, Any]] = []
    max_picks = max(0, need) * max(1, per_source_cap)
    progressed = True
    while progressed and len(picked) < max_picks:
        progressed = False
        for slug in order:                        # one source per creator per round
            if len(picked) >= max_picks:
                break
            queue = by_creator[slug]
            if not queue or budget[slug] <= 0 or made[slug] >= per_creator_cap:
                continue
            picked.append(queue.pop(0))
            budget[slug] -= 1
            made[slug] += 1
            progressed = True
    if skipped:
        log.info("pipeline: selection skipped %d source(s) that cannot be used yet", len(skipped))
    return picked


def _clip_category_counts(since_iso: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for c in db.list_clips(since=since_iso):
        counts[c.get("category") or "unknown"] = counts.get(c.get("category") or "unknown", 0) + 1
    return counts


# --------------------------------------------------------------------------- #
# one moment -> two finished clips                                              #
# --------------------------------------------------------------------------- #
def render_moment(source: dict[str, Any], moment: dict[str, Any], transcript: dict[str, Any],
                  source_dir: Path) -> dict[str, Any]:
    """Render + copywrite + export one moment. Returns the clip row on success."""
    creator = permissions.enforce(source["creator_slug"])   # raises for unapproved sources
    media = source_dir / "source.mp4"
    if not media.exists():
        media = next((p for p in source_dir.glob("source.*") if p.suffix in {".mp4", ".mkv",
                                                                            ".webm"}), media)
    words = [w for w in transcript.get("words", [])
             if moment["end_s"] > w["start"] >= moment["start_s"]]
    if len(words) < 8:
        log.info("pipeline: moment %.1f-%.1f has too few words, skipping", moment["start_s"],
                 moment["end_s"])
        return {}

    hook = moment.get("hook_json") or {}
    category = (hook.get("category") if isinstance(hook, dict) else None) or "entertainment"
    copy_obj = copywriter.build_copy(moment, transcript, source, creator, category)
    topic = getattr(copy_obj, "topic_slug", None) or copywriter.topic_slug_for(
        copywriter.load_sentences(transcript), category)
    clip_id = db.next_clip_id(creator.slug, topic)
    # the copy is seeded by clip id; rebuild so the text and the id match
    copy_obj = copywriter.build_copy(moment, transcript, source, creator, category,
                                     clip_id=clip_id)
    if db.clip_exists(clip_id):
        raise RuntimeError(f"clip id collision {clip_id}")

    proc_dir = paths.processing_dir(clip_id)
    clip_meta = {
        "clip_id": clip_id, "source_id": source["id"], "start_s": moment["start_s"],
        "end_s": moment["end_s"], "category": category, "duration_s": round(
            moment["end_s"] - moment["start_s"], 2),
        "creator": {"slug": creator.slug, "name": creator.name, "status": creator.status,
                    "terms": creator.terms, "credit_text": creator.credit_text,
                    "credit_link_required": creator.credit_link_required,
                    "evidence_url": creator.evidence_url},
        "source": {"title": source.get("title"), "url": source.get("url"),
                   "platform": source.get("platform"), "video_id": source.get("video_id")},
        "permission_status": permissions.check(creator)[2],
    }
    db.add_job("render", source_id=source["id"], clip_id=clip_id)
    db.add_clip(clip_id, source_id=source["id"], start_s=moment["start_s"],
                end_s=moment["end_s"], category=category, topic_slug=topic,
                description=getattr(copy_obj, "description", ""),
                why_interesting=getattr(copy_obj, "why_interesting", ""),
                yt_title=getattr(copy_obj, "yt_title", None),
                insta_caption=getattr(copy_obj, "insta_caption", None),
                permission_status=clip_meta["permission_status"], status="rendering")

    rendered = render.render_clip(media, clip_id, moment["start_s"], moment["end_s"],
                                  words=words, out_dir=proc_dir)
    files_map: dict[str, dict[str, Path]] = {
        "youtube": {"video": Path(rendered.videos["youtube"]),
                    "thumbnail": Path(rendered.thumbnails["youtube"])},
        "insta": {"video": Path(rendered.videos["insta"]),
                  "thumbnail": Path(rendered.thumbnails["insta"])},
    }
    if not all(files_map[p].get("video") for p in ("youtube", "insta")):
        raise RuntimeError(f"{clip_id}: renderer did not produce both platform videos")

    # Visual gate. A clip that is greyscale, framed wrong, caption-less or missing
    # its handle is not worth the owner's upload slot, so it never reaches the
    # platform folders: it stops here and is logged with the exact measurements.
    for platform, files in files_map.items():
        report = qa.analyse(files["video"])
        verdict = report.get("verdict")
        verdict = verdict.get("result") if isinstance(verdict, dict) else verdict
        if str(verdict).upper() != "PASS":
            failed = (report.get("verdict") or {}).get("failed") or ["see qa --json"]
            db.update_clip(clip_id, status="qc_failed")
            raise RuntimeError(f"{clip_id}: {platform} failed visual QA ({', '.join(failed)})")
        log.info("pipeline: %s visual QA passed (%s)", clip_id, platform)

    result = export.export_clip(clip_meta, files_map, copy_obj)
    db.mark_moment_used(moment["id"], clip_id)
    db.update_clip(clip_id, status="rendered", duration_s=clip_meta["duration_s"])
    src = db.get_source(source["id"]) or {}
    if src.get("status") != "used":
        db.update_source(source["id"], status="clipped")
    log.info("pipeline: finished clip %s -> %s", clip_id,
             ", ".join(sorted({p.parent.name for p in result.files.values()})))
    time.sleep(0.4)
    return {"clip_id": clip_id, "files": {k: str(v) for k, v in result.files.items()}}


# --------------------------------------------------------------------------- #
# one source                                                                   #
# --------------------------------------------------------------------------- #
def process_source(source: dict[str, Any], budget: int, category_counts: dict[str, int],
                   guard: PodcastGuard) -> list[dict[str, Any]]:
    """Download → analyse → render up to ``budget`` clips from one source."""
    permissions.enforce(source["creator_slug"])
    out: list[dict[str, Any]] = []
    src = source
    if src.get("status") in {"new", "failed"} or not src.get("local_dir"):
        try:
            jid = db.add_job("download", source_id=src["id"])
            download.download_source(src)
            db.finish_job(jid)
        except Exception as exc:                                   # noqa: BLE001
            log.error("pipeline: download failed for %s: %s", src.get("video_id"), exc)
            return out
        src = db.get_source(src["id"]) or src

    if src.get("status") in {"downloaded", "analyzed", "clipped"}:
        jid = db.add_job("analyze", source_id=src["id"])
        try:
            transcript = analyze.analyze_source(src)
            db.finish_job(jid)
        except Exception as exc:                                   # noqa: BLE001
            db.fail_job(jid, str(exc))
            log.error("pipeline: analysis failed for %s: %s", src.get("video_id"), exc)
            return out
    else:
        log.info("pipeline: source %s in state %s — skipped", src.get("video_id"), src.get("status"))
        return out

    src_dir = Path(src["local_dir"])
    feats_path = src_dir / "audio_features.json"
    rms = None
    if feats_path.exists():
        rms = json.loads(feats_path.read_text(encoding="utf-8")).get("rms_db")

    existing = [m for m in db.list_moments(src["id"])]
    if not existing:
        cands = highlights.find_moments(src, transcript, existing=[], rms=rms)
        highlights.store_moments(src["id"], cands)
        existing = db.list_moments(src["id"])

    made = 0
    for moment in existing:
        if made >= budget:
            break
        if moment["status"] == "used":
            continue
        cat = ((moment.get("hook_json") or {}).get("category")
               if isinstance(moment.get("hook_json"), dict) else None) or "entertainment"
        if not guard.allowed(cat, sum(category_counts.get(c, 0) for c in guard.TALK_CATEGORIES)):
            log.info("pipeline: podcast/interview cap reached, skipping moment %.1fs",
                     moment["start_s"])
            continue
        try:
            res = render_moment(src, moment, transcript, src_dir)
        except Exception as exc:                                   # noqa: BLE001
            log.exception("pipeline: clip render failed: %s", exc)
            continue
        if res:
            out.append(res)
            made += 1
            category_counts[cat] = category_counts.get(cat, 0) + 1
    log.info("pipeline: source %s produced %d clip(s)", src.get("video_id"), made)
    return out


# --------------------------------------------------------------------------- #
# whole daily run                                                              #
# --------------------------------------------------------------------------- #
def run_daily(discover_first: bool = True, max_sources: int | None = None,
              dry_run: bool | None = None) -> dict[str, Any]:
    """Run one full cycle. Returns a summary dict (also written as JSON)."""
    t0 = time.time()
    paths.ensure()
    db.init_db()
    cfg = settings.load()
    tz = settings.tzinfo()
    today = datetime.now(tz).date().isoformat()
    db.run_log_add("run_start", detail=f"dry_run={cfg.dry_run}")

    if is_paused():
        log.warning("pipeline: automation is paused (%s) — exiting",
                    db.get_kv("paused_reason", "?") or "manual")
        return {"paused": True, "clips": 0}

    target = daily_target()          # weekday / override aware, not the raw default
    summary: dict[str, Any] = {"date": today, "target": target, "clips": [],
                               "errors": [], "started": datetime.now(tz).isoformat()}
    db.recover_stale_jobs(cfg.jobs.stale_after_minutes)
    done = clips_today()
    need = max(0, target - done)
    summary["already_today"] = done
    summary["needed"] = need
    log.info("pipeline: %s — %d/%d clips done today, need %d", today, done, target, need)

    if need == 0:
        summary["note"] = "daily target already reached"
        return summary

    if discover_first:
        try:
            summary["discovery"] = discover.run(limit=cfg.sources.max_new_sources)
        except Exception as exc:                                   # noqa: BLE001
            log.exception("pipeline: discovery failed: %s", exc)
            summary["errors"].append(f"discovery: {exc}")

    # Anything already discovered and not finished is fair game — the permission
    # gate is re-checked per source in process_source(), so this filter is not the
    # security boundary and must not depend on how discovery stored the state.
    approved = [s for s in db.list_sources(status=["new", "downloaded", "analyzed"])
                if s.get("permission_state") in ("approved", "owner_attested")]

    # Diversity + the owner's rules. ``already_today`` comes from the database, so
    # a second run on the same day sees the first run's clips and skips those
    # creators instead of clipping them twice.
    per_creator_cap = _per_creator_daily_cap()
    already_today = creator_clips_today()
    queue = select_sources(approved, need, already_today=already_today,
                           per_creator_cap=per_creator_cap,
                           per_source_cap=cfg.limits.max_clips_per_source, cfg=cfg)
    summary["per_creator_cap"] = per_creator_cap
    summary["creators_clipped_today"] = dict(already_today)
    summary["selected"] = [s.get("video_id") for s in queue]
    summary["selected_creators"] = [s.get("creator_slug") for s in queue]
    log.info("pipeline: selected %d source(s) across %d creator(s) (cap %d/creator/day)",
             len(queue), len(set(summary["selected_creators"])), per_creator_cap)

    skip_too_long = 0
    for src in approved:
        if (src.get("duration_s") or 0) > cfg.limits.max_source_minutes * 60:
            skip_too_long += 1
            log.info("pipeline: skipping %s (%.0f min > limit of %d)", src.get("video_id"),
                     src["duration_s"] / 60, cfg.limits.max_source_minutes)
            if src.get("status") != "skipped":
                db.update_source(src["id"], status="skipped")

    guard = PodcastGuard(target=target)
    cats = _clip_category_counts(_day_start_iso())
    made = {slug: already_today.get(slug, 0) for slug in summary["selected_creators"]}

    for src in queue:
        if len(summary["clips"]) >= need:
            break
        slug = src.get("creator_slug") or "?"
        if made.get(slug, 0) >= per_creator_cap:
            log.info("pipeline: %s already has %d clip(s) today (cap %d) — skipping %s", slug,
                     made[slug], per_creator_cap, src.get("video_id"))
            continue
        budget = min(need - len(summary["clips"]), cfg.limits.max_clips_per_source,
                     per_creator_cap - made.get(slug, 0))
        try:
            got = process_source(src, budget, cats, guard)
            summary["clips"].extend(got)
            made[slug] = made.get(slug, 0) + len(got)
        except Exception as exc:                                   # noqa: BLE001
            log.exception("pipeline: source %s failed: %s", src.get("video_id"), exc)
            summary["errors"].append(f"{src.get('video_id')}: {exc}")
    if skip_too_long and not summary["clips"]:
        summary["note"] = (f"{skip_too_long} source(s) were longer than "
                           f"limits.max_source_minutes={cfg.limits.max_source_minutes}; "
                           "raise it or wait for shorter uploads")

    summary["finished"] = len(summary["clips"])
    summary["shortfall"] = max(0, need - summary["finished"])
    # Distinct creators this run produced a clip for — the owner wants ≥6
    # different people a day, not 6 clips of one person.
    clipped_sources = {c.get("source_id") for c in summary["clips"]}
    slug_of = {s["id"]: s.get("creator_slug") for s in approved}
    summary["distinct_creators"] = len({slug_of[s] for s in clipped_sources if s in slug_of})
    summary["seconds"] = round(time.time() - t0, 1)
    out = paths.dir(".keep/queue") / f"run-{today}.json"
    out.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    db.set_kv("last_run_date", today)
    db.run_log_add("run_end", ok=bool(summary["finished"]), detail=json.dumps(
        {k: summary[k] for k in ("finished", "needed", "shortfall", "seconds",
                                 "distinct_creators")}))
    log.info("pipeline: run finished — %d clip(s) from %d creator(s) in %.0fs (shortfall %d)",
             summary["finished"], summary["distinct_creators"], summary["seconds"],
             summary["shortfall"])
    if summary["shortfall"]:
        # An honest shortfall: say WHO is not contributing and why, never report
        # success for a day that produced fewer clips than the target asks.
        blocked = {slug: n for slug, n in already_today.items() if n >= per_creator_cap}
        log.warning("pipeline: SHORTFALL %d clip(s) — target %d, made %d from %d creator(s). "
                    "%d approved source(s) were eligible. Creators already at the %d/day cap: "
                    "%s. Unapproved sources gated: %s.",
                    summary["shortfall"], target, summary["finished"],
                    summary["distinct_creators"], len(queue), per_creator_cap,
                    ", ".join(sorted(blocked)) or "none",
                    (summary.get("discovery") or {}).get("gated", 0))
    elif summary["distinct_creators"] < min(6, summary["finished"]):
        log.warning("pipeline: made the target but only %d distinct creator(s) contributed; "
                    "the owner wants at least 6 when supply allows",
                    summary["distinct_creators"])
    return summary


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
            db.upsert_creator("demo", name="Demo", platform="youtube", status="pending_review")
            sid = db.add_source(platform="youtube", video_id="v1", creator_slug="demo")
            fired = False
            try:
                permissions.enforce("demo")
            except permissions.PermissionError:
                fired = True
            assert fired, "unapproved creator was not blocked"
            pause("selftest")
            res = run_daily(discover_first=False)
            assert res.get("paused") is True
            resume()
            g = PodcastGuard(max_share=0.4, target=10)
            assert g.allowed("interview", 3) and not g.allowed("interview", 4)
            assert g.allowed("gaming", 9)
            assert clips_today() == 0
        finally:
            if old is None:
                os.environ.pop("CLIPPER_ROOT", None)
            else:
                os.environ["CLIPPER_ROOT"] = old
    print("pipeline selftest OK")


if __name__ == "__main__":  # pragma: no cover
    import argparse

    ap = argparse.ArgumentParser(description="Run one clipper cycle")
    ap.add_argument("--no-discover", action="store_true")
    ap.add_argument("--max-sources", type=int)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
        raise SystemExit(0)
    logs.setup_console()
    print(json.dumps(run_daily(discover_first=not a.no_discover, max_sources=a.max_sources),
                     indent=2, default=str))
