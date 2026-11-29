"""yt-dlp based source discovery.

Finds recently published long-form videos for every creator listed in
``config/creators.yaml`` and records them in the ``sources`` table.

Design notes
------------
* Listing uses yt-dlp's *flat* extraction (1 network round-trip per channel,
  no per-video metadata) and enriches only the top few candidates, so a run
  over ~30 creators stays cheap.
* Every channel call runs in a worker thread with a hard timeout: a single
  hung channel can never stall the whole run.
* Twitch: VODs are download-restricted and Twitch has no free official VOD
  API, so ``platform: twitch`` creators are best served through their own
  YouTube channels (add those handles to creators.yaml).  The code still
  *tries* ``twitch.tv/<login>/videos`` and reports the failure honestly.
* Rights: a discovered video is only queued for processing when
  :mod:`cg.permissions` approves its creator.  Everything else is written to
  ``queue/review-YYYY-MM-DD.json`` and left alone.

The score (0-100, ``heuristic_potential``) combines recency, view velocity,
engagement, duration suitability and the creator's past performance.  It is a
*heuristic ordering*, not a prediction of future views.
"""
from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Iterable

from . import db, logs, paths, permissions, settings
from .permissions import Creator

log = logs.get_logger("discover")

__all__ = ["run", "score_candidate", "YTDLP_BASE_OPTS", "FlatItem", "Candidate"]

#: yt-dlp options shared by listing and enrichment.
YTDLP_BASE_OPTS: dict[str, Any] = {
    "quiet": True,
    "no_warnings": True,
    "skip_download": True,
    "noprogress": True,
    "retries": 2,
    "socket_timeout": 20,
    "extractor_retries": 1,
    "ignoreerrors": True,
    "noplaylist": True,
}

CHANNEL_TIMEOUT_S = 75
ENRICH_TIMEOUT_S = 45
ENRICH_TOP_N = 10
THROTTLE_S = 1.5
BOT_CHECK_MARKERS = (
    "sign in to confirm you're not a bot",
    "sign in to confirm you’re not a bot",
    "confirm your age",
    "http error 403",
    "http error 429",
    "too many requests",
)


# --------------------------------------------------------------------------- #
# lightweight data holders                                                     #
# --------------------------------------------------------------------------- #
@dataclass(slots=True)
class FlatItem:
    video_id: str
    title: str = ""
    duration: float | None = None
    view_count: int | None = None
    url: str = ""
    is_live: bool = False


@dataclass(slots=True)
class Candidate:
    item: FlatItem
    enrich: dict[str, Any]
    score: float
    components: dict[str, float]


# --------------------------------------------------------------------------- #
# yt-dlp plumbing                                                              #
# --------------------------------------------------------------------------- #
def _list_channel(url: str, items: int = 15) -> list[FlatItem]:
    """Flat listing of a channel page. Returns [] on any failure (logged)."""
    import yt_dlp

    opts = dict(YTDLP_BASE_OPTS)
    opts.update({"extract_flat": "in_playlist", "playlist_items": f"1-{items}"})
    out: list[FlatItem] = []
    err: list[BaseException] = []

    def _work() -> None:
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=False) or {}
            for e in info.get("entries") or []:
                if not e or not e.get("id"):
                    continue
                dur = e.get("duration")
                live = (e.get("live_status") in {"is_live", "is_upcoming"}) or (
                    e.get("view_count") is None and e.get("live_status") is None
                    and e.get("duration") is None)
                out.append(FlatItem(
                    video_id=str(e["id"]),
                    title=e.get("title") or "",
                    duration=float(dur) if dur else None,
                    view_count=e.get("view_count"),
                    url=e.get("url") or f"https://www.youtube.com/watch?v={e['id']}",
                    is_live=bool(live and e.get("live_status") == "is_live"),
                ))
        except BaseException as exc:  # noqa: BLE001 - yt-dlp raises anything
            err.append(exc)

    t = threading.Thread(target=_work, daemon=True)
    t.start()
    t.join(CHANNEL_TIMEOUT_S)
    if t.is_alive():
        log.warning("discovery: %s timed out after %ss", url, CHANNEL_TIMEOUT_S)
        return []
    if err:
        msg = str(err[0])[:200]
        if any(m in msg.lower() for m in BOT_CHECK_MARKERS):
            log.warning("discovery: YouTube blocked the listing for %s (%s)", url, msg)
        else:
            log.warning("discovery: listing failed for %s: %s", url, msg)
        return []
    return out


def _extract(url: str) -> dict[str, Any] | None:
    """Full metadata for a single video (with timeout)."""
    import yt_dlp

    box: list[dict[str, Any] | None] = [None]

    def _work() -> None:
        try:
            with yt_dlp.YoutubeDL(dict(YTDLP_BASE_OPTS)) as ydl:
                box[0] = ydl.extract_info(url, download=False)
        except BaseException as exc:  # noqa: BLE001
            log.debug("discovery: enrich failed %s: %s", url, str(exc)[:200])

    t = threading.Thread(target=_work, daemon=True)
    t.start()
    t.join(ENRICH_TIMEOUT_S)
    return box[0]


def _meta_cache_dir() -> Path:
    p = paths.dir(".keep/sources") / "_meta"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _cached_meta(video_id: str) -> dict[str, Any] | None:
    p = _meta_cache_dir() / f"{video_id}.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except ValueError:
            return None
    return None


def _store_meta(video_id: str, data: dict[str, Any]) -> None:
    p = _meta_cache_dir() / f"{video_id}.json"
    keep = {k: data.get(k) for k in (
        "id", "title", "channel", "channel_id", "uploader", "upload_date", "timestamp",
        "duration", "view_count", "like_count", "comment_count", "live_status",
        "description", "webpage_url", "license", "categories", "was_live",
    )}
    p.write_text(json.dumps(keep, ensure_ascii=False, indent=1), encoding="utf-8")


# --------------------------------------------------------------------------- #
# scoring                                                                      #
# --------------------------------------------------------------------------- #
def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def _age_hours(published: datetime | None, now: datetime) -> float:
    if published is None:
        return 24.0 * 14  # unknown publish date: treat as old
    return max(0.0, (now - published).total_seconds() / 3600.0)


def _parse_published(upload_date: str | None, timestamp: float | None) -> datetime | None:
    if timestamp:
        return datetime.fromtimestamp(float(timestamp), settings.tzinfo())
    if upload_date and len(str(upload_date)) == 8:
        try:
            d = datetime.strptime(str(upload_date), "%Y%m%d")
            return d.replace(tzinfo=settings.tzinfo())
        except ValueError:
            return None
    return None


def score_candidate(views: int | None, likes: int | None, comments: int | None,
                    duration_s: float | None, published: datetime | None,
                    channel_prior: float | None = None,
                    now: datetime | None = None) -> tuple[float, dict[str, float]]:
    """Return ``(score_0_100, components_0_1)``. Pure function, unit-testable."""
    now = now or datetime.now(settings.tzinfo())
    age_h = _age_hours(published, now)
    # Recency: 72 h half-life.
    recency = _clamp(math.exp(-age_h / 72.0))
    # Velocity: views per hour on a log scale (1k/h ~= 0.5, 100k/h ~= 1.0).
    views = float(views or 0)
    vph = views / max(age_h, 1.0)
    velocity = _clamp((math.log10(max(vph, 1.0)) - 1.0) / 3.0)
    # Engagement rate, damped for tiny samples.
    er = ((float(likes or 0) + 2.0 * float(comments or 0)) / views) if views > 0 else 0.0
    engagement = _clamp((er / 0.08) ** 0.5) * _clamp(views / 50_000.0) ** 0.25
    # Duration: 15-120 min is the sweet spot for mining many self-contained moments.
    dur_min = (duration_s or 0) / 60.0
    if dur_min <= 0:
        duration_fit = 0.3
    elif 15 <= dur_min <= 120:
        duration_fit = 1.0
    elif dur_min < 15:
        duration_fit = _clamp(dur_min / 15.0)
    else:
        duration_fit = _clamp(1.0 - (dur_min - 120) / 240.0)
    prior = channel_prior if channel_prior is not None else 0.5

    comps = {
        "recency": round(recency, 4),
        "velocity": round(velocity, 4),
        "engagement": round(engagement, 4),
        "duration_fit": round(duration_fit, 4),
        "channel_prior": round(prior, 4),
    }
    weights = {"recency": 0.25, "velocity": 0.35, "engagement": 0.15,
               "duration_fit": 0.15, "channel_prior": 0.10}
    score = 100.0 * sum(comps[k] * w for k, w in weights.items())
    return round(score, 2), comps


def _channel_prior(slug: str) -> float | None:
    scores = [s["score"] for s in db.list_sources() if s.get("creator_slug") == slug
              and s.get("score") is not None and s.get("status") in {"analyzed", "downloaded"}
              and s.get("permission_state") == "approved"]
    if not scores:
        return None
    return _clamp(sum(scores[:20]) / len(scores[:20]) / 100.0, 0.0, 1.0)


# --------------------------------------------------------------------------- #
# filters                                                                      #
# --------------------------------------------------------------------------- #
def _passes_filters(item: FlatItem, meta: dict[str, Any], cfg: settings.SourcesCfg,
                    now: datetime) -> tuple[bool, str]:
    dur = meta.get("duration") or item.duration
    views = meta.get("view_count", item.view_count)
    pub = _parse_published(meta.get("upload_date"), meta.get("timestamp"))
    if item.is_live or meta.get("live_status") in {"is_live", "is_upcoming"}:
        if not cfg.include_livestreams:
            return False, "livestream skipped (include_livestreams=false)"
        return True, "livestream"
    if dur is None:
        return False, "unknown duration"
    if dur < 180 and not cfg.include_shorts:
        return False, "too short (Shorts)"
    if dur < cfg.min_duration_s:
        return False, f"shorter than {cfg.min_duration_s}s"
    if dur > cfg.max_duration_s:
        return False, f"longer than {cfg.max_duration_s}s"
    if pub is not None:
        if pub.date() < (now - timedelta(days=cfg.discovery_lookback_days)).date():
            return False, f"older than {cfg.discovery_lookback_days} days"
    elif meta.get("upload_date"):
        return False, "publish date unparseable"
    if views is not None and views < cfg.min_views:
        return False, f"under {cfg.min_views} views"
    return True, "ok"


# --------------------------------------------------------------------------- #
# main entry                                                                   #
# --------------------------------------------------------------------------- #
def _creator_channel_urls(c: Creator, include_streams: bool) -> list[str]:
    ch = (c.channel or "").strip()
    if c.platform == "youtube":
        if ch.startswith("http"):
            return [ch.rstrip("/")]
        if ch.startswith("@"):
            urls = [f"https://www.youtube.com/{ch}/videos"]
            if include_streams:
                urls.append(f"https://www.youtube.com/{ch}/streams")
            return urls
        return [f"https://www.youtube.com/channel/{ch}/videos"]
    if c.platform == "twitch":
        return [f"https://www.twitch.tv/{ch}/videos"]
    return []


def run(creator_slug: str | None = None, limit: int | None = None) -> dict[str, Any]:
    """Discover sources for one creator (or all). Returns a summary dict."""
    cfg = settings.load()
    now = datetime.now(settings.tzinfo())
    creators = permissions.load_creators()
    if creator_slug:
        creators = [c for c in creators if c.slug == creator_slug]
        if not creators:
            raise SystemExit(f"creator {creator_slug!r} not found in config/creators.yaml")
    else:
        creators = [c for c in creators if c.status != "disabled"]

    summary: dict[str, Any] = {"creators": 0, "listed": 0, "new": 0, "gated": 0,
                               "filtered": 0, "errors": [], "started": now.isoformat()}
    new_total = 0
    max_new = limit or cfg.sources.max_new_sources
    for c in creators:
        if new_total >= max_new:
            log.info("discovery: reached max_new_sources=%s, stopping", max_new)
            break
        summary["creators"] += 1
        allowed, state, reason = permissions.check(c)
        db.upsert_creator(c.slug, name=c.name, platform=c.platform, channel=c.channel,
                          status=c.status, evidence_url=c.evidence_url, terms=c.terms,
                          credit_text=c.credit_text,
                          credit_link_required=c.credit_link_required, expiry=c.expiry,
                          categories=c.categories)
        prior = _channel_prior(c.slug)
        items: list[FlatItem] = []
        for url in _creator_channel_urls(c, cfg.sources.include_livestreams):
            got = _list_channel(url)
            if not got and c.platform == "twitch":
                summary["errors"].append(
                    f"{c.slug}: Twitch VOD listing unavailable (VODs are download-restricted)")
                log.info("discovery: %s Twitch VODs unavailable; add the streamer's YouTube "
                         "channel to creators.yaml for usable sources", c.slug)
            items.extend(got)
            time.sleep(THROTTLE_S)
        # de-dup (streams page can repeat videos page entries)
        uniq: dict[str, FlatItem] = {}
        for it in items:
            uniq.setdefault(it.video_id, it)
        items = list(uniq.values())
        summary["listed"] += len(items)
        log.info("discovery: %s -> %d listed (permission=%s)", c.slug, len(items), state)

        fresh = [it for it in items if db.find_source("youtube" if c.platform == "youtube"
                                                      else c.platform, it.video_id) is None]
        candidates: list[Candidate] = []
        for it in fresh[:ENRICH_TOP_N]:
            meta = _cached_meta(it.video_id)
            if meta is None:
                meta = _extract(it.url) or {}
                if meta:
                    _store_meta(it.video_id, meta)
                    time.sleep(0.4)
            if not meta:
                meta = {"id": it.video_id, "title": it.title, "duration": it.duration,
                        "view_count": it.view_count}
            ok, why = _passes_filters(it, meta, cfg.sources, now)
            if not ok:
                summary["filtered"] += 1
                log.debug("discovery: skip %s (%s)", it.video_id, why)
                continue
            pub = _parse_published(meta.get("upload_date"), meta.get("timestamp"))
            score, comps = score_candidate(
                meta.get("view_count"), meta.get("like_count"), meta.get("comment_count"),
                meta.get("duration") or it.duration, pub, prior, now)
            candidates.append(Candidate(it, meta, score, comps))
        candidates.sort(key=lambda x: x.score, reverse=True)

        review_rows: list[dict[str, Any]] = []
        for cand in candidates:
            if new_total >= max_new:
                break
            meta = cand.enrich
            src_id = db.add_source(
                platform="youtube" if c.platform == "youtube" else c.platform,
                video_id=cand.item.video_id,
                creator_slug=c.slug,
                title=meta.get("title") or cand.item.title,
                url=meta.get("webpage_url") or cand.item.url,
                published_at=_iso_published(meta),
                duration_s=meta.get("duration") or cand.item.duration,
                view_count=meta.get("view_count"),
                like_count=meta.get("like_count"),
                comment_count=meta.get("comment_count"),
                score=cand.score,
                score_components=cand.components,
                permission_state=state,
                permission_reason=reason,
                status="new" if allowed else "skipped",
                is_live=bool(cand.item.is_live),
            )
            if allowed:
                summary["new"] += 1
                new_total += 1
                db.add_job("download", source_id=src_id, max_attempts=cfg.jobs.max_attempts)
            else:
                summary["gated"] += 1
                review_rows.append({
                    "platform": "youtube" if c.platform == "youtube" else c.platform,
                    "video_id": cand.item.video_id,
                    "creator_slug": c.slug,
                    "title": meta.get("title"),
                    "url": meta.get("webpage_url") or cand.item.url,
                    "permission_state": state,
                    "permission_reason": reason,
                })
        if review_rows:
            permissions.write_review_queue(review_rows)

    db.run_log_add("discover", finished_at=db.now_iso(), ok=True, detail=json.dumps(summary))
    log.info("discovery done: %s", {k: summary[k] for k in ("creators", "listed", "new", "gated",
                                                            "filtered")})
    return summary


def _iso_published(meta: dict[str, Any]) -> str | None:
    pub = _parse_published(meta.get("upload_date"), meta.get("timestamp"))
    return pub.isoformat() if pub else None


# --------------------------------------------------------------------------- #
# self check                                                                   #
# --------------------------------------------------------------------------- #
def _selftest() -> None:  # pragma: no cover
    now = datetime(2026, 10, 24, 12, tzinfo=settings.tzinfo())
    fresh_viral = score_candidate(2_000_000, 120_000, 9_000, 3600, now - timedelta(hours=6), now=now)
    old_weak = score_candidate(120_000, 3_000, 100, 480, now - timedelta(days=10), now=now)
    fresh_quiet = score_candidate(20_000, 500, 10, 900, now - timedelta(hours=2), now=now)
    assert fresh_viral[0] > old_weak[0], (fresh_viral, old_weak)
    assert fresh_viral[0] > fresh_quiet[0], (fresh_viral, fresh_quiet)
    assert 0 <= old_weak[0] <= 100 and 0 <= fresh_viral[0] <= 100
    assert set(fresh_viral[1]) == {"recency", "velocity", "engagement", "duration_fit",
                                   "channel_prior"}
    # filters
    cfg = settings.SourcesCfg()
    it = FlatItem("abc", duration=600)
    ok, _ = _passes_filters(it, {"duration": 600, "view_count": 500_000,
                                 "upload_date": now.strftime("%Y%m%d")}, cfg, now)
    assert ok, "valid video filtered out"
    assert not _passes_filters(it, {"duration": 600, "view_count": 1000,
                                    "upload_date": now.strftime("%Y%m%d")}, cfg, now)[0]
    assert not _passes_filters(it, {"duration": 120, "view_count": 5_000_000,
                                    "upload_date": now.strftime("%Y%m%d")}, cfg, now)[0]
    assert not _passes_filters(it, {"duration": 600, "view_count": 5_000_000,
                                    "upload_date": "20200101"}, cfg, now)[0]
    it_live = FlatItem("live", is_live=True)
    assert not _passes_filters(it_live, {"duration": 0, "view_count": 9_000_000}, cfg, now)[0]
    cfg.include_livestreams = True
    assert _passes_filters(it_live, {"duration": 0, "view_count": 9_000_000}, cfg, now)[0]
    # bot-check detection strings
    assert any(m in ("ERROR: [youtube] Sign in to confirm you're not a bot").lower()
               for m in BOT_CHECK_MARKERS)
    # channel urls
    c = Creator(slug="x", platform="youtube", channel="@Foo")
    urls = _creator_channel_urls(c, True)
    assert urls[0] == "https://www.youtube.com/@Foo/videos" and len(urls) == 2
    assert _creator_channel_urls(Creator(slug="t", platform="twitch", channel="bar"), False) == [
        "https://www.twitch.tv/bar/videos"]
    print("discover selftest OK")


if __name__ == "__main__":  # pragma: no cover
    import argparse

    ap = argparse.ArgumentParser(description="Discover candidate source videos")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--creator")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
    elif a.run:
        logs.setup_console()
        db.init_db()
        res = run(a.creator, a.limit)
        if a.json:
            print(json.dumps(res, indent=2, default=str))
        else:
            print(f"new={res['new']} gated={res['gated']} filtered={res['filtered']} "
                  f"errors={len(res['errors'])}")
    else:
        ap.print_help()
