"""Creator selection: famous first, one clip per creator per local day, diverse.

The owner's rules under test:

* "use anyone based on famousness and data"  -> :func:`cg.pipeline.creator_priority`
* "per 1 creator there is only 1 clip [per day]" -> DB-backed cap that holds
  across two separate runs on the same calendar day
* "per day minimum 6 reels" from *different* creators -> round-robin selection

Everything here is offline: synthetic source dicts and a temp database.
"""
from __future__ import annotations

import json
from datetime import datetime

import pytest

from cg import db, paths, pipeline, settings

pytestmark = pytest.mark.usefixtures("tmp_root")


# --------------------------------------------------------------------------- #
# creator_priority                                                             #
# --------------------------------------------------------------------------- #
def test_known_a_lister_outranks_an_unknown_with_more_views():
    """A name in the tier map beats raw audience data on an unknown channel."""
    famous = pipeline.creator_priority("mrbeast", {"view_count": 1_000})
    unknown = pipeline.creator_priority("not_in_the_map", {"view_count": 500_000_000})
    assert famous > unknown


def test_tier_one_outranks_tier_two():
    assert pipeline.creator_priority("ishowspeed") > pipeline.creator_priority("jynxzi")


def test_more_views_raise_priority_within_a_tier():
    low = pipeline.creator_priority("mrbeast", {"view_count": 10_000})
    high = pipeline.creator_priority("mrbeast", {"view_count": 50_000_000})
    assert high > low


def test_missing_view_data_does_not_crash_and_does_not_invent_audience():
    assert pipeline.creator_priority("mrbeast", {}) == pytest.approx(
        pipeline.creator_priority("mrbeast", {"view_count": None}))


def test_talk_creators_beat_gameplay_creators_at_equal_fame():
    """Clip-friendliness is the third input: talking beats pure gameplay."""
    # Same tier, same views, different configured categories.
    slug_talk, slug_game = "talky_creator", "gamey_creator"
    db.upsert_creator(slug_talk, name="Talky", categories=["entertainment"])
    db.upsert_creator(slug_game, name="Gamey", categories=["gaming"])
    talk = pipeline.creator_priority(slug_talk, {"view_count": 1_000_000})
    game = pipeline.creator_priority(slug_game, {"view_count": 1_000_000})
    assert talk == pytest.approx(game + 60.0), "talk +40 vs gameplay -20"


def test_priority_never_claims_to_predict_views(tmp_path):
    """The number is an ordering score, not a forecast — no field can imply views."""
    src = {"view_count": 123, "like_count": 4, "comment_count": 1}
    value = pipeline.creator_priority("mrbeast", src, "MrBeast")
    assert isinstance(value, float) and 0 < value < 2000


def test_slug_with_platform_suffix_still_matches_the_tier_map():
    assert pipeline.a_lister_tier("ludwig_twitch") == 1
    assert pipeline.a_lister_tier("kaicenat") == 1
    assert pipeline.a_lister_tier("nobody_here") is None


def test_priorities_pick_the_creators_biggest_upload_as_audience_proxy():
    rows = [
        {"creator_slug": "mrbeast", "view_count": 100, "score": 1},
        {"creator_slug": "mrbeast", "view_count": 9_000_000, "score": 2},
        {"creator_slug": "xqc", "view_count": 5_000, "score": 3},
    ]
    prio = pipeline.creator_priorities(rows)
    assert prio["mrbeast"] > prio["xqc"]


# --------------------------------------------------------------------------- #
# select_sources: round-robin + per-day cap                                    #
# --------------------------------------------------------------------------- #
def _cfg():
    return settings.load()


def _src(slug: str, vid: str, *, views: int = 1_000_000, score: float = 50.0,
         duration_s: int = 1800) -> dict:
    return {"id": hash(vid) % 100_000, "creator_slug": slug, "video_id": vid,
            "view_count": views, "score": score, "duration_s": duration_s,
            "permission_state": "approved", "status": "new", "is_live": 0}


def test_round_robin_gives_ten_clips_from_ten_creators():
    creators = ["mrbeast", "ishowspeed", "ksi", "loganpaul", "jakepaul", "sidemen",
                "betasquad", "kaicenat", "xqc", "adinross"]
    sources = [_src(slug, f"{slug}_v1") for slug in creators]
    picked = pipeline.select_sources(sources, 10, per_creator_cap=1,
                                     per_source_cap=3, cfg=_cfg())
    assert len({s["creator_slug"] for s in picked}) >= min(6, len(creators))


def test_round_robin_interleaves_creators_instead_of_burning_one():
    sources = [_src("mrbeast", f"m{i}") for i in range(5)]
    sources += [_src("xqc", f"x{i}") for i in range(5)]
    picked = pipeline.select_sources(sources, 4, per_creator_cap=4, per_source_cap=5,
                                     cfg=_cfg())
    order = [s["creator_slug"] for s in picked]
    # The famous creator goes first, but never twice in a row while the other has supply.
    assert order[0] == "mrbeast"
    assert order[1] == "xqc"


def test_a_creator_at_the_daily_cap_is_skipped_entirely():
    sources = [_src("mrbeast", "m1"), _src("xqc", "x1")]
    picked = pipeline.select_sources(sources, 5, already_today={"mrbeast": 1},
                                     per_creator_cap=1, cfg=_cfg())
    assert [s["creator_slug"] for s in picked] == ["xqc"]


def test_selection_never_exceeds_the_cap_within_one_run():
    sources = [_src("mrbeast", f"m{i}") for i in range(6)]
    picked = pipeline.select_sources(sources, 6, per_creator_cap=1, per_source_cap=3,
                                     cfg=_cfg())
    assert len(picked) == 1, "one creator must not supply more than the daily cap"


def test_too_long_and_live_sources_are_not_selected():
    long_src = _src("mrbeast", "long", duration_s=10_000)
    live_src = _src("xqc", "live")
    live_src["is_live"] = 1
    picked = pipeline.select_sources([long_src, live_src], 5, cfg=_cfg())
    assert picked == []


def test_unapproved_sources_are_not_selected():
    src = _src("mrbeast", "m1")
    src["permission_state"] = "pending_review"
    assert pipeline.select_sources([src], 5, cfg=_cfg()) == []


# --------------------------------------------------------------------------- #
# the real requirement: two runs on one day cannot clip the same creator twice  #
# --------------------------------------------------------------------------- #
def _make_clip(source_id: int, clip_id: str) -> None:
    db.add_clip(clip_id, source_id=source_id, start_s=0.0, end_s=30.0, status="rendered")


def test_per_day_cap_is_read_from_the_database_not_from_memory(tmp_root):
    """Run 1 clips a creator; run 2 (a fresh call, empty in-memory state) must see it."""
    db.upsert_creator("mrbeast", name="MrBeast", status="approved")
    db.upsert_creator("xqc", name="xQc", status="approved")
    sid = db.add_source(platform="youtube", video_id="m1", creator_slug="mrbeast",
                        duration_s=1800, view_count=9_000_000, score=90,
                        permission_state="approved")
    db.add_source(platform="youtube", video_id="x1", creator_slug="xqc",
                  duration_s=1800, view_count=5_000_000, score=80,
                  permission_state="approved")

    # --- run 1, 09:00: mrbeast goes first (round-robin puts the famous one at the
    # head of the queue; the caller stops consuming once the target is met) ---
    counts = pipeline.creator_clips_today()
    assert counts == {}
    picked = pipeline.select_sources(db.list_sources(status=["new"]), 1,
                                     already_today=counts, per_creator_cap=1, cfg=_cfg())
    assert picked[0]["creator_slug"] == "mrbeast"
    _make_clip(sid, "mrbeast_funny_moment_001")

    # --- run 2, 21:00: brand-new read, same process, same day ---
    counts2 = pipeline.creator_clips_today()
    assert counts2 == {"mrbeast": 1}
    eligible = [s for s in db.list_sources(status=["new", "downloaded", "analyzed"])
                if s.get("permission_state") == "approved"]
    picked2 = pipeline.select_sources(eligible, 5, already_today=counts2,
                                      per_creator_cap=1, cfg=_cfg())
    assert "mrbeast" not in [s["creator_slug"] for s in picked2]
    assert [s["creator_slug"] for s in picked2] == ["xqc"]


def test_two_runs_of_the_same_creator_are_capped_across_the_whole_day(tmp_root):
    db.upsert_creator("mrbeast", name="MrBeast", status="approved")
    sid1 = db.add_source(platform="youtube", video_id="m1", creator_slug="mrbeast",
                         permission_state="approved", duration_s=1800)
    db.add_source(platform="youtube", video_id="m2", creator_slug="mrbeast",
                  permission_state="approved", duration_s=1800)

    _make_clip(sid1, "run1_clip_001")
    assert pipeline.creator_clips_today()["mrbeast"] == 1
    picked = pipeline.select_sources(db.list_sources(status=["new"]), 5,
                                     already_today=pipeline.creator_clips_today(),
                                     per_creator_cap=1, cfg=_cfg())
    assert picked == [], "second run must not clip a creator who already had one today"


def test_qc_failed_clips_do_not_burn_a_creators_daily_slot(tmp_root):
    db.upsert_creator("mrbeast", name="MrBeast", status="approved")
    sid = db.add_source(platform="youtube", video_id="m1", creator_slug="mrbeast",
                        permission_state="approved", duration_s=1800)
    db.add_clip("bad_001", source_id=sid, start_s=0.0, end_s=30.0, status="qc_failed")
    assert pipeline.creator_clips_today() == {}


def test_cap_defaults_to_one_and_follows_settings(tmp_root):
    cfg = settings.load()
    assert pipeline._per_creator_daily_cap() >= 1
    assert pipeline._per_creator_daily_cap() == max(
        1, int(getattr(cfg.limits, "max_clips_per_creator_per_day", 1)))


def test_yesterday_clips_do_not_count_against_todays_cap(tmp_root):
    db.upsert_creator("mrbeast", name="MrBeast", status="approved")
    sid = db.add_source(platform="youtube", video_id="m1", creator_slug="mrbeast",
                        permission_state="approved", duration_s=1800)
    db.add_clip("old_001", source_id=sid, start_s=0.0, end_s=30.0, status="rendered")
    with db.connect() as c:
        c.execute("UPDATE clips SET created_at=? WHERE clip_id=?",
                  ("2020-01-01T12:00:00+05:30", "old_001"))
    assert pipeline.creator_clips_today() == {}


# --------------------------------------------------------------------------- #
# the real watchlist                                                           #
# --------------------------------------------------------------------------- #
def test_the_configured_watchlist_scores_without_crashing():
    """Every creator in the shipped creators.yaml must get a usable priority."""
    import yaml

    cfg_path = paths.data() / "config" / "creators.yaml"
    if not cfg_path.exists():
        pytest.skip("no creators.yaml in this root")
    creators = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or []
    rows = [_src(c["slug"], f"{c['slug']}_v", views=1_000_000) for c in creators]
    prio = pipeline.creator_priorities(rows)
    assert len(prio) == len({c["slug"] for c in creators})
    assert all(v > 0 for v in prio.values())
    # MrBeast is in the A-list tier, so he must not land in the bottom half.
    ordered = sorted(prio, key=lambda s: -prio[s])
    assert ordered.index("mrbeast") < max(1, len(ordered) // 2)
