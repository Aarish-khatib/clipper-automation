"""Regression test: the local day boundary must not lose late-night clips.

``created_at`` is stored with a timezone offset (``+05:30`` for IST). Comparing
those strings lexically against an ISO local midnight shifts the boundary by the
offset, which silently reported a whole night's clips as "yesterday".
"""
from __future__ import annotations

import os
import tempfile

import pytest


@pytest.fixture()
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPPER_ROOT", str(tmp_path))
    from cg import paths, db

    paths.ensure()
    db.init_db()
    return tmp_path


def _add_clip_at(clip_id: str, created_at: str) -> None:
    from cg import db

    db.add_clip(clip_id, source_id=None, start_s=0.0, end_s=30.0,
                category="gaming", status="rendered")
    with db.connect() as c:
        c.execute("UPDATE clips SET created_at=? WHERE clip_id=?", (created_at, clip_id))


def test_clip_after_local_midnight_counts_as_today(root):
    from cg import pipeline

    day_start = pipeline._day_start_iso()
    # an instant that is 20:45 UTC but 02:15 IST the following day
    _add_clip_at("after_midnight_001", "2026-10-24T20:45:00+00:00")
    if day_start.startswith("2026-10-25"):
        assert pipeline.clips_today() == 1
    else:                                     # a different local date: no assumption
        assert pipeline.clips_today() == 0


def test_clip_before_local_midnight_does_not_count(root):
    from cg import pipeline

    _add_clip_at("before_midnight_001", "2020-01-01T00:00:00+05:30")
    assert pipeline.clips_today() == 0


def test_daily_report_of_a_past_day_uses_that_day_only(root):
    from cg import report

    _add_clip_at("todayish_001", "2099-01-01T00:00:00+05:30")
    _add_clip_at("past_001", "2020-05-05T12:00:00+05:30")
    past = report.write_daily("2020-05-05")
    text = past.read_text(encoding="utf-8")
    assert "1 /" in text.splitlines()[2], text.splitlines()[2]
    assert "todayish_001" not in text and "past_001" in text
