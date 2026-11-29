"""Clip copy: the six required headings, per-platform ordering, timestamps, determinism."""
from __future__ import annotations

import re

import pytest

from cg import copywriter, permissions

SIX_HEADINGS = (
    "CLIP INFORMATION",
    "CLIP DESCRIPTION",
    "WHY THIS MOMENT IS INTERESTING",
    "YOUTUBE SHORTS",
    "INSTAGRAM REELS",
    "EDITORIAL NOTES",
)

TRANSCRIPT = {
    "language": "en",
    "words": [],
    "segments": [
        {"start": 12.5, "end": 16.0,
         "text": "No way, I actually made it through the last jump."},
        {"start": 16.0, "end": 20.0,
         "text": "That was insane, I cannot believe that worked at all."},
        {"start": 20.0, "end": 24.5,
         "text": "Chat, did you see that? That was the worst hitbox."},
        {"start": 24.5, "end": 30.0,
         "text": "I was one frame away and the game just said no."},
    ],
}

SOURCE = {"title": "Practising the hardest level", "url": "https://youtu.be/abc123",
          "platform": "youtube", "video_id": "abc123", "duration_s": 3600.0}
MOMENT = {"start_s": 12.5, "end_s": 30.0}
CREATOR = permissions.Creator(slug="example_streamer", name="ExampleStreamer",
                              status="approved", evidence_url="https://example.org/policy",
                              terms="repost with credit",
                              credit_text="Video by ExampleStreamer", categories=["gaming"])


@pytest.fixture
def copy(tmp_root):
    return copywriter.build_copy(MOMENT, TRANSCRIPT, SOURCE, CREATOR, "gaming",
                                 clip_id="example_streamer_hardest_level_001")


@pytest.fixture
def clip(tmp_root, copy):
    """The DB-shaped clip row ``render_txt`` reads (start/end, duration, ids)."""
    return {"clip_id": "example_streamer_hardest_level_001",
            "creator_name": "ExampleStreamer", "category": "gaming",
            "start_s": 12.5, "end_s": 30.0, "duration_s": 17.5,
            "source": {"title": SOURCE["title"], "url": SOURCE["url"]},
            "permission_status": "owner_attested", "qc_status": "qa PASS"}


@pytest.mark.parametrize("platform", ["youtube", "insta"])
def test_all_six_headings_present(clip, copy, platform):
    text = copywriter.render_txt(copy, clip, platform)
    for heading in SIX_HEADINGS:
        assert heading in text, (platform, heading)


def test_sections_keep_the_spec_order(clip, copy):
    """CLIP INFO -> DESCRIPTION -> WHY -> <platform sections> -> EDITORIAL NOTES.

    The two platform sections swap places per file, so only the fixed headings
    are asserted to be in fixed order; the pair is checked by the next two tests.
    """
    for platform, (first, second) in (("youtube", ("YOUTUBE SHORTS", "INSTAGRAM REELS")),
                                      ("insta", ("INSTAGRAM REELS", "YOUTUBE SHORTS"))):
        text = copywriter.render_txt(copy, clip, platform)
        fixed = ["CLIP INFORMATION", "CLIP DESCRIPTION", "WHY THIS MOMENT IS INTERESTING",
                 first, second, "EDITORIAL NOTES"]
        positions = [text.index(h) for h in fixed]
        assert positions == sorted(positions), (platform, dict(zip(fixed, positions)))


def test_youtube_file_lists_youtube_section_first(clip, copy):
    text = copywriter.render_txt(copy, clip, "youtube")
    assert text.index("YOUTUBE SHORTS") < text.index("INSTAGRAM REELS")


def test_insta_file_lists_instagram_section_first(clip, copy):
    text = copywriter.render_txt(copy, clip, "insta")
    assert text.index("INSTAGRAM REELS") < text.index("YOUTUBE SHORTS")


def test_both_files_carry_both_platform_sections(clip, copy):
    for platform in ("youtube", "insta"):
        text = copywriter.render_txt(copy, clip, platform)
        for heading in ("YOUTUBE SHORTS", "INSTAGRAM REELS"):
            assert heading in text, (platform, heading)


def test_platform_argument_accepts_aliases(clip, copy):
    assert copywriter.render_txt(copy, clip, "instagram") == copywriter.render_txt(copy, clip, "insta")
    assert copywriter.render_txt(copy, clip, "reels") == copywriter.render_txt(copy, clip, "insta")
    with pytest.raises(ValueError):
        copywriter.render_txt(copy, clip, "tiktok")


def test_timestamps_use_hh_mm_ss_milliseconds(clip, copy):
    text = copywriter.render_txt(copy, clip, "youtube")
    start = re.search(r"Source start timestamp:\s*(\S+)", text)
    end = re.search(r"Source end timestamp:\s*(\S+)", text)
    assert start and end
    for value, expected in ((start.group(1), "00:00:12.500"), (end.group(1), "00:00:30.000")):
        assert re.fullmatch(r"\d{2}:\d{2}:\d{2}\.\d{3}", value), value
        assert value == expected


@pytest.mark.parametrize("seconds,expected", [
    (0, "00:00:00.000"), (12.5, "00:00:12.500"), (59.999, "00:00:59.999"),
    (60, "00:01:00.000"), (3661.25, "01:01:01.250"), (36000.001, "10:00:00.001"),
])
def test_format_ts_examples(seconds, expected):
    assert copywriter.format_ts(seconds) == expected


def test_identical_input_gives_identical_output(tmp_root):
    a = copywriter.build_copy(MOMENT, TRANSCRIPT, SOURCE, CREATOR, "gaming",
                              clip_id="example_streamer_hardest_level_001")
    b = copywriter.build_copy(MOMENT, TRANSCRIPT, SOURCE, CREATOR, "gaming",
                              clip_id="example_streamer_hardest_level_001")
    assert a.to_dict() == b.to_dict()
    clip = {"clip_id": "example_streamer_hardest_level_001", "creator_name": "ExampleStreamer",
            "category": "gaming", "start_s": 12.5, "end_s": 30.0, "duration_s": 17.5,
            "source": SOURCE}
    for platform in ("youtube", "insta"):
        assert copywriter.render_txt(a, clip, platform) == copywriter.render_txt(b, clip, platform)


def test_copy_is_quote_faithful_to_the_transcript(clip, copy):
    """Nothing invented: a quoted line must come from the transcript or the title.

    The description may quote the source's published title (a verifiable fact);
    everything else in quotation marks has to be the speaker's own words.
    """
    transcript = " ".join(s["text"] for s in TRANSCRIPT["segments"]).lower()
    source_title = SOURCE["title"].lower()
    for field in (copy.description, copy.why_interesting, copy.notable_quote):
        for quoted in re.findall(r'"([^"]{12,})"', field or ""):
            words = [w for w in re.findall(r"[a-z']+", quoted.lower()) if len(w) > 3][:4]
            hits = sum(w in transcript for w in words)
            from_title = sum(w in source_title for w in words)
            assert max(hits, from_title) >= max(1, len(words) - 1), (
                f"looks invented: {quoted!r}")


def test_required_fields_are_filled(clip, copy):
    assert copy.yt_title and len(copy.yt_title) <= copywriter.MAX_YT_TITLE
    assert copy.yt_description and copy.insta_caption
    assert copy.attribution, "required attribution must never be empty"
    assert len(copy.insta_caption) <= copywriter.MAX_INSTA_CAPTION
    assert copy.topic_slug and re.fullmatch(r"[a-z0-9_]+", copy.topic_slug)


def test_permission_state_is_stated_in_the_file(clip, copy):
    text = copywriter.render_txt(copy, clip, "youtube")
    assert "Permission status:" in text
    assert "unknown" not in text.split("Permission status:")[1].splitlines()[0].lower()
