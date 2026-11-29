"""Caption sanitiser + the independent QA measurement pass on a synthetic clip."""
from __future__ import annotations

import subprocess

import pytest

from cg import guard, qa

try:                                        # conftest lives next to this module
    from conftest import FFMPEG, requires_ffmpeg
except ImportError:                         # pragma: no cover - standalone import
    import shutil

    FFMPEG = shutil.which("ffmpeg")
    requires_ffmpeg = pytest.mark.skipif(not FFMPEG, reason="ffmpeg not on PATH")


# --------------------------------------------------------------------------- #
# guard.safe_caption_text
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("raw,expected", [
    ("this is \U0001F680 insane \u2192 really", "this is insane really"),   # emoji + arrow
    ("\U0001D54F marks the spot", "marks the spot"),                       # astral math letter
    ("plain text stays put.", "plain text stays put."),
    ("emoji \u2764 only", "emoji only"),                                   # dingbat
    ("shapes \u25A0\u25CF here", "shapes here"),                           # geometric shapes
    ("combining \ufe0f marker", "combining marker"),                       # variation selector
    ("", ""),
])
def test_safe_caption_text_strips_unrenderable_glyphs(raw, expected):
    assert guard.safe_caption_text(raw) == expected


def test_safe_caption_text_removes_all_astral_characters():
    text = "a \U0001F600 b \U0001F3AE c \U00010348 d"
    cleaned = guard.safe_caption_text(text)
    assert all(ord(ch) < 0x10000 for ch in cleaned), "an astral codepoint survived"
    assert "a b c d" == cleaned


def test_safe_caption_text_collapses_leftover_whitespace():
    assert guard.safe_caption_text("  way   too    many \U0001F600  spaces  ") == \
        "way too many spaces"


def test_safe_caption_text_keeps_bmp_text_and_punctuation():
    text = "Don't stop — it's 50% faster, right? \"yes\""
    assert guard.safe_caption_text(text) == text


# --------------------------------------------------------------------------- #
# cg.qa end-to-end on a synthetic ffmpeg clip
# --------------------------------------------------------------------------- #
def _vertical_clip(path):
    """1080x1920 vertical clip with a caption band and a badge, like a real render."""
    fg_y = (1920 - 608) // 2
    graph = (
        "color=c=0x0E2A47:s=1080x1920:r=30,"
        "boxblur=40:2,format=yuv420p[bg];"
        "[0:v]scale=1080:608[fg];"
        f"[bg][fg]overlay=0:{fg_y}[a];"
        "color=c=black:s=1080x1920:r=30,format=gray,"
        "drawbox=x=90:y=1320:w=900:h=120:color=white:t=fill,"
        "drawbox=x=880:y=60:w=70:h=44:color=white:t=fill[g];"
        "[a][g]overlay=0:0,format=yuv420p[v]"
    )
    subprocess.run(
        [FFMPEG, "-y", "-v", "error",
         "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30",
         "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
         "-t", "3", "-filter_complex", graph, "-map", "[v]", "-map", "1:a",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-shortest", str(path)],
        check=True, capture_output=True, timeout=300)


@pytest.mark.slow
@requires_ffmpeg
def test_qa_returns_a_verdict_dict_on_a_synthetic_clip(tmp_root, tmp_path):
    clip = tmp_path / "vertical.mp4"
    _vertical_clip(clip)
    report = qa.analyse(clip)

    assert isinstance(report, dict)
    assert report["file"].endswith("vertical.mp4")
    verdict = report["verdict"]
    assert isinstance(verdict, dict)
    assert verdict["result"] in {"PASS", "FAIL"}
    assert isinstance(verdict["failed"], list)
    # the clip really is 1080x1920, so geometry must not be a complaint
    assert report["geometry"]["width"] == 1080
    assert report["geometry"]["height"] == 1920
    assert "geometry" not in verdict["failed"]
    # a real 3 s clip is not black: the measurement must agree
    assert report["black"]["black_fraction"] < 0.5
    for key in ("letterbox", "colour", "black", "captions", "badge"):
        assert isinstance(report[key], dict), key


@pytest.mark.slow
@requires_ffmpeg
def test_qa_fails_a_letterboxed_clip(tmp_path):
    """A 16:9 clip padded into 9:16 is exactly what the exporter must never emit."""
    letterboxed = tmp_path / "letterboxed.mp4"
    fg_y = (1920 - 608) // 2
    subprocess.run(
        [FFMPEG, "-y", "-v", "error",
         "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30",
         "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
         "-t", "2", "-filter_complex",
         f"[0:v]scale=1080:608,hue=s=0,pad=1080:1920:0:{fg_y}:black,format=yuv420p[v]",
         "-map", "[v]", "-map", "1:a", "-c:v", "libx264", "-preset", "veryfast",
         "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(letterboxed)],
        check=True, capture_output=True, timeout=300)
    report = qa.analyse(letterboxed)
    assert report["verdict"]["result"] == "FAIL"
    assert "letterboxed" in report["verdict"]["failed"]


@requires_ffmpeg
def test_qa_rejects_a_missing_file(tmp_path):
    with pytest.raises(SystemExit):
        qa.analyse(tmp_path / "does_not_exist.mp4")
