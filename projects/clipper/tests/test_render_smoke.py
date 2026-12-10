"""Render actual platform files with synthetic source media and timed words."""
import pytest

from cg.render import probe_media, render_clip
from conftest import requires_ffmpeg, words_from_text


@requires_ffmpeg
@pytest.mark.slow
def test_render_produces_vertical_platform_files(synthetic_video, tmp_path):
    result = render_clip(
        synthetic_video,
        "fixture",
        0,
        3.5,
        words=words_from_text("This synthetic clip has timed words for captions"),
        out_dir=tmp_path / "output with spaces",
        look="crop_fill",
    )

    assert set(result.files) == {"youtube", "insta"}
    assert result.caption_cards > 0
    assert "Dialogue:" in result.captions_ass.read_text(encoding="utf-8")

    for files in result.files.values():
        thumbnail = files["thumbnail"]
        assert thumbnail.is_file() and thumbnail.stat().st_size > 0
        media = probe_media(files["video"])
        video = media["video"]
        assert (video["codec"], video["width"], video["height"], video["fps"]) == (
            "h264", 1080, 1920, 30,
        )
        assert media["audio"]["codec"] == "aac"
        assert media["duration_s"] == pytest.approx(3.5, abs=0.1)
