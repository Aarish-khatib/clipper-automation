"""Shared fixtures: hermetic CLIPPER_ROOT, synthetic media, grounded transcripts.

Every test gets a throw-away project root; nothing is written into the real
``projects/clipper`` folders and nothing touches the network.
"""
from __future__ import annotations

import functools
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from cg import db, paths, permissions, settings  # noqa: E402

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")

requires_ffmpeg = pytest.mark.skipif(not (FFMPEG and FFPROBE), reason="ffmpeg/ffprobe not on PATH")


def run_ffmpeg(args: list[str]) -> None:
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", *args],
                   check=True, capture_output=True, timeout=300)


def _reset_module_state() -> None:
    """Drop per-process caches that point at a previous temp root."""
    settings._cache = None
    settings._cache_mtime = None
    permissions._cache = None
    # re-point the module constants (they are resolved once at import)
    permissions.CREATORS_PATH = paths.data() / "config" / "creators.yaml"
    settings.CONFIG_PATH = paths.data() / "config" / "settings.yaml"


@pytest.fixture
def tmp_root(tmp_path, monkeypatch):
    """Fresh project root per test: env var + folder layout + empty database.

    The folder layout is created by hand (NOT via ``paths.ensure()``) because
    ``ensure()`` copies this project's real ``config/*.yaml`` into the temp root —
    tests must never see the real creator allowlist.
    """
    monkeypatch.setenv("CLIPPER_ROOT", str(tmp_path))
    for sub in paths.SUBDIRS:
        (tmp_path / "projects" / "clipper" / sub).mkdir(parents=True, exist_ok=True)
    _reset_module_state()
    paths.ensure()
    db.init_db()
    yield tmp_path
    monkeypatch.delenv("CLIPPER_ROOT", raising=False)
    _reset_module_state()


@functools.lru_cache(maxsize=1)
def _synthetic_source_once() -> str:
    """Build the 8 s 1280x720 testsrc2 + 440 Hz sine source exactly once."""
    out_dir = Path(os.environ.get("TEMP", "/tmp")) / "cg_pytest_media"
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "synthetic_source.mp4"
    if not target.exists():
        run_ffmpeg([
            "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30:duration=8",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=8",
            "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ac", "2", "-ar", "48000", "-shortest",
            str(target),
        ])
    return str(target)


@pytest.fixture
def synthetic_video(tmp_root) -> Path:
    """Copy of the synthetic speech-free source video inside the temp root."""
    if not (FFMPEG and FFPROBE):
        pytest.skip("ffmpeg/ffprobe not on PATH")
    dst = tmp_root / "synthetic_source.mp4"
    shutil.copy2(_synthetic_source_once(), dst)
    return dst


SCRIPT = (
    "So we are going for the record again and I am not stopping. "
    "I have been stuck on this exact room for like three hours. "
    "Okay the first jump is clean and the second jump is clean too. "
    "No way, the hitbox clipped me and that is actually so unfair. "
    "I was one frame away from the record and the game just said no. "
    "Chat, tell me that was not the worst thing you have ever seen."
)


def words_from_text(text: str, start: float = 0.0, per_word: float = 0.32,
                    gap: float = 0.0) -> list[dict]:
    """Evenly timed word list in the shape ``cg.analyze`` produces."""
    out: list[dict] = []
    t = start
    for tok in text.split():
        out.append({"start": round(t, 3), "end": round(t + per_word, 3), "word": tok,
                    "prob": 0.95})
        t += per_word + gap
    return out


def transcript_dict(text: str = SCRIPT, start: float = 0.0) -> dict:
    words = words_from_text(text, start)
    return {"language": "en", "words": words,
            "segments": [{"start": words[0]["start"], "end": words[-1]["end"], "text": text}]}


@pytest.fixture
def fake_transcript() -> dict:
    return transcript_dict()


def write_creators(items: list[dict]) -> None:
    """Replace config/creators.yaml with synthetic entries (no real creators)."""
    import yaml

    p = paths.dir("config") / "creators.yaml"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(items, sort_keys=False), encoding="utf-8")
    permissions._cache = None


@pytest.fixture
def approved_creator() -> dict:
    """One approved synthetic creator, written to the temp creators.yaml."""
    item = {
        "slug": "example_streamer", "name": "ExampleStreamer", "platform": "youtube",
        "channel": "@example", "status": "approved",
        "permission": {"evidence_url": "https://example.org/example_streamer/clip-policy",
                       "terms": "clip channels may repost with credit and link",
                       "credit_text": "Video by ExampleStreamer",
                       "credit_link_required": True},
        "categories": ["gaming"], "notes": "",
    }
    write_creators([item])
    return item
