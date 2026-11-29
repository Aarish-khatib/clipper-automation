"""Single source of truth for every path in the project.

The project root is the engineering checkout (this file lives at
``<root>/projects/clipper/scripts/cg/paths.py``).  All runtime data lives under
``<root>/projects/clipper``.  Tests (and scratch runs) can redirect everything by
setting the ``CLIPPER_ROOT`` environment variable *before* calling anything::

    CLIPPER_ROOT=/tmp/cgtest python -m cg.db --selftest

The variable is read on every call (never cached at import) so a test can
monkeypatch ``os.environ`` between assertions.
"""
from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

__all__ = [
    "root", "data", "dir", "ensure", "processing_dir", "source_dir", "db_path",
    "SUBDIRS", "PLATFORMS", "KINDS", "export_dir", "export_batch",
]

#: Platforms clips are exported for. The owner uploads to both, by hand.
PLATFORMS: tuple[str, ...] = ("youtube", "insta")

#: What lives inside one creator's export folder.
KINDS: tuple[str, ...] = ("videos", "metadata", "thumbnails")

#: Sub-folders of ``projects/clipper`` mandated by the project owner.
#:
#: Exports are grouped **by upload day, then by creator**: the owner uploads one
#: day at a time, so ``youtube/2026-10/day-07/<creator>/`` holds exactly that
#: day's clips for that creator (videos + metadata + thumbnails together) --
#: created on demand by :func:`export_dir`; the date/creator levels are not in
#: this static list.
#:
#: Everything the owner never opens (downloaded source media, render scratch, the
#: whisper models) lives under one hidden ``.keep/`` folder so the tree he browses
#: stays small: the platform folders, the docs, and the code.
SUBDIRS: tuple[str, ...] = (
    "youtube", "insta",
    ".keep", ".keep/sources", ".keep/processing", ".keep/queue", ".keep/archive",
    "logs", "config", "database", "scripts", ".keep/models", "reports",
)

#: Human-facing name of each machine folder, for README/report printing.
HIDDEN_FOLDERS: dict[str, str] = {
    ".keep/sources": "downloaded source videos + transcripts",
    ".keep/processing": "render scratch (safe to delete any time)",
    ".keep/models": "whisper speech models (re-downloadable)",
    ".keep/queue": "machine-readable queue state",
    ".keep/archive": "clips moved out of the upload folders by retention",
}


def root() -> Path:
    """Absolute project root (the folder holding ``PROJECT-SPEC.md``)."""
    override = os.environ.get("CLIPPER_ROOT")
    if override:
        p = Path(override).expanduser().resolve()
        # An override points at a *project root*, exactly like the real one.
        return p
    # scripts/cg/paths.py -> [0]=cg [1]=scripts [2]=clipper [3]=projects [4]=root
    return Path(__file__).resolve().parents[4]


def data() -> Path:
    """The ``projects/clipper`` data root."""
    return root() / "projects" / "clipper"


def dir(name: str) -> Path:
    """Return one of the known sub-folders (``"youtube/videos"``, ``"logs"`` ...).

    Unknown names are rejected so typos cannot silently create stray folders.
    """
    key = name.strip("/").replace("\\", "/")
    if key not in SUBDIRS:
        raise KeyError(f"unknown project folder {name!r}; known: {', '.join(SUBDIRS)}")
    return data() / key


def ensure() -> Path:
    """Create every mandated folder (idempotent) and return the data root."""
    base = data()
    for sub in SUBDIRS:
        (base / sub).mkdir(parents=True, exist_ok=True)
    return base


def export_dir(platform: str, creator_slug: str, kind: str,
               created_at: str | datetime | None = None) -> Path:
    """``<platform>/<YYYY-MM>/day-NN/<creator>/<kind>/`` — one day's upload batch.

    The owner uploads a day at a time, so every clip lands under the day it was
    made: open ``youtube/2026-10/day-07/`` and you have exactly that day's
    creators, each holding its videos, metadata and thumbnails. The month level
    keeps a month of days navigable instead of one flat list of 30 folders.

    ``kind`` is ``videos``, ``metadata`` or ``thumbnails``. ``created_at`` is the
    clip's ISO timestamp (defaults to now); both names are validated so a typo or
    a path fragment raises instead of creating a stray folder.
    """
    if platform not in PLATFORMS:
        raise KeyError(f"unknown platform {platform!r}; known: {', '.join(PLATFORMS)}")
    if kind not in KINDS:
        raise KeyError(f"unknown export kind {kind!r}; known: {', '.join(KINDS)}")
    slug = (creator_slug or "").strip()
    if not slug or slug in (".", "..") or any(ch in slug for ch in '/\\:*?"<>|'):
        raise ValueError(f"invalid creator slug {creator_slug!r}")
    month, day = export_batch(created_at)
    p = dir(platform) / month / day / slug / kind
    p.mkdir(parents=True, exist_ok=True)
    return p


def export_batch(created_at: str | datetime | None = None) -> tuple[str, str]:
    """``("YYYY-MM", "day-NN")`` for a clip timestamp, in the configured timezone.

    Day numbers are 1-based and zero-padded so the folders sort chronologically
    in Explorer: ``day-01`` … ``day-31``.
    """
    from . import settings  # local import: settings does not import paths

    tz = settings.tzinfo()
    if created_at is None:
        when = datetime.now(tz)
    elif isinstance(created_at, datetime):
        when = created_at if created_at.tzinfo else created_at.replace(tzinfo=tz)
    else:
        try:
            when = datetime.fromisoformat(str(created_at))
        except ValueError:
            when = datetime.now(tz)
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
    when = when.astimezone(tz)
    return when.strftime("%Y-%m"), f"day-{when.day:02d}"


def processing_dir(job_id: str) -> Path:
    """Scratch folder for one clip / job."""
    p = dir(".keep/processing") / str(job_id)
    p.mkdir(parents=True, exist_ok=True)
    return p


def source_dir(creator_slug: str, video_id: str) -> Path:
    """``sources/<creator_slug>/<video_id>/`` (not created here)."""
    return dir(".keep/sources") / creator_slug / video_id


def db_path() -> Path:
    return dir("database") / "clipper.db"


def _selftest() -> None:  # pragma: no cover - manual check
    r = root()
    assert (r / "PROJECT-SPEC.md").exists(), f"root() resolved to {r}, spec missing"
    assert data() == r / "projects" / "clipper"
    assert dir("youtube") == data() / "youtube"
    try:
        dir("youtube/videos")          # type: ignore[arg-type]
    except KeyError:
        pass
    else:  # pragma: no cover - per-creator folders are not static
        raise AssertionError("static per-platform file folders should be gone")
    try:
        dir("nope")
    except KeyError:
        pass
    else:  # pragma: no cover
        raise AssertionError("unknown folder accepted")
    for bad in ("..", "a/b", "", "x:y"):
        try:
            export_dir("youtube", bad, "videos")
        except (ValueError, KeyError):
            pass
        else:  # pragma: no cover
            raise AssertionError(f"invalid creator slug accepted: {bad!r}")
    try:
        export_dir("tiktok", "mrbeast", "videos")
    except KeyError:
        pass
    else:  # pragma: no cover
        raise AssertionError("unknown platform accepted")
    # the day a clip belongs to is the LOCAL day it was made, zero-padded
    assert export_batch("2026-10-24T20:30:00+00:00") == ("2026-10", "day-25")
    assert export_batch("2026-10-05T04:00:00+00:00") == ("2026-10", "day-05")
    assert export_batch("not a date")[1].startswith("day-")
    old = os.environ.get("CLIPPER_ROOT")
    os.environ["CLIPPER_ROOT"] = str(Path.home() / "_cg_override")
    try:
        assert root().name == "_cg_override"
    finally:
        if old is None:
            del os.environ["CLIPPER_ROOT"]
        else:
            os.environ["CLIPPER_ROOT"] = old
    print("paths selftest OK:", r)


if __name__ == "__main__":  # pragma: no cover
    _selftest()
