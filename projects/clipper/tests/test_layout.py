"""Folder tree, required project documents, and upload-folder filename hygiene."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from cg import paths

MP4_NAME_RE = re.compile(r"^[a-z0-9_]+\.mp4$")
PROJECT_DIR = Path(__file__).resolve().parents[1]          # .../projects/clipper

#: PROJECT-SPEC.md lives one level above the checkout, e.g.
#: ``<workspace>/PROJECT-SPEC.md`` next to ``<workspace>/projects/clipper``. Walk up
#: rather than hardcoding the depth so a relocated checkout still resolves.
SPEC = next((p / "PROJECT-SPEC.md" for p in PROJECT_DIR.parents
             if (p / "PROJECT-SPEC.md").is_file()), None)


def test_every_subdir_exists_under_a_temp_root(tmp_root):
    data = paths.data()
    assert data == tmp_root.resolve() / "projects" / "clipper"
    for sub in paths.SUBDIRS:
        assert (data / sub).is_dir(), f"missing folder: {sub}"


def test_export_roots_are_grouped_by_day_then_creator(tmp_root):
    """Exports are ``<platform>/<YYYY-MM>/day-NN/<creator>/{videos,metadata,thumbnails}``.

    The owner uploads one day at a time, so a day's batch must be one folder that
    sorts chronologically, and each creator inside it owns its own files.
    """
    data = paths.data()
    for platform in paths.PLATFORMS:
        assert (data / platform).is_dir(), platform
        for stale in ("videos", "metadata", "thumbnails"):
            assert not (data / platform / stale).exists(), (
                f"{platform}/{stale} should not exist at the platform level")
    for kind in paths.KINDS:
        made = paths.export_dir("youtube", "mrbeast", kind, "2026-10-07T12:00:00+05:30")
        assert made == data / "youtube" / "2026-10" / "day-07" / "mrbeast" / kind
        assert made.is_dir()
    assert paths.export_batch("2026-10-07T12:00:00+05:30") == ("2026-10", "day-07")


def test_ensure_is_idempotent_and_returns_the_data_root(tmp_root):
    assert paths.ensure() == paths.data()
    assert paths.ensure() == paths.data()


def test_project_documents_exist():
    assert (PROJECT_DIR / "README.md").is_file(), "project README.md is missing"
    assert (PROJECT_DIR / "SETUP.md").is_file(), "project SETUP.md is missing"
    assert SPEC is not None, f"no PROJECT-SPEC.md above {PROJECT_DIR}"


def test_project_documents_are_not_empty():
    for p in (PROJECT_DIR / "README.md", PROJECT_DIR / "SETUP.md"):
        assert p.stat().st_size > 200, f"{p.name} looks empty"
    assert SPEC is not None and SPEC.stat().st_size > 200, "PROJECT-SPEC.md looks empty"


def _upload_files(platform: str) -> list[Path]:
    """Every video inside ``<platform>/<creator>/videos/`` (empty is fine)."""
    root = paths.dir(platform)
    if not root.exists():
        return []
    return sorted(p for p in root.glob("*/videos/*") if p.is_file())


@pytest.mark.parametrize("platform", ["youtube", "insta"])
def test_upload_folder_filenames_match_the_convention(tmp_root, platform):
    """Every exported video must be <creator>_<topic>_<NNN>.mp4-safe."""
    bad = [p.name for p in _upload_files(platform) if not MP4_NAME_RE.match(p.name)]
    assert not bad, f"{platform}/<creator>/videos has non-conforming files: {bad}"


@pytest.mark.parametrize("platform", ["youtube", "insta"])
def test_upload_folder_contains_no_stray_directories(tmp_root, platform):
    root = paths.dir(platform)
    if not root.exists():
        return
    for creator_dir in (p for p in root.iterdir() if p.is_dir()):
        strays = [p.name for p in (creator_dir / "videos").glob("*") if p.is_dir()] \
            if (creator_dir / "videos").is_dir() else []
        assert not strays, f"{platform}/{creator_dir.name}/videos has stray folders: {strays}"
        unexpected = [p.name for p in creator_dir.iterdir()
                      if p.is_dir() and p.name not in paths.KINDS]
        assert not unexpected, f"{platform}/{creator_dir.name} has unexpected folders: {unexpected}"


def test_filename_regex_rejects_the_things_that_break_uploads():
    for bad in ("Bad Name.mp4", "UPPER.mp4", "with-dash.mp4", "clip.mkv",
                "no extension", "trailing.mp4 "):
        assert not MP4_NAME_RE.match(bad), bad
    for good in ("mrbeast_insane_001.mp4", "a_1.mp4", "x_y_z_002.mp4"):
        assert MP4_NAME_RE.match(good), good
