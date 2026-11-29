"""Path resolution and validated settings."""
from __future__ import annotations

import os

import pytest
import yaml

from cg import paths, settings


def test_root_honours_clipper_root(tmp_root):
    assert paths.root() == tmp_root.resolve()
    assert paths.data() == tmp_root.resolve() / "projects" / "clipper"


def test_root_follows_env_changes_at_call_time(tmp_root, tmp_path_factory):
    other = tmp_path_factory.mktemp("other_root")
    os.environ["CLIPPER_ROOT"] = str(other)
    try:
        assert paths.root() == other.resolve()
    finally:
        os.environ["CLIPPER_ROOT"] = str(tmp_root)


def test_unknown_dir_key_raises_keyerror():
    with pytest.raises(KeyError):
        paths.dir("not_a_real_folder")
    with pytest.raises(KeyError):
        paths.dir("youtube/nope")


def test_every_mandated_folder_exists_after_ensure(tmp_root):
    for sub in paths.SUBDIRS:
        assert (paths.data() / sub).is_dir(), sub
    assert paths.db_path().is_file()


def test_settings_defaults_load(tmp_root):
    cfg = settings.load()
    assert cfg.daily_target == 10
    assert (cfg.render.width, cfg.render.height, cfg.render.fps) == (1080, 1920, 30)
    assert cfg.schedule.run_times == ["09:00", "21:00"]
    assert cfg.highlights.min_duration_s < cfg.highlights.target_duration_s < \
        cfg.highlights.max_duration_s
    # a missing file is created from the documented defaults
    assert (paths.dir("config") / "settings.yaml").is_file()


def test_set_values_round_trips_through_yaml(tmp_root):
    """Writes land in the isolated root; the owner's real file is never touched."""
    real = settings.CONFIG_PATH
    write_target = paths.dir("config") / "settings.yaml"
    assert write_target == real, "CONFIG_PATH should resolve inside the fixture root"
    # no before/after mtime check: set_values deliberately rewrites this file,
    # and in the fixture that IS the isolated copy. Isolation comes from
    # CLIPPER_ROOT, which tmp_root sets.
    settings.set_values({"daily_target": 6, "render.yt_crf": 24,
                         "schedule.run_times": ["07:30", "19:30"]}, path=write_target)
    raw = yaml.safe_load(write_target.read_text(encoding="utf-8"))
    assert raw["daily_target"] == 6
    assert raw["render"]["yt_crf"] == 24
    assert raw["schedule"]["run_times"] == ["07:30", "19:30"]

    settings._cache = None
    assert settings.load(force=True).daily_target == 6
    assert settings.get_values()["render"]["yt_crf"] == 24


@pytest.mark.parametrize("changes", [
    {"daily_target": 99},          # out of the 1..20 range
    {"daily_target": "ten"},       # wrong type
    {"render.look": "zoom"},       # not an allowed look
    {"render.width": 720},         # render must stay 1080x1920
    {"this_key_does_not_exist": 1},
])
def test_invalid_values_are_rejected(tmp_root, changes):
    settings.load()
    with pytest.raises(settings.ValidationError):
        settings.set_values(changes, path=paths.dir("config") / "settings.yaml")
