"""Validated configuration loaded from ``projects/clipper/config/settings.yaml``.

Design rules:

* Every knob lives in the YAML file — nothing needs a code edit to change behaviour.
* Validation is strict about *types* and *ranges*; unknown keys are logged as a
  warning (typo protection) but never crash a scheduled run.
* :func:`load` caches the parsed object; :func:`reload` / :func:`set_values`
  refresh the cache so a long-running scheduler picks up hand edits.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, get_type_hints

import yaml

from . import logs, paths

log = logs.get_logger("settings")

__all__ = [
    "Settings", "load", "reload", "set_values", "get_values", "CONFIG_PATH",
    "ValidationError",
]


class ValidationError(ValueError):
    """Raised when settings.yaml contains a bad value."""


# --------------------------------------------------------------------------- #
# Schema                                                                       #
# --------------------------------------------------------------------------- #
@dataclass(slots=True)
class WhisperCfg:
    model: str = "tiny"
    compute_type: str = "int8"
    beam_size: int = 1
    device: str = "cpu"


@dataclass(slots=True)
class AnalyzeCfg:
    """Word-consensus check: a second model confirms what the audio says."""

    cross_check: bool = True


@dataclass(slots=True)
class LimitsCfg:
    max_source_minutes: int = 180
    max_sources_per_run: int = 3
    max_clips_per_source: int = 3
    #: the owner's rule: one clip per creator per local day, so the feed stays varied
    max_clips_per_creator_per_day: int = 1
    concurrency: int = 1


@dataclass(slots=True)
class SourcesCfg:
    discovery_lookback_days: int = 14
    min_views: int = 100_000
    min_duration_s: int = 300
    max_duration_s: int = 14_400
    include_livestreams: bool = False
    include_shorts: bool = False
    max_new_sources: int = 60


@dataclass(slots=True)
class HighlightsCfg:
    min_duration_s: int = 20
    max_duration_s: int = 58
    target_duration_s: int = 32
    min_speech_density: float = 0.45
    max_silence_s: float = 2.0
    candidates: int = 5
    dedup_jaccard: float = 0.35


@dataclass(slots=True)
class BrandingCfg:
    handle: str = "#clippergod"
    show_handle: bool = True
    handle_opacity: float = 0.75
    title_card: bool = False


@dataclass(slots=True)
class RenderCfg:
    width: int = 1080
    height: int = 1920
    fps: int = 30
    yt_crf: int = 20
    insta_crf: int = 22
    look: str = "blur_pad"
    caption_max_words: int = 4
    loudness_lufs: int = -14
    branding: BrandingCfg = field(default_factory=BrandingCfg)
    # Optional background-music bed, OFF by default: whether a track is cleared for
    # use is the owner's licensing decision, so nothing is mixed in unless named.
    music_enabled: bool = False
    music_path: str = ""
    music_gain_db: float = -22.0
    duck_music: bool = True


@dataclass(slots=True)
class RightsCfg:
    """Who may be clipped.

    ``mode="evidence_none"`` — only creators with a real evidence URL are clipped.
    ``mode="owner_attested"`` — the owner states they hold permission for every
    listed creator (NDAs / direct agreements) and will supply the documents when
    uploading. Everything produced under this mode carries that claim, with the
    date it was made, in its metadata: it is the owner's claim, not a verified fact.
    """

    mode: str = "owner_attested"
    attested_by: str = ""
    attested_on: str = ""                # YYYY-MM-DD
    note: str = ""
    extra_creators: list[str] = field(default_factory=list)

    def claim_line(self) -> str:
        if self.mode != "owner_attested":
            return ""
        return (f"Creator permission attested by {self.attested_by or 'owner'}"
                f" on {self.attested_on or 'unknown date'}")


@dataclass(slots=True)
class RetentionCfg:
    keep_sources_days: int = 7
    keep_processing_days: int = 0
    keep_logs_days: int = 30
    archive_after_days: int = 30


@dataclass(slots=True)
class StorageCfg:
    disk_floor_gb: int = 5


@dataclass(slots=True)
class ScheduleCfg:
    run_times: list[str] = field(default_factory=lambda: ["09:00", "21:00"])
    #: per-weekday clip target, keys "0".."6" (Monday = 0); absent -> daily_target
    daily_targets: dict[str, int] = field(default_factory=dict)
    #: one-off override: {"until": "YYYY-MM-DD", "target": N}, wins while day<=until
    override: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class DedupCfg:
    phash_hamming_threshold: int = 10
    text_jaccard: float = 0.6


@dataclass(slots=True)
class JobsCfg:
    stale_after_minutes: int = 90
    max_attempts: int = 3


@dataclass(slots=True)
class Settings:
    daily_target: int = 10
    timezone: str = "Asia/Kolkata"
    whisper: WhisperCfg = field(default_factory=WhisperCfg)
    analyze: AnalyzeCfg = field(default_factory=AnalyzeCfg)
    limits: LimitsCfg = field(default_factory=LimitsCfg)
    sources: SourcesCfg = field(default_factory=SourcesCfg)
    highlights: HighlightsCfg = field(default_factory=HighlightsCfg)
    render: RenderCfg = field(default_factory=RenderCfg)
    rights: RightsCfg = field(default_factory=RightsCfg)
    retention: RetentionCfg = field(default_factory=RetentionCfg)
    storage: StorageCfg = field(default_factory=StorageCfg)
    schedule: ScheduleCfg = field(default_factory=ScheduleCfg)
    dedup: DedupCfg = field(default_factory=DedupCfg)
    jobs: JobsCfg = field(default_factory=JobsCfg)
    dry_run: bool = True

    # convenience -----------------------------------------------------------
    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for f in fields(self):
            v = getattr(self, f.name)
            out[f.name] = _to_dict(v) if hasattr(v, "__dataclass_fields__") else (
                list(v) if isinstance(v, tuple) else v
            )
        return out


def _to_dict(obj: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for f in fields(obj):
        v = getattr(obj, f.name)
        out[f.name] = _to_dict(v) if hasattr(v, "__dataclass_fields__") else v
    return out


CONFIG_PATH = paths.data() / "config" / "settings.yaml"

_cache: Settings | None = None
_cache_mtime: float | None = None


def _build(cls: type, data: Any, path: str) -> Any:
    """Recursively build a dataclass from a dict with strict validation."""
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ValidationError(f"{path} must be a mapping, got {type(data).__name__}")
    hints = get_type_hints(cls)
    known = {f.name: f for f in fields(cls)}
    for key in data:
        if key not in known:
            log.warning("settings: unknown key %s%s ignored", path + "." if path else "", key)
    kwargs: dict[str, Any] = {}
    for name, f in known.items():
        full = f"{path}.{name}" if path else name
        if name not in data:
            continue
        raw = data[name]
        tp = hints[name]
        origin = getattr(tp, "__origin__", None)
        if hasattr(tp, "__dataclass_fields__"):
            kwargs[name] = _build(tp, raw, full)
        elif origin is list:
            if not isinstance(raw, list):
                raise ValidationError(f"{full} must be a list")
            item_tp = tp.__args__[0]
            kwargs[name] = [_coerce(v, item_tp, full) for v in raw]
        else:
            kwargs[name] = _coerce(raw, tp, full)
    obj = cls(**kwargs)
    if cls is Settings:
        _validate(obj, path)
    return obj


def _coerce(value: Any, tp: type, path: str) -> Any:
    if tp is bool:
        if not isinstance(value, bool):
            raise ValidationError(f"{path} must be true/false (got {value!r})")
        return value
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValidationError(f"{path} must be a number (got {value!r})")
        if isinstance(value, float) and not value.is_integer():
            raise ValidationError(f"{path} must be a whole number (got {value!r})")
        return int(value)
    if tp is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValidationError(f"{path} must be a number (got {value!r})")
        return float(value)
    if tp is str:
        if not isinstance(value, str):
            raise ValidationError(f"{path} must be text (got {value!r})")
        return value
    return value


def tzinfo(name: str | None = None):
    """Return a tzinfo for an IANA name.

    Windows Python has no system tz database and ``tzdata`` may be absent, so we
    fall back to ``datetime.timezone.utc`` and log once.  INDIA is aliased to
    ``+05:30`` so the default setting works everywhere.
    """
    name = name or load().timezone
    if name.upper() in {"ASIA/KOLKATA", "ASIA/CALCUTTA", "IST"} and not _has_zoneinfo(name):
        from datetime import timedelta, timezone as _tz

        return _tz(timedelta(hours=5, minutes=30), "IST")
    try:
        from zoneinfo import ZoneInfo

        return ZoneInfo(name)
    except Exception:  # noqa: BLE001
        global _tz_warned
        if not _tz_warned:
            log.warning("timezone %r unavailable (no tzdata); using UTC", name)
            _tz_warned = True
        from datetime import timezone as _tz

        return _tz.utc


def _has_zoneinfo(name: str) -> bool:
    try:
        from zoneinfo import ZoneInfo

        ZoneInfo(name)
        return True
    except Exception:  # noqa: BLE001
        return False


_tz_warned = False


def check_timezone(name: str) -> None:
    """Raise ValidationError only for obviously bogus zones."""
    if not isinstance(name, str) or "/" not in name:
        raise ValidationError(f"timezone {name!r} must look like 'Area/City' (e.g. Asia/Kolkata)")


def _validate(s: Settings, path: str) -> None:
    def need(cond: bool, msg: str) -> None:
        if not cond:
            raise ValidationError(msg)

    need(1 <= s.daily_target <= 20, "daily_target must be between 1 and 20")
    check_timezone(s.timezone)
    need(s.whisper.model in {"tiny", "base", "small", "medium", "large-v3", "distil-small.en"},
         "whisper.model must be one of tiny/base/small/medium/large-v3")
    need(s.whisper.compute_type in {"int8", "int8_float32", "float32", "float16"},
         "whisper.compute_type must be int8/float32/float16")
    need(s.limits.concurrency >= 1, "limits.concurrency must be >= 1")
    need(s.sources.min_duration_s < s.sources.max_duration_s,
         "sources.min_duration_s must be smaller than max_duration_s")
    h = s.highlights
    need(h.min_duration_s >= 5 and h.max_duration_s <= 90, "highlights duration bounds 5..90 s")
    need(h.min_duration_s < h.target_duration_s < h.max_duration_s,
         "highlights.target_duration_s must sit between min and max")
    need(0.0 <= h.min_speech_density <= 1.0, "highlights.min_speech_density must be 0..1")
    need(0.0 <= h.dedup_jaccard <= 1.0, "highlights.dedup_jaccard must be 0..1")
    r = s.render
    need(r.width == 1080 and r.height == 1920, "render must be 1080x1920 (Shorts/Reels rule)")
    need(16 <= r.yt_crf <= 32 and 16 <= r.insta_crf <= 32, "render CRF values must be 16..32")
    need(r.look in {"blur_pad", "crop_fill"}, "render.look must be blur_pad or crop_fill")
    need(1 <= r.caption_max_words <= 8, "render.caption_max_words must be 1..8")
    need(-23 <= r.loudness_lufs <= -9, "render.loudness_lufs should be between -23 and -9")
    need(0.0 <= r.branding.handle_opacity <= 1.0, "render.branding.handle_opacity must be 0..1")
    for t in s.schedule.run_times:
        hh, _, mm = t.partition(":")
        need(hh.isdigit() and mm.isdigit() and 0 <= int(hh) <= 23 and 0 <= int(mm) <= 59,
             f"schedule.run_times entry {t!r} must look like 'HH:MM'")
    need(s.storage.disk_floor_gb >= 0, "storage.disk_floor_gb must be >= 0")


# --------------------------------------------------------------------------- #
# Load / save                                                                  #
# --------------------------------------------------------------------------- #
def load(path: Path | None = None, force: bool = False) -> Settings:
    """Load (and cache) settings. Creates the file from defaults if missing."""
    global _cache, _cache_mtime
    p = Path(path) if path else CONFIG_PATH
    if _cache is not None and not force and path is None:
        try:
            mtime = p.stat().st_mtime
        except OSError:
            mtime = None
        if mtime == _cache_mtime:
            return _cache
    if not p.exists():
        log.warning("settings: %s missing — writing defaults", p)
        save_default(p)
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    _cache = _build(Settings, raw, "")  # type: ignore[assignment]
    _cache_mtime = p.stat().st_mtime
    return _cache


def reload() -> Settings:
    return load(force=True)


def get_values() -> dict[str, Any]:
    return load().as_dict()


def set_values(changes: dict[str, Any], path: Path | None = None) -> dict[str, Any]:
    """Apply dotted-key changes (``{"daily_target": 6}``) and rewrite the file.

    ``path`` defaults to the live ``config/settings.yaml``; pass a temporary path
    to exercise the round-trip without touching the owner's real configuration.
    Comments in settings.yaml are not preserved after a programmatic change;
    the file is regenerated from the merged, validated values.
    """
    current = load().as_dict()
    for dotted, value in changes.items():
        head, _, tail = dotted.partition(".")
        target = current
        key_path = dotted.split(".")
        for k in key_path[:-1]:
            if not isinstance(target.get(k), dict):
                raise ValidationError(f"unknown setting {dotted!r}")
            target = target[k]  # type: ignore[assignment]
        if key_path[-1] not in target:
            raise ValidationError(f"unknown setting {dotted!r}")
        target[key_path[-1]] = value
    new = _build(Settings, current, "")
    dest = Path(path) if path else CONFIG_PATH
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(yaml.safe_dump(new.as_dict(), sort_keys=False, allow_unicode=True),
                    encoding="utf-8")
    reload()
    return new.as_dict()


def save_default(p: Path | None = None) -> None:
    p = p or CONFIG_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(_DEFAULT_YAML, encoding="utf-8")


#: Human-editable default file. Kept as text so the comments survive reruns.
_DEFAULT_YAML = """\
# clippergod settings — edit any value, then restart (or wait for the next run).
# Everything here is free/local. No API keys, no paid services.

daily_target: 10              # how many clips to finish per day (1-20)
timezone: Asia/Kolkata        # your local zone: schedules + reports use it
dry_run: false                # true = analyse & render into processing/ only, nothing published to youtube/ or insta/

rights:                       # WHO MAY BE CLIPPED
  # evidence_none  = only creators in creators.yaml that have a real evidence URL
  # owner_attested = the owner states they hold permission for every listed creator
  #                  (NDAs / direct agreements) and will attach the documents when
  #                  uploading. Every clip then carries that claim + its date.
  mode: owner_attested
  attested_by: "project owner"
  attested_on: "2026-10-24"
  note: "Owner holds permissions/NDAs with the listed creators and will attach the proof when uploading."
  extra_creators: []          # extra handles (e.g. "@SomeChannel") without editing creators.yaml

whisper:                      # local speech recognition (faster-whisper, CPU)
  model: tiny                  # tiny | base | small | medium
  # tiny is 2.5-3x faster than small on a laptop CPU (~14x realtime vs ~5.5x).
  # Switch to `small` for better word accuracy if you can leave the machine on longer.
  compute_type: int8          # int8 is the fast CPU mode
  beam_size: 1                # 1 = fastest
  device: cpu

analyze:
  # A second, independent model re-hears the audio and every word the first model
  # wrote but the second did not hear is marked `agree: false`. copywriter will not
  # quote those words, so a hallucinated sentence can never be published as speech.
  cross_check: true           # ~+5% transcription time; set false to skip

limits:
  max_source_minutes: 60      # skip sources longer than this (transcription time)
  max_sources_per_run: 3      # how many sources to analyse per scheduled run
  max_clips_per_source: 3     # cap clips taken from a single source
  max_clips_per_creator_per_day: 1   # one clip per creator per day: varied feed
  concurrency: 1              # keep at 1 on a laptop (RAM/CPU bound)

sources:                      # discovery filters
  discovery_lookback_days: 14
  min_views: 100000
  min_duration_s: 120         # ignore anything under 2 minutes
  max_duration_s: 10800       # ignore anything over 3 hours
  include_livestreams: false
  include_shorts: false       # we want long-form material to cut from
  max_new_sources: 60         # per discovery run

highlights:                   # what makes a moment clip-worthy
  min_duration_s: 20
  max_duration_s: 58          # YouTube Shorts limit is 60 s
  target_duration_s: 32
  min_speech_density: 0.45
  max_silence_s: 2.0
  candidates: 8
  dedup_jaccard: 0.35

render:
  width: 1080
  height: 1920
  fps: 30
  yt_crf: 20
  insta_crf: 22
  look: blur_pad              # blur_pad | crop_fill
  caption_max_words: 4
  loudness_lufs: -14          # both platforms normalise to about -14 LUFS
  branding:
    handle: "#clippergod"
    show_handle: true
    handle_opacity: 0.75
    title_card: false
  music_enabled: false        # optional background bed; off unless a cleared track is named
  music_path: ""              # absolute path to a royalty-free audio file you have rights to use
  music_gain_db: -22          # how far under the speech the bed sits (dB)
  duck_music: true            # dip the bed ~9 dB while someone is talking

retention:                    # storage housekeeping (nothing user-facing is auto-deleted)
  keep_sources_days: 7
  keep_processing_days: 0
  keep_logs_days: 30
  archive_after_days: 30

storage:
  disk_floor_gb: 5            # stop downloading when free space drops below this

schedule:
  run_times: ["09:00", "21:00"]
  # daily_targets: {"5": 5, "6": 5}   # 0=Mon .. 6=Sun, days you want fewer clips
  # override: {until: "2026-11-02", target: 0}   # go quiet until a date, then resume

dedup:
  phash_hamming_threshold: 10
  text_jaccard: 0.6

jobs:
  stale_after_minutes: 90
  max_attempts: 3
"""


def _selftest() -> None:  # pragma: no cover
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "settings.yaml"
        save_default(p)
        s = load(p, force=True)
        assert s.daily_target == 10 and s.render.width == 1080
        bad = p.read_text(encoding="utf-8").replace("daily_target: 10", "daily_target: 99")
        p.write_text(bad, encoding="utf-8")
        try:
            load(p, force=True)
        except ValidationError as exc:
            assert "daily_target" in str(exc)
        else:  # pragma: no cover
            raise AssertionError("out-of-range daily_target accepted")
        p.write_text(save_default_text().replace("daily_target: 10", "daily_target: 'ten'"),
                     encoding="utf-8")
        try:
            load(p, force=True)
        except ValidationError:
            pass
        else:  # pragma: no cover
            raise AssertionError("string daily_target accepted")
        save_default(p)
        bad_look = p.read_text(encoding="utf-8").replace("look: blur_pad", "look: zoom")
        p.write_text(bad_look, encoding="utf-8")
        try:
            load(p, force=True)
        except ValidationError:
            pass
        else:  # pragma: no cover
            raise AssertionError("bad look accepted")
    load(force=True)  # restore real cache
    print("settings selftest OK (target=%s, tz=%s)" % (load().daily_target, load().timezone))


def save_default_text() -> str:
    return _DEFAULT_YAML


if __name__ == "__main__":  # pragma: no cover
    import sys

    if "--selftest" in sys.argv:
        _selftest()
    else:
        print(yaml.safe_dump(load().as_dict(), sort_keys=False))
