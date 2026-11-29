"""The only module allowed to write into ``youtube/`` and ``insta/``.

Everything else produces files under ``processing/``.  This module is the single
gate between "rendered" and "upload-ready", so it is deliberately strict:

1. **Verify first.**  A clip is re-checked with :func:`cg.verify.verify_output`
   (or a report the caller already produced) *before* it can be published.
2. **Stage, then swap.**  Files are copied into
   ``processing/<clip_id>/staging/`` and only then moved into their final folder
   with :func:`os.replace`, which is atomic on the same volume.  A crash leaves
   either nothing or a complete file, never a half-written ``.mp4``.
3. **Never overwrite.**  If *any* of the six final paths for a clip already
   exists, the whole export is refused.  Two clips with the same id are a bug,
   not something to paper over.
4. **Record it.**  ``clips`` gets ``status='rendered'``, one ``files`` row per
   artefact (with byte count and sha256), and ``queue/index.csv`` is rewritten
   atomically so a human can see what is waiting to upload.

``queue/index.csv`` is owned here.  ``reports/index.csv`` belongs to the report
agent and is never touched.
"""
from __future__ import annotations

import csv
import os
import shutil
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from . import db, logs, paths, permissions, settings
from .copywriter import ClipCopy, render_txt

log = logs.get_logger("export")

__all__ = [
    "ExportResult", "ExportError", "VerifyError", "export_clip",
    "sync_platform_folders", "archive_clip", "INDEX_COLUMNS", "index_path",
    "iter_export_files", "layout_problems",
    "PLATFORMS", "KINDS", "CLIP_NAME_RE",
]

PLATFORMS: tuple[str, ...] = ("youtube", "insta")
KINDS: tuple[str, ...] = ("video", "metadata", "thumbnail")

#: Spec §3: no timestamps, no random suffixes, no "final.mp4".
CLIP_NAME_RE = re.compile(r"^[a-z0-9_]+_\d{3}\.mp4$")

INDEX_COLUMNS: tuple[str, ...] = (
    "clip_id", "creator", "category", "topic", "created_date", "duration_s",
    "source_url", "yt_video", "yt_metadata", "insta_video", "insta_metadata",
    "permission_status",
)

_SUFFIX = {"video": ".mp4", "metadata": ".txt", "thumbnail": ".jpg"}


class ExportError(Exception):
    """Export could not proceed (caller should mark the job failed)."""


class VerifyError(ExportError):
    """A clip failed verification and must not reach the publish folders."""


@dataclass(slots=True)
class ExportResult:
    """What :func:`export_clip` produced (used for logging and the dashboard)."""

    clip_id: str
    files: dict[str, Path] = field(default_factory=dict)   # "youtube/video" -> path
    db_rows: int = 0
    index_written: bool = False
    verified: bool = False
    measurements: dict[str, Any] = field(default_factory=dict)

    def paths(self) -> list[Path]:
        return sorted(self.files.values())


# --------------------------------------------------------------------------- #
# helpers                                                                      #
# --------------------------------------------------------------------------- #
def index_path() -> Path:
    """``queue/index.csv`` -- the central human-facing index."""
    return paths.dir(".keep/queue") / "index.csv"


def _get(obj: Any, *names: str, default: Any = None) -> Any:
    if obj is None:
        return default
    for name in names:
        if isinstance(obj, Mapping):
            if name in obj and obj[name] not in (None, ""):
                return obj[name]
        else:
            value = getattr(obj, name, None)
            if value not in (None, ""):
                return value
    return default


def _clip_id_of(clip: Any, copy: ClipCopy | None) -> str:
    clip_id = str(_get(clip, "clip_id", default="") or (copy.clip_id if copy else "") or "")
    if not clip_id:
        raise ExportError("clip has no clip_id; refusing to publish unnamed files")
    if not re.fullmatch(r"[a-z0-9_]+_\d{3}", clip_id):
        raise ExportError(
            f"clip_id {clip_id!r} does not match the required "
            f"'<creator>_<topic>_<NNN>' convention")
    return clip_id


def _creator_of(clip: Any) -> str:
    """Creator slug for ``clip``, used to pick its export folder.

    Exports live in ``<platform>/<creator>/<kind>/`` so the owner uploads one
    creator's clips in one sitting. The slug normally comes from the clip's
    source row; when the caller passes it explicitly (tests, re-exports) that
    wins. A clip whose creator cannot be resolved is *not* published to a
    guessed folder -- that would scatter files.

    Returns the slug as a plain ``str``: callers frequently pass a Creator
    object, and ``str()`` of one would be a folder name that cannot be used.
    """
    direct = _get(clip, "creator_slug", default="")
    if direct is not None and not isinstance(direct, str):
        direct = getattr(direct, "slug", "")
    if not isinstance(direct, str):
        direct = ""
    if direct.strip():
        return direct.strip()
    creator_obj = _get(clip, "creator", default=None)
    if creator_obj is not None and not isinstance(creator_obj, str):
        slug = str(getattr(creator_obj, "slug", "") or "").strip()
        if slug:
            return slug
    source_id = _get(clip, "source_id", default=None)
    if source_id:
        try:
            from . import db
            src = db.get_source(source_id)
        except Exception:                       # pragma: no cover - defensive
            src = None
        slug = str((src or {}).get("creator_slug", "") or "").strip()
        if slug:
            return slug
    raise ExportError(
        "clip has no creator slug; refusing to export into an unowned folder")


def _dest(platform: str, kind: str, clip_id: str, creator: str,
          created_at: str | None = None) -> Path:
    folder = {"video": "videos", "metadata": "metadata", "thumbnail": "thumbnails"}[kind]
    return (paths.export_dir(platform, creator, folder, created_at)
            / f"{clip_id}{_SUFFIX[kind]}")


def _normalise_rendered(rendered: Any, clip_id: str) -> dict[str, dict[str, Path]]:
    """Accept ``{platform: {kind: path}}`` or flat ``{"youtube_video": path}``."""
    out: dict[str, dict[str, Path]] = {}
    if isinstance(rendered, Mapping):
        for platform in PLATFORMS:
            block = rendered.get(platform)
            if isinstance(block, Mapping):
                out[platform] = {str(k): Path(v) for k, v in block.items() if v}
        if not out:                                  # flat keys
            for key, value in rendered.items():
                if not value:
                    continue
                for platform in PLATFORMS:
                    for kind in KINDS:
                        if str(key) in (f"{platform}_{kind}", f"{platform}/{kind}"):
                            out.setdefault(platform, {})[kind] = Path(value)
    if not out:
        raise ExportError(f"no rendered files supplied for {clip_id}")
    return out


def _qc_status(measurements: Mapping[str, Any]) -> str:
    """Honest one-liner from what verify actually measured (no invented claims)."""
    if not measurements:
        return "verified (measurements unavailable)"
    w = measurements.get("width")
    h = measurements.get("height")
    vcodec = measurements.get("vcodec") or "?"
    acodec = measurements.get("acodec") or "?"
    bits = []
    if w and h:
        bits.append(f"{w}x{h}")
    bits.append(f"{vcodec}/{acodec}")
    lufs = measurements.get("lufs")
    if isinstance(lufs, (int, float)):
        bits.append(f"loudness {lufs:.1f} LUFS")
    peak = measurements.get("true_peak_dbfs")
    if isinstance(peak, (int, float)):
        bits.append(f"true peak {peak:.1f} dBFS")
    dur = measurements.get("duration_s")
    if isinstance(dur, (int, float)):
        bits.append(f"duration {dur:.1f}s")
    return "verified: " + ", ".join(bits)


def _verify_video(path: Path, platform: str, expected: float | None,
                  reports: Any) -> Any:
    """Verify one rendered video, or reuse a caller-supplied report."""
    supplied = None
    if isinstance(reports, Mapping):
        supplied = reports.get(platform) or reports.get(path) or reports.get(str(path))
    elif reports is not None:
        supplied = reports
    if supplied is not None:
        ok = bool(_get(supplied, "ok", default=False))
        if not ok:
            raise VerifyError(
                f"{platform} verify report for {path.name} is not ok: "
                f"{_get(supplied, 'failures', default='(no detail)')}")
        return supplied

    try:
        from . import verify as cg_verify
    except ImportError as exc:  # pragma: no cover - verify ships with the project
        raise VerifyError(
            "cg.verify is required to publish a clip but could not be imported "
            f"({exc}). Nothing was written to youtube/ or insta/.") from exc
    report = cg_verify.verify_output(path, platform, expected_duration_s=expected)
    if not report.ok:
        raise VerifyError(
            f"{platform} clip {path.name} failed verification: " + "; ".join(report.failures))
    return report


# --------------------------------------------------------------------------- #
# public: export                                                               #
# --------------------------------------------------------------------------- #
def export_clip(
    clip: Any,
    rendered_files: Any,
    copy: ClipCopy,
    verify_reports: Any = None,
) -> ExportResult:
    """Publish one finished clip into both platform folders.

    ``clip`` -- dict/row with ``clip_id``, ``source_id``, ``start_s``, ``end_s``,
    ``category``, ``duration_s``, and optionally ``creator``/``source`` for the
    metadata header.
    ``rendered_files`` -- ``{platform: {kind: path}}`` (video required,
    thumbnail optional; metadata is generated here from ``copy``).
    ``copy`` -- the :class:`cg.copywriter.ClipCopy` for this clip.
    ``verify_reports`` -- optional already-produced report(s); when omitted the
    video is verified here.

    Raises :class:`ExportError` (or :class:`VerifyError`) and writes nothing.
    """
    clip_id = _clip_id_of(clip, copy)
    creator = _creator_of(clip)
    # the clip's own timestamp decides which day-batch folder it belongs to
    created_at = str(_get(clip, "created_at", default="") or "") or None
    sources = _normalise_rendered(rendered_files, clip_id)
    for platform in PLATFORMS:
        if "video" not in sources.get(platform, {}):
            raise ExportError(f"{clip_id}: no {platform} video supplied")

    # ---- 1. refuse before doing any work ---------------------------------
    existing = [p for platform in PLATFORMS for kind in KINDS
                if (p := _dest(platform, kind, clip_id, creator, created_at)).exists()]
    if existing:
        raise ExportError(
            f"{clip_id} already exists, refusing to overwrite: "
            + ", ".join(str(p.name) for p in existing))

    expected_duration = _get(clip, "duration_s", default=None)
    staging_root = paths.processing_dir(clip_id) / "staging"
    if staging_root.exists():
        shutil.rmtree(staging_root)
    staging_root.mkdir(parents=True, exist_ok=True)

    # ---- 2. verify the rendered video before it can be published ---------
    reports: dict[str, Any] = {}
    for platform in PLATFORMS:
        video_src = sources[platform]["video"]
        if not video_src.exists():
            raise ExportError(f"{clip_id}: {platform} video missing on disk: {video_src}")
        reports[platform] = _verify_video(
            video_src, platform,
            float(expected_duration) if expected_duration else None, verify_reports)
    measurements = dict(_get(reports["youtube"], "measurements", default={}) or {})

    # ---- 3. stage everything (nothing final is touched yet) --------------
    staged: dict[str, Path] = {}
    for platform in PLATFORMS:
        platform_dir = staging_root / platform
        platform_dir.mkdir(parents=True, exist_ok=True)
        for kind in ("video", "thumbnail"):
            src = sources[platform].get(kind)
            if src is None:
                continue
            dst = platform_dir / f"{clip_id}{_SUFFIX[kind]}"
            shutil.copy2(src, dst)
            staged[f"{platform}/{kind}"] = dst

        # metadata is generated here so both folders get identical content
        qc = _qc_status(measurements)
        copy.qc_status = qc
        text = render_txt(copy, clip, platform)
        meta_dst = platform_dir / f"{clip_id}.txt"
        meta_dst.write_text(text, encoding="utf-8", newline="\n")
        staged[f"{platform}/metadata"] = meta_dst

    # ---- 4. sanity-check the staged metadata, then publish ---------------
    try:
        from . import verify as cg_verify
    except ImportError:  # pragma: no cover
        cg_verify = None
    if cg_verify is not None:
        for platform in PLATFORMS:
            rep = cg_verify.verify_metadata_text(
                staged[f"{platform}/metadata"],
                expected_credit=str(_get(copy, "attribution", default="") or "").split(" - ")[0],
                expected_source_url=copy.source_url or None,
                platform=platform,
            )
            if not rep.ok:
                raise VerifyError(
                    f"{clip_id}: {platform} metadata failed verification: "
                    + "; ".join(rep.failures))

    result = ExportResult(clip_id=clip_id, verified=True, measurements=measurements)
    for key, src in staged.items():
        platform, kind = key.split("/", 1)
        dst = _dest(platform, kind, clip_id, creator, created_at)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():                      # re-check: another process may have won
            raise ExportError(f"{dst} appeared during export; refusing to overwrite")
        os.replace(src, dst)                  # atomic on the same volume
        result.files[key] = dst
        log.info("published %s", dst.relative_to(paths.data()))

    # ---- 5. database rows ------------------------------------------------
    result.db_rows = _record_in_db(clip, copy, result)

    # ---- 6. human index --------------------------------------------------
    result.index_written = _update_index(clip, copy, result)
    log.info("exported %s: %d files, verified=%s", clip_id, len(result.files),
             result.verified)
    return result


def _record_in_db(clip: Any, copy: ClipCopy, result: ExportResult) -> int:
    """Upsert the ``clips`` row and one ``files`` row per artefact."""
    clip_id = result.clip_id
    fields: dict[str, Any] = {
        "source_id": _get(clip, "source_id", default=None),
        "start_s": _get(clip, "start_s", default=None),
        "end_s": _get(clip, "end_s", default=None),
        "category": copy.category,
        "topic_slug": copy.topic_slug,
        "description": copy.description,
        "why_interesting": copy.why_interesting,
        "yt_title": copy.yt_title,
        "yt_description": copy.yt_description,
        "yt_hashtags": copy.yt_hashtags,
        "insta_caption": copy.insta_caption,
        "insta_hashtags": copy.insta_hashtags,
        "duration_s": _get(clip, "duration_s", default=None),
        "status": "rendered",
        "video_kind": _get(clip, "video_kind", default="name-only"),
        "permission_status": _get(clip, "permission_status", default=None),
        "phash": _get(clip, "phash", default=None),
        "transcript_phash": _get(clip, "transcript_phash", default=None),
    }
    if db.get_clip(clip_id) is None:
        db.add_clip(clip_id, **fields)
    else:
        db.update_clip(clip_id, **{k: v for k, v in fields.items() if v is not None})

    rows = 0
    for key, path in result.files.items():
        platform, kind = key.split("/", 1)
        try:
            from . import verify as cg_verify
            digest = cg_verify.sha256_file(path)
        except Exception:  # pragma: no cover - hashing is best effort
            digest = None
        db.add_file(clip_id, platform, kind, str(path),
                    nbytes=path.stat().st_size, sha256=digest)
        rows += 1
    return rows


def _update_index(clip: Any, copy: ClipCopy, result: ExportResult) -> bool:
    """Rewrite ``queue/index.csv`` atomically, sorted by clip_id."""
    path = index_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    rows: dict[str, dict[str, str]] = {}
    if path.exists():
        try:
            with path.open("r", encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh):
                    cid = (row.get("clip_id") or "").strip()
                    if cid:
                        rows[cid] = {c: (row.get(c) or "") for c in INDEX_COLUMNS}
        except OSError as exc:                       # keep going, but say so
            log.error("could not read %s (%s); rewriting from scratch", path, exc)

    created = str(_get(clip, "created_at", default="") or "")[:10]
    if not created:
        created = datetime.now(settings.tzinfo()).date().isoformat()
    rel = {key: str(p.relative_to(paths.data())) for key, p in result.files.items()}
    rows[result.clip_id] = {
        "clip_id": result.clip_id,
        "creator": str(_get(clip, "creator_name", default="") or copy.creator_name or "unknown"),
        "category": copy.category,
        "topic": copy.topic_slug,
        "created_date": created,
        "duration_s": f"{float(_get(clip, 'duration_s', default=0) or 0):.1f}",
        "source_url": copy.source_url or str(_get(clip, "source_url", default="") or ""),
        "yt_video": rel.get("youtube/video", ""),
        "yt_metadata": rel.get("youtube/metadata", ""),
        "insta_video": rel.get("insta/video", ""),
        "insta_metadata": rel.get("insta/metadata", ""),
        "permission_status": str(_get(clip, "permission_status", default="") or ""),
    }

    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(INDEX_COLUMNS))
        writer.writeheader()
        for cid in sorted(rows):
            writer.writerow(rows[cid])
    os.replace(tmp, path)
    return True


# --------------------------------------------------------------------------- #
# public: layout (shared with cg.archive / cg.health)                          #
# --------------------------------------------------------------------------- #
#: ``<platform>/<YYYY-MM>/day-NN/<creator>/<folder>/`` — the only shape exports
#: may have. Anything else is *reported*, never deleted or moved.
_MONTH_RE = re.compile(r"(?:19|20)\d{2}-(?:0[1-9]|1[0-2])")
_BATCH_RE = re.compile(r"day-(?:0[1-9]|[12]\d|3[01])")
_KIND_FOLDER = {folder: kind for kind, folder in (("video", "videos"),
                                                  ("metadata", "metadata"),
                                                  ("thumbnail", "thumbnails"))}


def iter_export_files() -> tuple[list[tuple[Path, str, str]], list[str]]:
    """Walk ``youtube/`` and ``insta/`` and split known layout from strays.

    Returns ``(files, strays)`` where ``files`` is ``[(path, platform, kind)]``
    for every file inside a ``<kind>/`` folder of a complete
    ``<platform>/<YYYY-MM>/day-NN/<creator>/`` batch, and ``strays`` is one
    human-readable line per item that does *not* fit that shape (wrong month or
    day name, an unexpected folder, a file sitting outside a ``<kind>/`` folder).
    Strays are the caller's job to report — never to move or delete.
    """
    files: list[tuple[Path, str, str]] = []
    strays: list[str] = []

    def rel(p: Path) -> str:
        try:
            return str(p.relative_to(paths.data()))
        except ValueError:                       # pragma: no cover - data/ is the base
            return str(p)

    def walk(platform_root: Path, platform: str, base: Path, depth: int) -> None:
        """``depth`` is the number of levels consumed above ``base``.

        Called with ``depth=2`` on a ``day-NN`` folder: depth 2 looks for
        ``<creator>``, depth 3 looks for ``videos``/``metadata``/``thumbnails``.
        """
        for entry in sorted(base.iterdir()):
            if depth == 2:                       # waiting for a <creator> folder
                if not entry.is_dir():
                    strays.append(f"{rel(entry)}: file where a creator folder belongs "
                                  f"— left in place")
                else:
                    walk(platform_root, platform, entry, depth + 1)
                continue
            # depth == 3: inside a creator folder -> only <kind> folders
            if entry.is_dir() and entry.name in _KIND_FOLDER:
                for f in sorted(entry.rglob("*")):
                    if f.is_file():
                        files.append((f, platform, _KIND_FOLDER[entry.name]))
                    else:
                        strays.append(f"{rel(f)}: sub-folder inside {entry.name}/ "
                                      f"— left in place")
            elif entry.is_dir():
                strays.append(f"{rel(entry)}: unexpected folder "
                              f"(expected videos/metadata/thumbnails) — left in place")
            else:
                strays.append(f"{rel(entry)}: loose file in creator folder "
                              f"— left in place")

        # An empty <creator>/ needs no rule of its own: any file left in it is a
        # stray, and a clip's missing files are reported by the caller's
        # expected-path check — a partial export must not be reported twice.

    for platform in PLATFORMS:
        root = paths.dir(platform)
        if not root.exists():
            continue
        for entry in sorted(root.iterdir()):
            if not entry.is_dir():
                strays.append(f"{rel(entry)}: file at the platform root — left in place")
            elif not _MONTH_RE.fullmatch(entry.name):
                strays.append(f"{rel(entry)}: folder is not a YYYY-MM month "
                              f"— left in place")
            else:
                for batch in sorted(entry.iterdir()):
                    if not batch.is_dir():
                        strays.append(f"{rel(batch)}: file in month folder — left in place")
                    elif not _BATCH_RE.fullmatch(batch.name):
                        strays.append(f"{rel(batch)}: folder is not a day-NN batch "
                                      f"— left in place")
                    else:
                        walk(root, platform, batch, 2)
    return files, strays


def layout_problems() -> list[str]:
    """One line per item outside ``<platform>/<YYYY-MM>/day-NN/<creator>/<kind>/``."""
    return iter_export_files()[1]


# --------------------------------------------------------------------------- #
# public: integrity check                                                      #
# --------------------------------------------------------------------------- #
def sync_platform_folders() -> list[str]:
    """Return a list of problems; empty means the folders match the database.

    Checks that every ``rendered``/``published`` clip has exactly its six files,
    that no stray ``.mp4``/``.txt`` sits in a video/metadata folder, that every
    filename follows the ``<creator>_<topic>_<NNN>.mp4`` convention, and that
    nothing in ``youtube/``/``insta/`` sits outside the day-batch layout.
    """
    problems: list[str] = []
    clips = (db.list_clips(status="rendered") or []) + (db.list_clips(status="published") or [])
    expected: dict[str, set[Path]] = {}
    for clip in clips:
        clip_id = str(clip.get("clip_id") or "")
        if not clip_id:
            continue
        files = {_dest(p, k, clip_id, _creator_of(clip),
                       str(clip.get("created_at") or "") or None)
                 for p in PLATFORMS for k in KINDS}
        expected[clip_id] = files
        for path in sorted(files):
            if not path.exists():
                problems.append(f"missing file for {clip_id}: "
                                f"{path.relative_to(paths.data())}")
        if not CLIP_NAME_RE.match(f"{clip_id}.mp4"):
            problems.append(f"clip_id {clip_id!r} does not match the filename convention")

    known = {p for files in expected.values() for p in files}
    found, strays = iter_export_files()
    problems.extend(strays)
    for path, kind in ((p, k) for p, _platform, k in found):
        if path not in known:
            problems.append(f"orphan file: {path.relative_to(paths.data())}")
        if kind == "video" and not CLIP_NAME_RE.match(path.name):
            problems.append(f"bad filename: {path.name} (expected "
                            f"<creator>_<topic>_<NNN>.mp4)")
    return problems


# --------------------------------------------------------------------------- #
# public: archive                                                              #
# --------------------------------------------------------------------------- #
def archive_clip(clip_id: str) -> Path:
    """Move a clip's six files to ``archive/<year>/<clip_id>/``; DB rows stay."""
    row = db.get_clip(clip_id)
    if row is None:
        raise ExportError(f"cannot archive unknown clip {clip_id!r}")
    year = str(row.get("created_at") or "")[:4]
    if not re.fullmatch(r"\d{4}", year):
        year = datetime.now(settings.tzinfo()).strftime("%Y")
    target = paths.dir(".keep/archive") / year / clip_id
    target.mkdir(parents=True, exist_ok=True)

    moved = 0
    creator = _creator_of(row)
    created_at = str(row.get("created_at") or "") or None
    for platform in PLATFORMS:
        for kind in KINDS:
            src = _dest(platform, kind, clip_id, creator, created_at)
            if not src.exists():
                continue
            # keep the day/kind folders so the archive mirrors the exports
            day_dir = src.parent.parent.parent    # <platform>/<month>/<day-NN>
            rel = src.relative_to(day_dir)
            dst = target / platform / day_dir.name / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                raise ExportError(f"archive target already exists: {dst}")
            os.replace(src, dst)
            moved += 1
    if not moved:
        raise ExportError(f"no files found to archive for {clip_id}")
    db.update_clip(clip_id, status="archived")
    log.info("archived %s (%d files) -> %s", clip_id, moved, target)
    return target


# --------------------------------------------------------------------------- #
# CLI: --selftest                                                              #
# --------------------------------------------------------------------------- #
def _make_test_video(path: Path, seconds: float = 10.0) -> bool:
    """Render a tiny real 1080x1920 h264/aac clip with ffmpeg (for the selftest).

    Mirrors what ``cg.render`` produces: stereo 48 kHz audio (the renderer's
    filter chain ends in ``aformat=...:channel_layouts=stereo``), yuv420p video
    and -14 LUFS loudness, so the fixture exercises the same verify gate a real
    render does.  Stereo is produced by the ``pan`` filter, keeping this
    independent of any helper inside ``cg.verify``.
    """
    import subprocess
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", f"testsrc=size=1080x1920:rate=30:duration={seconds}",
        "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={seconds}",
        "-af", "pan=stereo|c0=c0|c1=c0,loudnorm=I=-14:TP=-1.5,aresample=48000",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-ac", "2", "-shortest",
        "-movflags", "+faststart", str(path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.SubprocessError):
        return False
    return proc.returncode == 0 and path.exists()


def _selftest() -> None:
    """End-to-end export check inside a throwaway CLIPPER_ROOT."""
    import tempfile

    from .copywriter import _fixture, build_copy

    old_root = os.environ.get("CLIPPER_ROOT")
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["CLIPPER_ROOT"] = tmp
        try:
            paths.ensure()
            db.init_db()
            moment, transcript, source, creator_dict, category = _fixture("gaming")
            creator = permissions.Creator.from_dict(creator_dict)
            db.upsert_creator(
                creator.slug, name=creator.name, platform=creator.platform,
                channel=creator.channel, status=creator.status,
                evidence_url=creator.evidence_url, terms=creator.terms,
                credit_text=creator.credit_text,
                credit_link_required=1, expiry=creator.expiry,
                categories=creator.categories,
            )
            source_id = db.add_source(
                platform=source["platform"], video_id=source["video_id"],
                creator_slug=creator.slug, title=source["title"], url=source["url"],
                duration_s=source["duration_s"], permission_state="approved",
                status="analyzed",
            )
            clip_id = "example_streamer_hitbox_clipped_001"
            copy = build_copy(moment, transcript, source, creator, category, clip_id=clip_id)

            video = Path(tmp) / "render" / "yt.mp4"
            if not _make_test_video(video, 10.0):
                print("export selftest SKIPPED (ffmpeg unavailable)")
                return
            thumb = Path(tmp) / "render" / "thumb.jpg"
            thumb.parent.mkdir(parents=True, exist_ok=True)
            thumb.write_bytes(b"\xff\xd8\xff\xd9")          # minimal JPEG marker pair

            clip = {
                "clip_id": clip_id, "source_id": source_id,
                "start_s": moment["start_s"], "end_s": moment["end_s"],
                "duration_s": 10.0, "category": category,
                "creator_name": creator.name, "creator": creator, "source": source,
                "source_url": source["url"],
                "permission_status": "approved",
                "video_kind": "name-only",
            }
            rendered = {
                "youtube": {"video": video, "thumbnail": thumb},
                "insta": {"video": video, "thumbnail": thumb},
            }
            result = export_clip(clip, rendered, copy)

            assert result.verified, "export did not record verification"
            assert len(result.files) == 6, f"expected 6 files, got {len(result.files)}"
            for key, path in result.files.items():
                assert path.exists(), f"{key} missing at {path}"
            assert result.db_rows == 6, f"expected 6 files rows, got {result.db_rows}"
            row = db.get_clip(clip_id)
            assert row is not None and row["status"] == "rendered", row
            assert len(db.list_files(clip_id)) == 6
            idx = index_path()
            assert idx.exists(), "queue/index.csv was not written"
            header = idx.read_text(encoding="utf-8").splitlines()[0]
            assert header == ",".join(INDEX_COLUMNS), header

            # no-overwrite rule
            try:
                export_clip(clip, rendered, copy)
            except ExportError as exc:
                assert "refusing to overwrite" in str(exc), exc
            else:
                raise AssertionError("second export overwrote existing files")

            # integrity check is clean
            problems = sync_platform_folders()
            assert not problems, f"sync reported: {problems}"

            # ... and it notices a deleted file
            result.files["insta/thumbnail"].unlink()
            problems = sync_platform_folders()
            assert any("missing file" in p for p in problems), problems
            shutil.copy2(thumb, result.files["insta/thumbnail"])

            # ... and an orphan
            orphan = paths.export_dir("youtube", creator.slug, "videos",
                                      clip.get("created_at") or None) / "stray_clip_999.mp4"
            orphan.write_bytes(b"x")
            problems = sync_platform_folders()
            assert any("orphan" in p for p in problems), problems
            orphan.unlink()

            # ... and a folder outside <platform>/<YYYY-MM>/day-NN/<creator>/<kind>/
            junk = paths.dir("youtube") / "videos"          # the old flat layout
            junk.mkdir(parents=True, exist_ok=True)
            (junk / "leftover.mp4").write_bytes(b"x")
            problems = sync_platform_folders()
            assert any("not a YYYY-MM month" in p for p in problems), problems
            assert junk.exists(), "sync moved a stray folder; it must only report"
            (junk / "leftover.mp4").unlink()
            junk.rmdir()
            bad_batch = paths.dir("insta") / "2026-10" / "day-7x"
            bad_batch.mkdir(parents=True, exist_ok=True)
            problems = sync_platform_folders()
            assert any("not a day-NN batch" in p for p in problems), problems
            bad_batch.rmdir()
            bad_month = paths.dir("insta") / "2026-31"
            bad_month.mkdir(parents=True, exist_ok=True)
            assert any("not a YYYY-MM month" in p for p in sync_platform_folders())
            bad_month.rmdir()
            loose = paths.dir("youtube") / "2026-10" / "day-05" / "loose.jpg"
            loose.parent.mkdir(parents=True, exist_ok=True)
            loose.write_bytes(b"x")
            assert any("where a creator folder belongs" in p for p in sync_platform_folders())
            loose.unlink()
            assert not sync_platform_folders(), sync_platform_folders()

            # files really did land under <platform>/<month>/day-NN/<creator>/<kind>/
            month, batch = paths.export_batch(clip.get("created_at") or None)
            for platform in PLATFORMS:
                for kind, folder in (("video", "videos"), ("metadata", "metadata"),
                                     ("thumbnail", "thumbnails")):
                    expected_dir = (paths.data() / platform / month / batch
                                    / creator.slug / folder)
                    assert (expected_dir / f"{clip_id}{_SUFFIX[kind]}").exists(), \
                        f"{platform}/{month}/{batch}/{creator.slug}/{folder} " \
                        f"did not receive {clip_id}"

            # archive moves all six and keeps the DB row
            target = archive_clip(clip_id)
            assert target.exists() and len(list(target.rglob("*.*"))) == 6
            assert db.get_clip(clip_id)["status"] == "archived"
            assert not any(_dest(p, k, clip_id, creator.slug,
                                 clip.get("created_at") or None).exists()
                           for p in PLATFORMS for k in KINDS)
        finally:
            if old_root is None:
                os.environ.pop("CLIPPER_ROOT", None)
            else:
                os.environ["CLIPPER_ROOT"] = old_root
    print("export selftest OK — staged+atomic publish, no-overwrite, 6 DB file rows, "
          "queue/index.csv, sync integrity, archive")


def _main(argv: Sequence[str] | None = None) -> int:
    import argparse
    import sys

    parser = argparse.ArgumentParser(prog="python -m cg.export",
                                     description="atomic publish + integrity check")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--selftest", action="store_true")
    group.add_argument("--sync", action="store_true", help="report folder/database drift")
    group.add_argument("--archive", metavar="CLIP_ID", help="archive one clip")
    args = parser.parse_args(argv)
    logs.setup_console()
    if args.selftest:
        _selftest()
    elif args.sync:
        problems = sync_platform_folders()
        print("\n".join(problems) if problems else "folders match the database")
    else:
        print(archive_clip(args.archive))
    return 0


if __name__ == "__main__":  # pragma: no cover
    import sys

    sys.exit(_main())
