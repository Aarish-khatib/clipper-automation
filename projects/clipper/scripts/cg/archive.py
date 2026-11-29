"""Retention housekeeping: move old clips out of the upload folders, drop scratch.

Destructive by nature, so it is a **dry run unless ``apply=True``**. The rules:

* clips older than ``retention.archive_after_days`` -> ``archive/<clip_id>/``
  mirroring ``youtube|insta/<YYYY-MM>/day-NN/<creator>/{videos,metadata,
  thumbnails}``. Clips younger than that stay reachable in the upload folders:
  the owner keeps a month of material to pick from.
* source media older than ``retention.keep_sources_days`` -> deleted, but never
  ``transcript.json`` / ``audio_features.json``
* ``processing/<clip_id>/`` older than ``retention.keep_processing_days`` -> cleared
* anything on disk with **no DB row is skipped and logged**, never deleted:
  a stray file is a bug to look at, not rubbish to sweep up.

    python -m cg archive            # dry run: report what would happen
    python -m cg archive --apply    # do it
"""
from __future__ import annotations

import shutil
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from . import db, export, logs, paths, settings

log = logs.get_logger("archive")

__all__ = ["run", "plan"]

PLATFORMS = ("youtube", "insta")
FOLDER_FOR = {"video": "videos", "metadata": "metadata", "thumbnail": "thumbnails",
              "txt": "metadata", "jpg": "thumbnails"}
#: never deleted when sweeping source media — captions/metadata are the product.
KEEP_NAMES = {"transcript.json", "audio_features.json"}


def _mtime(p: Path) -> float:
    try:
        return p.stat().st_mtime
    except OSError:
        return 0.0


def _size(p: Path) -> int:
    try:
        return p.stat().st_size if p.is_file() else 0
    except OSError:
        return 0


def _iso_to_ts(iso: str | None) -> float | None:
    if not iso:
        return None
    try:
        return datetime.fromisoformat(iso).timestamp()
    except ValueError:
        return None


def plan() -> dict[str, Any]:
    """Compute every action without touching the filesystem."""
    cfg = settings.load().retention
    now = time.time()
    clip_cutoff = now - cfg.archive_after_days * 86400
    source_cutoff = now - cfg.keep_sources_days * 86400
    proc_cutoff = now - cfg.keep_processing_days * 86400

    archive_base = paths.dir(".keep/archive")
    clips = {c["clip_id"]: c for c in db.list_clips()}

    to_archive: list[dict[str, Any]] = []
    orphans: list[dict[str, Any]] = []
    found, strays = export.iter_export_files()
    # Anything outside <platform>/<YYYY-MM>/day-NN/<creator>/<kind>/ is reported
    # here and never moved: the archive window is measured from a clip's
    # created_at, and a mislaid folder has no trustworthy age.
    for line in strays:
        orphans.append({"scope": "layout", "path": line.split(":", 1)[0],
                        "id": "layout", "reason": line.split(": ", 1)[-1]})
    for f, platform, kind in found:
        cid = f.stem
        row = clips.get(cid)
        if row is None:
            orphans.append({"scope": "clip", "path": str(f), "id": cid,
                            "reason": "no row in clips table — left in place"})
            continue
        # NB: `or` would discard a valid epoch-0 timestamp, so test for None.
        created_ts = _iso_to_ts(row.get("created_at"))
        old = (created_ts if created_ts is not None else _mtime(f)) <= clip_cutoff
        if not old:
            continue
        batch = f.parents[2].name                 # day-NN
        creator = f.parents[1].name               # <creator>
        target = next((a for a in to_archive if a["clip_id"] == cid), None)
        if target is None:
            to_archive.append({
                "clip_id": cid,
                "created_at": row.get("created_at"),
                "batch": f"{platform}/{f.parents[3].name}/{batch}",
                "creator": creator,
                "dest": str(archive_base / cid),
                "files": [str(f)],
                "bytes": _size(f),
            })
        else:
            target["files"].append(str(f))
            target["bytes"] += _size(f)

    # ---- source media -----------------------------------------------------
    # A folder is "known" if its row points at it OR if it sits at the location
    # the row's own paths imply. Rows written before local_dir was populated
    # still own their media, and re-downloading a clip's source to render it once
    # more is the expensive case; a stale path is a reporting detail, not an
    # orphan. Truly unknown folders are still reported and never swept.
    sources_deleted: list[dict[str, Any]] = []
    src_base = paths.dir(".keep/sources")
    rows = db.list_sources() or []
    known_dirs = {
        str(Path(s["local_dir"]).resolve())
        for s in rows
        if s.get("status") in ("downloaded", "analyzed") and s.get("local_dir")
    }
    implied_dirs = {
        str((src_base / str(s.get("creator_slug") or "_") / str(s.get("video_id") or "")).resolve())
        for s in rows
        if s.get("video_id")
    }
    if src_base.exists():
        for d in sorted(p for p in src_base.rglob("*") if p.is_dir()):
            media = [f for f in d.iterdir() if f.is_file()
                     and f.name not in KEEP_NAMES and f.suffix != ".json"]
            if not media:
                continue
            resolved = str(d.resolve())
            if resolved not in known_dirs:
                if resolved in implied_dirs:
                    # owned by a row whose local_dir is stale; media retained
                    continue
                orphans.append({"scope": "source", "path": str(d), "id": d.name,
                                "reason": "no sources row with this local_dir — left in place"})
                continue
            to_del = [f for f in media if _mtime(f) <= source_cutoff]
            if not to_del:
                continue
            sources_deleted.append({"dir": str(d), "files": [str(f) for f in to_del],
                                    "bytes": sum(_size(f) for f in to_del)})

    # ---- processing -------------------------------------------------------
    processing_cleared: list[dict[str, Any]] = []
    proc_base = paths.dir(".keep/processing")
    if proc_base.exists():
        for d in sorted(p for p in proc_base.iterdir() if p.is_dir()):
            files = [f for f in d.rglob("*") if f.is_file()]
            oldest = min((_mtime(f) for f in files), default=_mtime(d))
            if oldest > proc_cutoff:
                continue
            processing_cleared.append({"dir": str(d), "files": len(files),
                                       "bytes": sum(_size(f) for f in files),
                                       "clip_in_db": d.name in clips})

    return {
        "cutoffs": {"archive_after_days": cfg.archive_after_days,
                    "keep_sources_days": cfg.keep_sources_days,
                    "keep_processing_days": cfg.keep_processing_days},
        "to_archive": to_archive,
        "sources_to_delete": sources_deleted,
        "processing_to_clear": processing_cleared,
        "orphans": orphans,
    }


def run(apply: bool = False) -> dict[str, Any]:
    """Plan, then (only with ``apply``) execute. Returns a JSON summary."""
    p = plan()
    moved = sources_deleted = processing_cleared = 0
    bytes_freed = 0
    errors: list[str] = []

    for entry in p["to_archive"]:
        moved += 1
        for src in entry["files"]:
            sp = Path(src)
            # mirror the export path under the archive folder:
            #   archive/<clip_id>/<platform>/<YYYY-MM>/day-NN/<creator>/<kind>/<name>
            try:
                rel = sp.relative_to(paths.data())
            except ValueError:                     # pragma: no cover - we walked data/
                rel = Path(sp.name)
            dest = paths.dir(".keep/archive") / entry["clip_id"] / rel
            if apply:
                try:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    size = _size(sp)
                    shutil.move(str(sp), str(dest))
                    bytes_freed += size
                except OSError as exc:
                    errors.append(f"archive {src}: {exc}")
        log.info("%s %s -> archive/%s", "archived" if apply else "would archive",
                 entry["clip_id"], entry["clip_id"])

    for entry in p["sources_to_delete"]:
        sources_deleted += 1
        for src in entry["files"]:
            if apply:
                try:
                    bytes_freed += _size(Path(src))
                    Path(src).unlink()
                except OSError as exc:
                    errors.append(f"delete {src}: {exc}")
        log.info("%s source media in %s", "deleted" if apply else "would delete", entry["dir"])

    for entry in p["processing_to_clear"]:
        processing_cleared += 1
        if apply:
            try:
                shutil.rmtree(entry["dir"])
            except OSError as exc:
                errors.append(f"clear {entry['dir']}: {exc}")
        log.info("%s processing/%s", "cleared" if apply else "would clear",
                 Path(entry["dir"]).name)

    for o in p["orphans"]:
        log.warning("left in place (%s): %s — %s", o["scope"], o["path"], o["reason"])

    logs_pruned = 0
    if apply:
        try:
            logs_pruned = len(logs.prune_old_logs(settings.load().retention.keep_logs_days))
        except Exception as exc:                                   # noqa: BLE001
            errors.append(f"prune logs: {exc}")

    return {
        "apply": apply,
        "moved": moved,
        "sources_deleted": sources_deleted,
        "processing_cleared": processing_cleared,
        "logs_pruned": logs_pruned,
        "orphans": len(p["orphans"]),
        "layout_problems": [o["reason"] for o in p["orphans"] if o["scope"] == "layout"],
        "bytes_freed": bytes_freed if apply else sum(
            e["bytes"] for e in p["to_archive"]) + sum(
            e["bytes"] for e in p["sources_to_delete"]) + sum(
            e["bytes"] for e in p["processing_to_clear"]),
        "errors": errors,
        "plan": p,
    }


def _selftest() -> None:  # pragma: no cover
    """Prove the month-long reachability rule and the junk report on a temp root."""
    import os
    import tempfile

    from datetime import datetime as _dt
    from datetime import timedelta as _td
    from datetime import timezone as _utc

    from . import settings as _settings

    old_root = os.environ.get("CLIPPER_ROOT")
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["CLIPPER_ROOT"] = tmp
        try:
            paths.ensure()
            db.init_db()
            _settings.load(force=True)
            days = _settings.load().retention.archive_after_days
            now = _dt.now(_utc.utc)

            def make(clip_id: str, age_days: int) -> Path:
                created = (now - _td(days=age_days)).astimezone(_settings.tzinfo())
                db.add_clip(clip_id, start_s=0.0, end_s=30.0, category="funny",
                            topic_slug="junk_test", status="rendered")
                db.update_clip(clip_id, created_at=created.isoformat())
                paths.export_dir("youtube", clip_id.rsplit("_", 1)[0], "videos",
                                 created.isoformat()).joinpath(f"{clip_id}.mp4").write_bytes(b"x")
                return created

            young_days = max(days - 10, 1)
            make("warm_kept_001", young_days)
            make("cold_gone_001", days + 15)

            # junk: not in <platform>/<YYYY-MM>/day-NN/<creator>/<kind>/
            month, batch = paths.export_batch()
            junk_dir = paths.dir("youtube") / "videos"            # old flat layout
            junk_dir.mkdir(parents=True, exist_ok=True)
            (junk_dir / "cold_gone_001.mp4").write_bytes(b"x")
            loose = paths.dir("insta") / month / batch / "stray_creator" / "notes.txt"
            loose.parent.mkdir(parents=True, exist_ok=True)
            loose.write_text("not a clip", encoding="utf-8")

            p = plan()
            archived = {e["clip_id"] for e in p["to_archive"]}
            assert "cold_gone_001" in archived, f"old clip not archived: {archived}"
            assert "warm_kept_001" not in archived, f"{young_days}-day-old clip archived"
            reported = " ".join(o["path"] for o in p["orphans"] if o["scope"] == "layout")
            assert "youtube/videos" in reported.replace("\\", "/"), reported
            assert "notes.txt" in reported, reported

            r = run(apply=True)
            assert r["moved"] >= 1, r
            assert (paths.dir("youtube") / "videos" / "cold_gone_001.mp4").exists(), \
                "junk folder was touched by archive"
            assert loose.exists(), "loose file was touched by archive"
            archived_young = list(paths.dir("youtube").rglob("warm_kept_001.mp4"))
            assert archived_young, "young clip left the upload folders"
            assert list(paths.dir(".keep/archive").rglob("cold_gone_001.mp4")), "old clip not moved"
        finally:
            _settings.load(force=True)
            if old_root is None:
                os.environ.pop("CLIPPER_ROOT", None)
            else:
                os.environ["CLIPPER_ROOT"] = old_root
    print("archive selftest OK (old clips archived, <30-day clips kept, junk reported)")


if __name__ == "__main__":  # pragma: no cover
    import json
    import sys

    if "--selftest" in sys.argv:
        _selftest()
    else:
        print(json.dumps(run(apply="--apply" in sys.argv), indent=2, default=str))
