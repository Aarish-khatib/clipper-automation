"""Restore the non-video artifacts lost by dev_promote.py's first run.

The first version of dev_promote.py moved *everything* (video + metadata +
thumbnail) into quarantine and copied back only the video. The re-renders in
``processing/<clip_id>/rerender/`` still hold correct thumbnails, and the
quarantined ``.txt`` is still the authoritative copy of the copy (it was never
regenerated), so nothing has to be re-rendered:

  videos/       <- processing/<clip>/rerender/<platform>.mp4   (QA-passing)
  thumbnails/   <- processing/<clip>/rerender/<platform>.jpg   (from this render)
  metadata/     <- quarantine/<clip>/<platform>/metadata/*.txt (unchanged copy)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent  # scripts/
sys.path.insert(0, str(HERE))

from cg import logs, paths  # noqa: E402

PLATFORMS = ("youtube", "insta")
RERENDER = {"youtube": "yt", "insta": "insta"}


def main() -> int:
    roots = paths.data()
    quarantine = roots / "archive" / "_quarantine_failed_qa"
    restored: list[str] = []
    missing: list[str] = []
    for clip_dir in sorted((roots / "processing").glob("*/rerender")):
        clip_id = clip_dir.parent.name
        for platform in PLATFORMS:
            dst_video = roots / platform / "videos" / f"{clip_id}.mp4"
            if not dst_video.exists():
                missing.append(f"{clip_id}/{platform}/video")
                continue
            thumb_src = clip_dir / f"{RERENDER[platform]}.jpg"
            meta_src = quarantine / clip_id / platform / "metadata" / f"{clip_id}.txt"
            dst_thumb = roots / platform / "thumbnails" / f"{clip_id}.jpg"
            dst_meta = roots / platform / "metadata" / f"{clip_id}.txt"
            if thumb_src.exists():
                dst_thumb.parent.mkdir(parents=True, exist_ok=True)
                if not dst_thumb.exists():
                    shutil.copy2(thumb_src, dst_thumb)
            else:
                missing.append(f"{clip_id}/{platform}/thumbnail-source")
            if meta_src.exists():
                dst_meta.parent.mkdir(parents=True, exist_ok=True)
                if not dst_meta.exists():
                    shutil.copy2(meta_src, dst_meta)
            else:
                missing.append(f"{clip_id}/{platform}/metadata")
        restored.append(clip_id)
    for platform in PLATFORMS:
        for sub in ("videos", "metadata", "thumbnails"):
            n = len(list((roots / platform / sub).glob("*")))
            print(f"{platform}/{sub}: {n} file(s)")
    print(f"restored artifacts for {len(restored)} clip(s)")
    if missing:
        print("MISSING:", *missing, sep="\n  ")
    return 1 if missing else 0


if __name__ == "__main__":
    logs.setup_console()
    raise SystemExit(main())
