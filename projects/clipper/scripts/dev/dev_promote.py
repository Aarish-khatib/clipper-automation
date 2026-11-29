"""Replace exported clips with QA-passing re-renders (dev helper).

Moves every superseded clip (both platform files + metadata + thumbnail) into
``archive/_quarantine_failed_qa/<clip_id>/`` and puts the QA-passing re-render
(``processing/<clip_id>/rerender/``) in its place. Clips without a re-render, or
whose re-render does not pass ``cg.qa``, are left exactly as they are.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent  # scripts/
sys.path.insert(0, str(HERE))

from cg import logs, paths, qa  # noqa: E402

PLATFORMS = ("youtube", "insta")
SUBFOLDERS = {"videos": ".mp4", "metadata": ".txt", "thumbnails": ".jpg"}


def main() -> int:
    roots = paths.data()
    quarantine = roots / "archive" / "_quarantine_failed_qa"
    replaced, skipped = [], []
    for clip_dir in sorted((roots / "processing").glob("*/rerender")):
        clip_id = clip_dir.parent.name
        yt = clip_dir / "yt.mp4"
        insta = clip_dir / "insta.mp4"
        if not (yt.exists() and insta.exists()):
            skipped.append(f"{clip_id}: re-render incomplete")
            continue
        verdicts = {p.name: str(qa.analyse(p)["verdict"].get("result")) for p in (yt, insta)}
        if any(v.upper() != "PASS" for v in verdicts.values()):
            skipped.append(f"{clip_id}: re-render fails QA {verdicts}")
            continue
        # quarantine the superseded set
        for platform in PLATFORMS:
            for sub in SUBFOLDERS:
                src = roots / platform / sub / f"{clip_id}{SUBFOLDERS[sub]}"
                if src.exists():
                    dst = quarantine / clip_id / platform / sub / src.name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(src), str(dst))
        # promote the re-render
        for platform, video in (("youtube", yt), ("insta", insta)):
            thumb = clip_dir / f"{platform}.jpg"
            shutil.copy2(video, roots / platform / "videos" / f"{clip_id}.mp4")
            if thumb.exists():
                shutil.copy2(thumb, roots / platform / "thumbnails" / f"{clip_id}.jpg")
        replaced.append(clip_id)
    print(f"replaced {len(replaced)}: {', '.join(replaced) or '-'}")
    for line in skipped:
        print("skipped:", line)
    print(f"superseded files moved to {quarantine}")
    return 0


if __name__ == "__main__":
    logs.setup_console()
    raise SystemExit(main())
