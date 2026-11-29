"""Re-render exported clips with the current renderer (dev helper).

    python dev_rerender.py                 # all clips in youtube/videos
    python dev_rerender.py clip_id [clip_id]

Reads each clip's source+window from the database, renders both platform
variants into processing/<clip_id>/rerender/, and prints a cg.qa verdict for the
YouTube variant. It does NOT touch youtube/ or insta/.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent  # scripts/
sys.path.insert(0, str(HERE))

from cg import db, logs, paths, render  # noqa: E402


def words_for(source_dir: Path, start_s: float, end_s: float) -> list[dict]:
    import json
    tpath = source_dir / "transcript.json"
    if not tpath.exists():
        return []
    data = json.loads(tpath.read_text(encoding="utf-8"))
    return [w for w in data.get("words", []) if start_s - 1 <= w["start"] <= end_s + 1]


def main(argv: list[str]) -> int:
    logs.setup_console()
    only = set(argv[1:])
    clips = db.list_clips()
    if only:
        clips = [c for c in clips if c["clip_id"] in only]
    for clip in clips:
        cid = clip["clip_id"]
        src = db.get_source(clip["source_id"])
        if not src:
            print(f"{cid}: source row missing, skipped")
            continue
        src_dir = paths.dir("sources") / (src.get("creator_slug") or "_") / src["video_id"]
        media = src_dir / "source.mp4"
        if not media.exists():
            print(f"{cid}: {media} missing, skipped")
            continue
        start = float(clip["start_s"] or 0)
        end = float(clip["end_s"] or start + 20)
        words = words_for(src_dir, start, end)
        out = paths.processing_dir(cid) / "rerender"
        res = render.render_clip(media, cid, start, end, words=words, out_dir=out)
        yt = res.videos["youtube"]
        proc = subprocess.run([sys.executable, "-m", "cg.qa", str(yt)], cwd=HERE,
                              capture_output=True, text=True)
        tail = [ln for ln in proc.stdout.splitlines()
                if ln.strip().startswith(("captions", "badge", "colour", "black", "verdict"))]
        print(f"\n=== {cid}  ({Path(yt).parent})")
        print("\n".join("  " + ln.strip() for ln in tail))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
