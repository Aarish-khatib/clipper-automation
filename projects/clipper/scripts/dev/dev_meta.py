"""Regenerate the metadata .txt for a clip that is missing it (dev helper).

``python dev_meta.py markiplier_knows_now_nobody_001``

Rebuilds the copy with the CURRENT copywriter from the transcript already on disk
and writes *only* the missing ``<platform>/metadata/<clip_id>.txt`` files. It does
not touch videos, thumbnails, the database or the index.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent  # scripts/
sys.path.insert(0, str(HERE))

from cg import copywriter, db, logs, paths, permissions  # noqa: E402


def main(argv: list[str]) -> int:
    logs.setup_console()
    if len(argv) < 2:
        print(__doc__)
        return 2
    for clip_id in argv[1:]:
        row = db.get_clip(clip_id)
        if not row:
            print(f"{clip_id}: no database row")
            return 1
        src = db.get_source(row["source_id"]) or {}
        src_dir = paths.dir("sources") / (src.get("creator_slug") or "_") / src["video_id"]
        tpath = src_dir / "transcript.json"
        if not tpath.exists():
            print(f"{clip_id}: transcript missing at {tpath}")
            return 1
        transcript = json.loads(tpath.read_text(encoding="utf-8"))
        creator = permissions.get_creator(src.get("creator_slug") or "") or {
            "slug": src.get("creator_slug"), "name": src.get("creator_slug")}
        moment = {"start_s": row["start_s"], "end_s": row["end_s"]}
        copy = copywriter.build_copy(moment, transcript, src, creator,
                                     row.get("category") or "", clip_id=clip_id)
        # keep the stored permission line: it is the audit trail, not generated copy
        for platform in ("youtube", "insta"):
            dst = paths.dir(platform) / "metadata" / f"{clip_id}.txt"
            if dst.exists():
                print(f"{clip_id}/{platform}: metadata already present, left alone")
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(copywriter.render_txt(copy, row, platform),
                           encoding="utf-8", newline="\n")
            print(f"{clip_id}/{platform}: wrote {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
