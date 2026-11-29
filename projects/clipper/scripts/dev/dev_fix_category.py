"""Sync each clip's stored category with what the copywriter derives (dev helper).

The ``Content category`` header is rendered from the database row, and rows written
before the category classifier existed carry the old keyword guess ("educational"
for a PewDiePie gaming video). This re-derives the category with the current
classifier and updates only ``clips.category`` where it differs.

    python dev_fix_category.py            # preview
    python dev_fix_category.py --apply    # update the database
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
    apply = "--apply" in argv
    changed = 0
    for row in db.list_clips():
        cid = row["clip_id"]
        src = db.get_source(row["source_id"]) or {}
        tpath = paths.dir("sources") / (src.get("creator_slug") or "_") / src["video_id"] / "transcript.json"
        if not tpath.exists():
            continue
        transcript = json.loads(tpath.read_text(encoding="utf-8"))
        creator = permissions.get_creator(src.get("creator_slug") or "") or {
            "slug": src.get("creator_slug"), "name": src.get("creator_slug")}
        copy = copywriter.build_copy({"start_s": row["start_s"], "end_s": row["end_s"]},
                                     transcript, src, creator, row.get("category") or "",
                                     clip_id=cid)
        if copy.category == row.get("category"):
            continue
        changed += 1
        print(f"{cid}: {row.get('category')} -> {copy.category}  ({copy.category_source})")
        if apply:
            db.update_clip(cid, category=copy.category)
    print(f"{changed} clip(s) {'updated' if apply else 'would change'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
