"""Refresh the exported metadata .txt for clips whose copy is stale (dev helper).

    python dev_meta_refresh.py              # preview: which clips would change
    python dev_meta_refresh.py --apply      # rewrite youtube/metadata + insta/metadata

Only the ``.txt`` files are touched; videos, thumbnails, the database and the
index are left alone. Use it after a copywriter/highlight change so the exported
text matches what the current code produces.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent  # scripts/
sys.path.insert(0, str(HERE))

from cg import copywriter, db, logs, paths, permissions  # noqa: E402
from cg import verify  # noqa: E402


def main(argv: list[str]) -> int:
    logs.setup_console()
    apply = "--apply" in argv
    changed = 0
    for row in db.list_clips():
        cid = row["clip_id"]
        src = db.get_source(row["source_id"]) or {}
        src_dir = paths.dir("sources") / (src.get("creator_slug") or "_") / src["video_id"]
        tpath = src_dir / "transcript.json"
        if not tpath.exists():
            print(f"{cid}: transcript missing, skipped")
            continue
        transcript = json.loads(tpath.read_text(encoding="utf-8"))
        creator = permissions.get_creator(src.get("creator_slug") or "") or {
            "slug": src.get("creator_slug"), "name": src.get("creator_slug")}
        copy = copywriter.build_copy({"start_s": row["start_s"], "end_s": row["end_s"]},
                                     transcript, src, creator, row.get("category") or "",
                                     clip_id=cid)
        new = {p: copywriter.render_txt(copy, row, p) for p in ("youtube", "insta")}
        old_files = {p: paths.dir(p) / "metadata" / f"{cid}.txt" for p in new}
        differs = [p for p in new
                   if not old_files[p].exists()
                   or old_files[p].read_text(encoding="utf-8") != new[p]]
        if not differs:
            continue
        changed += 1
        print(f"{cid}: {', '.join(differs)} | title={copy.yt_title!r}")
        if apply:
            for p in differs:
                old_files[p].parent.mkdir(parents=True, exist_ok=True)
                old_files[p].write_text(new[p], encoding="utf-8", newline="\n")
    print(f"{changed} clip(s) {'rewritten' if apply else 'would change'} "
          f"of {len(db.list_clips())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
