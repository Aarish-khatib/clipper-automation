"""One-off: put existing exports into the day-batch layout.

Target layout (the one the owner asked for):

    youtube/2026-10/day-24/<creator>/videos/<clip_id>.mp4
    youtube/2026-10/day-24/<creator>/metadata/<clip_id>.txt
    youtube/2026-10/day-24/<creator>/thumbnails/<clip_id>.jpg
    insta/  ... same ...

Handles both older shapes:
    youtube/videos/<clip_id>.mp4                    (by file type)
    youtube/<creator>/videos/<clip_id>.mp4          (by creator only)

Prints the plan and does nothing; ``--apply`` moves the files. Refuses to
overwrite an existing destination, verifies each moved file's size, and only
removes a folder once it is proven empty.
"""
from __future__ import annotations

import json
import shutil
import sqlite3
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent  # scripts/
sys.path.insert(0, str(HERE))

from cg import paths  # noqa: E402

DATA = paths.data()
DB = DATA / "database" / "clipper.db"
KINDS = (("videos", "mp4"), ("metadata", "txt"), ("thumbnails", "jpg"))


def _clips() -> dict[str, tuple[str, str]]:
    """clip_id -> (creator_slug, created_at)."""
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    rows = con.execute(
        "SELECT c.clip_id, c.created_at, s.creator_slug FROM clips c "
        "LEFT JOIN sources s ON s.id = c.source_id").fetchall()
    out = {}
    for r in rows:
        slug = r["creator_slug"]
        if not slug:
            raise SystemExit(f"{r['clip_id']} has no creator slug in the DB")
        out[r["clip_id"]] = (slug, r["created_at"] or "")
    return out


def plan() -> tuple[list[tuple[Path, Path]], list[Path]]:
    clips = _clips()
    moves: list[tuple[Path, Path]] = []
    stale: list[Path] = []
    for cid, (slug, created) in clips.items():
        for plat in paths.PLATFORMS:
            for kind, ext in KINDS:
                name = f"{cid}.{ext}"
                for old in (DATA / plat / kind / name, DATA / plat / slug / kind / name):
                    if old.is_file():
                        new = paths.export_dir(plat, slug, kind, created) / name
                        moves.append((old, new))
                        stale.append(old.parent)
    return moves, stale


def main() -> int:
    moves, stale_parents = plan()
    print(json.dumps({"moves": len(moves)}, indent=2))
    for src, dst in moves[:4]:
        print("  ", src.relative_to(DATA), "->", dst.relative_to(DATA))
    if "--apply" not in sys.argv:
        print("dry run; pass --apply to move")
        return 0
    for src, dst in moves:
        if dst.exists():
            raise SystemExit(f"destination exists, refusing: {dst}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        size = src.stat().st_size
        shutil.move(str(src), str(dst))
        if not dst.is_file() or dst.stat().st_size != size:
            raise SystemExit(f"move verification failed: {dst}")
    # prune folders this migration emptied (deepest first); never delete a file
    removed = 0
    for folder in sorted({p for p in stale_parents}, key=lambda p: len(p.parts), reverse=True):
        cur = folder
        while cur != DATA and DATA in cur.parents:
            if any(cur.iterdir()):
                break
            cur.rmdir()
            removed += 1
            cur = cur.parent
    print(f"moved {len(moves)} files into <platform>/<YYYY-MM>/day-NN/<creator>/<kind>/; "
          f"removed {removed} empty folders")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
