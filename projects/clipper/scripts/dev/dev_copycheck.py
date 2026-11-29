"""Regenerate copy for real moments and print the .txt for human review.

Read-only: reads the database, source metadata and transcripts, prints to stdout.
Writes nothing into youtube/, insta/, processing/ or the database.

    cd projects/clipper/scripts
    ../../../.venv/Scripts/python.exe dev_copycheck.py [--clip CLIP_ID ...]
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cg import copywriter, paths  # noqa: E402

DB = paths.db_path()

#: One representative clip per creator that has a real transcript on disk.
DEFAULT_CLIPS = (
    "pewdiepie_suck_embarrassed_point_001",
    "pewdiepie_angle_half_terrible_001",
)


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _load(conn: sqlite3.Connection, clip_id: str) -> dict | None:
    clip = conn.execute("SELECT * FROM clips WHERE clip_id=?", (clip_id,)).fetchone()
    if clip is None:
        return None
    clip = dict(clip)
    src = conn.execute("SELECT * FROM sources WHERE id=?", (clip["source_id"],)).fetchone()
    if src is None:
        return None
    src = dict(src)
    creator = conn.execute(
        "SELECT * FROM creators WHERE slug=?", (src["creator_slug"],)).fetchone()
    creator = dict(creator) if creator else {"slug": src["creator_slug"], "name": ""}

    # Production enrichment: the source's own metadata (categories/tags).
    info = paths.source_dir(src["creator_slug"], src["video_id"]) / "source.info.json"
    if info.exists():
        try:
            meta = json.loads(info.read_text(encoding="utf-8"))
            for key in ("categories", "tags", "description"):
                if meta.get(key):
                    src[key] = meta[key]
        except (OSError, ValueError):
            pass

    tr_path = paths.source_dir(src["creator_slug"], src["video_id"]) / "transcript.json"
    if not tr_path.exists():
        return {"clip": clip, "source": src, "creator": creator, "transcript": None}
    transcript = json.loads(tr_path.read_text(encoding="utf-8"))
    return {"clip": clip, "source": src, "creator": creator, "transcript": transcript}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clip", action="append", default=None,
                    help="clip_id to render (repeatable); default = built-in sample")
    ap.add_argument("--list", action="store_true", help="list rendered clips and exit")
    args = ap.parse_args(argv)

    conn = _connect()
    if args.list:
        for row in conn.execute("SELECT clip_id, category FROM clips ORDER BY clip_id"):
            print(f"{row['clip_id']:<45} {row['category']}")
        return 0

    for clip_id in (args.clip or DEFAULT_CLIPS):
        data = _load(conn, clip_id)
        if data is None:
            print(f"!! clip {clip_id} not found\n")
            continue
        clip, src, creator, transcript = (data["clip"], data["source"],
                                          data["creator"], data["transcript"])
        if transcript is None:
            print(f"!! {clip_id}: no transcript.json on disk\n")
            continue

        moment = {"start_s": clip["start_s"], "end_s": clip["end_s"]}
        copy = copywriter.build_copy(moment, transcript, src, creator,
                                     clip["category"] or "", clip_id=clip_id)
        clip_row = {
            **copy.to_dict(),
            "clip_id": clip_id,
            "creator_name": copy.creator_name,
            "creator": creator,
            "source": src,
            "start_s": clip["start_s"],
            "end_s": clip["end_s"],
            "duration_s": clip["duration_s"],
            "category": copy.category,
            "permission_status": None,
        }
        rendered = copywriter.render_txt(copy, clip_row, "youtube")
        print("=" * 78)
        print(f"{clip_id}  (category={copy.category} <- {copy.category_source})")
        print("=" * 78)
        print(rendered)
        audit = copywriter.fabrication_audit(copy, transcript, src)
        print(f"[audit] grounded {audit['grounded_sentences']}/{audit['sentence_count']}"
              f" sentences, {audit['quoted_spans']} quotes, problems={audit['problems']}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
