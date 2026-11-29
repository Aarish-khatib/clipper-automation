"""Dev tool: print the top highlight moments for the real transcripts on disk.

Reads ``sources/<creator>/<video_id>/transcript.json`` + ``audio_features.json``
directly (no database, no writes) so moment quality can be judged by reading.

    python dev_moments.py                 # top 5 for every source found
    python dev_moments.py U6I5PkZjWZU     # one video
    python dev_moments.py --n 3 --full    # 3 moments, untruncated text
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cg import highlights, paths  # noqa: E402


def _sources(root: Path) -> list[Path]:
    return sorted(p.parent for p in root.glob("*/*/transcript.json")
                  if not p.parent.name.startswith("_"))


def _fmt_ts(t: float) -> str:
    m, s = divmod(int(t), 60)
    return f"{m:02d}:{s:02d}"


def show(src_dir: Path, n: int, width: int) -> None:
    transcript = json.loads((src_dir / "transcript.json").read_text(encoding="utf-8"))
    feats = src_dir / "audio_features.json"
    rms = json.loads(feats.read_text(encoding="utf-8")).get("rms_db") if feats.exists() else None

    cands = highlights.find_moments({"video_id": src_dir.name}, transcript, rms=rms)
    print(f"\n=== {src_dir.parent.name}/{src_dir.name} "
          f"({transcript.get('duration', 0):.0f}s, {len(transcript.get('words', []))} words) "
          f"-> {len(cands)} candidates")
    for rank, c in enumerate(cands[:n], 1):
        comps = " ".join(f"{k}={v:.2f}" for k, v in c.components.items())
        print(f"\n  #{rank}  {c.score:5.1f}  {_fmt_ts(c.start)}-{_fmt_ts(c.end)} "
              f"({c.duration:.0f}s)  [{c.category}]  slug={c.slug}")
        print(f"       payoff: {c.sentences[c.payoff_index].text}")
        print(f"       why:    {c.reason}")
        print(f"       comps:  {comps}")
        text = c.transcript_text if width <= 0 else c.transcript_text[:width]
        print(f"       text:   {text}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video_id", nargs="*", help="limit to these source video ids")
    ap.add_argument("--n", type=int, default=5, help="moments per source (default 5)")
    ap.add_argument("--width", type=int, default=240, help="text truncation (0 = full)")
    args = ap.parse_args()

    root = paths.data() / "sources"
    found = _sources(root)
    if args.video_id:
        found = [d for d in found if d.name in set(args.video_id)]
    if not found:
        print(f"no transcripts under {root}", file=sys.stderr)
        return 1
    for d in found:
        show(d, args.n, args.width)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
