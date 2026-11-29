"""Re-render one window of the real test source and measure the output honestly.

    python scripts/dev_retest.py [--start 205.92] [--end 229.20]

Run with ``CLIPPER_ROOT`` pointing at the test root (``%TEMP%\\cgtest``).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(os.environ.get("CLIPPER_ROOT") or Path(__file__).resolve().parents[1]
            / ".." / ".." / "..").resolve()
DATA = ROOT / "projects" / "clipper"
SRC_DIR = DATA / "sources" / "3blue1brown" / "LPZh9BOjkQs"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cg import logs, render  # noqa: E402


def probe_frame(path: Path, at: float) -> dict:
    """Decode one frame to raw RGB and summarise it with numpy."""
    import numpy as np

    out = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(at), "-i", str(path),
                          "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True)
    arr = np.frombuffer(out.stdout, dtype=np.uint8).reshape(1920, 1080, 3).astype(np.int16)
    luma = arr.mean(axis=2)
    rgb_std = arr.reshape(-1, 3).std(axis=0)
    grey = float(np.abs(arr.reshape(-1, 3)[:, :1] - arr.reshape(-1, 3)[:, 1:]).mean())
    return {
        "at_s": at,
        "mean_rgb": [round(float(v), 1) for v in arr.reshape(-1, 3).mean(axis=0)],
        "rgb_std": [round(float(v), 1) for v in rgb_std],
        "chroma_spread": round(grey, 2),
        "black_pct": round(float((luma < 12).mean() * 100), 1),
        "row_means": {str(y): round(float(luma[y].mean()), 1)
                      for y in (100, 300, 500, 960, 1400, 1700, 1850)},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=float, default=205.92)
    ap.add_argument("--end", type=float, default=229.20)
    a = ap.parse_args()
    logs.setup_console()
    media = SRC_DIR / "source.mp4"
    transcript = json.loads((SRC_DIR / "transcript.json").read_text(encoding="utf-8"))
    words = [w for w in transcript["words"] if a.start - 1 <= w["start"] <= a.end + 1]
    out = Path(os.environ.get("TEMP", ".")) / "cgtest" / "retest"
    res = render.render_clip(media, "retest_001", a.start, a.end, words=words, out_dir=out)
    print(json.dumps(res.as_dict(), indent=1, default=str)[:1200])
    for platform, path in res.videos.items():
        print(f"\n== {platform}: {path}")
        for at in (3.0, 12.0, 20.0):
            print(json.dumps(probe_frame(Path(path), at)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
