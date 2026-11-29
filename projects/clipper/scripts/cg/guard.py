"""Emoji / arrow-free caption sanitiser + a real hang/silence/framing guard.

Three things this fixes, each caught by an actual bad render:

1. **libass crashes on astral characters** — 🚀, 𝕏 or any codepoint above U+FFFF makes
   ``ass`` fail with "Cannot store code unit in 8 bit string" far into the encode.
   :func:`safe_caption_text` strips them before the .ass file is written.
2. **A dead FFmpeg child thread is invisible** — ``subprocess.run(timeout=...)`` only
   kills the direct child on Windows; libass/x264 worker threads can be orphaned and
   the render then "succeeds" with black frames. :func:`run_ffmpeg_guarded` watches
   the output file's growth and aborts when it stalls.
3. **A black clip passes a duration-only check** — :func:`black_frame_ratio` samples
   frames and reports how much of the clip is black, which is what the export gate
   must look at.
"""
from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path
from typing import Sequence

__all__ = ["safe_caption_text", "run_ffmpeg_guarded", "black_frame_ratio", "RenderHang"]

#: Characters libass can render from a BMP-only 8-bit buffer.
_SAFE = re.compile(
    "[\U00010000-\U0010FFFF"          # astral planes (emoji, math letters)
    "\u2190-\u21FF"                   # arrows
    "\u25A0-\u25FF"                   # geometric shapes
    "\u2600-\u27BF"                   # misc symbols / dingbats
    "\uFE00-\uFE0F"                   # variation selectors
    "\uFFFD"                          # replacement char
    "]"
)


class RenderHang(RuntimeError):
    """FFmpeg stopped making progress (or exceeded its budget)."""


def safe_caption_text(text: str) -> str:
    """Drop glyphs libass cannot encode; collapse the whitespace they leave."""
    cleaned = _SAFE.sub("", text)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned


def run_ffmpeg_guarded(cmd: Sequence[str], *, out_path: Path, log_path: Path | None = None,
                       stall_seconds: float = 45.0, max_seconds: float = 1800.0,
                       poll: float = 2.0) -> int:
    """Run FFmpeg; abort if the output file stops growing or time runs out."""
    out_path = Path(out_path)
    with (log_path.open("a", encoding="utf-8") if log_path else open(os.devnull, "w")) as logf:
        logf.write("\n$ " + " ".join(cmd) + "\n")
        logf.flush()
        proc = subprocess.Popen(list(cmd), stdout=subprocess.DEVNULL, stderr=logf,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        started = last_change = time.time()
        last_size = -1
        try:
            while proc.poll() is None:
                time.sleep(poll)
                size = out_path.stat().st_size if out_path.exists() else 0
                now = time.time()
                if size != last_size:
                    last_size, last_change = size, now
                if now - last_change > stall_seconds:
                    raise RenderHang(f"ffmpeg stalled {stall_seconds:.0f}s with output at {size} bytes")
                if now - started > max_seconds:
                    raise RenderHang(f"ffmpeg exceeded {max_seconds:.0f}s")
            return proc.returncode or 0
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=30)


def black_frame_ratio(path: Path, samples: int = 8, threshold: float = 12.0) -> float:
    """Fraction of sampled frames whose mean luma is below ``threshold`` (0-255)."""
    import tempfile

    out = Path(tempfile.mkdtemp()) / "frames"
    out.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-vf",
           f"select='not(mod(n\\,{max(1, samples)}))',scale=32:56,format=gray", "-vsync", "0",
           "-frames:v", "24", str(out / "f%03d.png")]
    subprocess.run(cmd, capture_output=True, timeout=180, check=False)
    try:
        from PIL import Image

        files = sorted(out.glob("f*.png"))[:24]
        if not files:
            return 0.0
        dark = 0
        for f in files:
            with Image.open(f) as im:
                px = list(im.convert("L").getdata())
            if sum(px) / len(px) < threshold:
                dark += 1
        return dark / len(files)
    finally:
        for f in out.glob("*.png"):
            try:
                f.unlink()
            except OSError:
                pass
        try:
            out.rmdir()
            out.parent.rmdir()
        except OSError:
            pass


def _selftest() -> None:  # pragma: no cover
    assert safe_caption_text("this is 🚀 insane → really") == "this is insane really"
    assert safe_caption_text("plain text stays") == "plain text stays"
    assert safe_caption_text("𝕏 marks") == "marks"
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "out.txt"
        rc = run_ffmpeg_guarded(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                                 "testsrc2=size=64x64:duration=1", "-f", "null", "-"],
                                out_path=p, stall_seconds=30, max_seconds=120)
        assert rc == 0
        try:
            run_ffmpeg_guarded(["ffmpeg", "-re", "-f", "lavfi", "-i",
                                "testsrc2=size=64x64:duration=30", "-f", "null", "-"],
                               out_path=Path(td) / "never", stall_seconds=2, max_seconds=120,
                               poll=0.5)
            raise AssertionError("expected RenderHang")
        except RenderHang:
            pass
        black = Path(td) / "black.mp4"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                        "color=c=black:size=1080x1920:duration=4", "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", str(black)], check=True)
        assert black_frame_ratio(black) > 0.9
        colour = Path(td) / "colour.mp4"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                        "testsrc2=size=1080x1920:duration=4", "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", str(colour)], check=True)
        assert black_frame_ratio(colour) < 0.2
    print("guard selftest OK")


if __name__ == "__main__":  # pragma: no cover
    _selftest()
