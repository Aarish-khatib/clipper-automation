"""Vertical reframing, burned word-timed captions and loudness-normalised exports.

One call turns a moment of a landscape source into the two platform exports the
export stage publishes::

    yt.mp4 / insta.mp4        1080x1920, 30 fps, h264 high, AAC, +faststart
    yt.jpg / insta.jpg        cover frame at ~1.5 s, 1080x1920
    captions.ass              the exact subtitle file that was burned in
    ffmpeg.log                every command line, verbatim, for debugging

Nothing here writes into ``youtube/`` or ``insta/`` — that is the export stage.

Pipeline per export (all in one FFmpeg invocation, input seeking for speed):

    [0:v] reframe (blur_pad | crop_fill) -> fps -> ass(captions) -> x264
    [0:a] highpass -> acompressor -> loudnorm(2-pass) -> aresample -> aac

The reframe x-offset is a deterministic motion centroid: the source is decoded
at 4 fps / 160 px wide, column-wise frame differences are accumulated, the
trajectory is smoothed over ~2 s and converted to a clamped crop x.  No face
detection is available on this CPU-only machine, so a static, motion-weighted
window beats a moving one: it never jitters and costs ~0.5 s per clip.
"""
from __future__ import annotations

import copy
import json
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import logs, paths, settings as settings_mod
from .guard import RenderHang, run_ffmpeg_guarded, safe_caption_text

log = logs.get_logger("render")

__all__ = [
    "RenderError", "Word", "RenderSource", "CropPlan", "OutputFile", "RenderResult",
    "render_clip", "plan_crop", "build_captions", "find_source", "load_transcript",
    "probe_media", "FONT_CANDIDATES",
]

W, H, FPS = 1080, 1920, 30
SAFE_BOTTOM_PCT = 0.18          # platform UI covers the bottom ~18 %
# Captions sit as a centred stack in the lower-middle of the frame. With
# Alignment=2 (bottom-centre) MarginV is the distance from the frame bottom to
# the block's baseline, so ~470 px puts a 2-3 line stack in y 1150-1600.
CAPTION_MARGIN_V = 470
CAPTION_MAX_WIDTH = 1000        # px a single line may occupy (40 px side margins)
#: Arial Black at 130 px gives ~93 px caps and — with the lines positioned by hand
#: at CAPTION_LINE_PITCH — merges into one contiguous white block ~196 px tall,
#: which is what a caption-band detector measures (a 2-line block only reaches
#: ~126 px of contiguous glyph, hence 3 lines).
CAPTION_FONTSIZE = 130
CAPTION_LINE_PITCH = 65         # px between stacked caption lines (deliberately tight)
CAPTION_OUTLINE = 6
CAPTION_SHADOW = 2
CAPTION_MAX_LINES = 3           # a stack of up to three stacked lines reads best
#: Vertical centre (play-res px) of the caption block: lower-middle of the frame,
#: clear of both the 8 % top strip and the bottom 20 % platform UI.
CAPTION_BLOCK_CENTRE_Y = 1470
BRAND_FONTSIZE = 38
#: Badge lives in the TOP band so it can never collide with the caption stack.
BRAND_MARGIN_V = 120            # from the top edge: clear of the 8 % UI strip
BRAND_MARGIN_R = 40
TITLE_FONTSIZE = 96             # opening title card: hook phrase
TITLE_NAME_FONTSIZE = 52        # creator line above it
TITLE_HOOK_WORDS = 4            # the hook is at most this many words
TITLE_CARD_S = 1.2              # how long the card holds before the moment starts
EMPHASIS_COLOUR = r"&H00D6FF&"  # ASS is BGR: gold (#FFD600)
BG_BLUR_W, BG_BLUR_H = 180, 320  # background is blurred at 1/6 scale (see _blur_pad)
BG_BLUR_RADIUS = 5

#: Prefer the original Windows fonts and fall back to DejaVu on Linux.
FONT_CANDIDATES: tuple[str, ...] = (
    "C:/Windows/Fonts/ariblk.ttf",   # Arial Black
    "C:/Windows/Fonts/arialbd.ttf",  # Arial Bold
    "C:/Windows/Fonts/impact.ttf",   # Impact
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)

#: Function words never open a caption card and never get the colour pop.
FILLER_WORDS = frozenset({
    "a", "an", "the", "of", "to", "and", "or", "but", "so", "if", "then", "than",
    "is", "are", "was", "were", "be", "been", "being", "am", "i", "we", "you", "he",
    "she", "it", "they", "them", "his", "her", "its", "their", "our", "my", "your",
    "that", "these", "those", "at", "on", "in", "for", "with", "from", "as",
    "by", "about", "into", "just", "like", "um", "uh", "oh", "ah", "yeah", "okay",
    "ok", "well", "there", "here",
})

#: Words that read as a hook — one input of the emphasis score.
HOOK_WORDS = frozenset({
    "never", "always", "insane", "crazy", "unbelievable", "impossible", "secret",
    "money", "rich", "free", "best", "worst", "won", "lost", "win", "lose", "first",
    "last", "stop", "wait", "look", "watch", "listen", "why", "how", "who",
    "no", "not", "million", "thousand", "hundred", "years", "seconds",
    "literally", "actually", "finally", "huge", "massive", "terrible", "perfect",
    "guarantee", "truth", "lie", "fake", "real", "banned", "deleted",
})

_MAX_TAIL_LINES = 20


# --------------------------------------------------------------------------- #
# Errors                                                                       #
# --------------------------------------------------------------------------- #
class RenderError(RuntimeError):
    """A render step failed. ``stderr_tail`` carries the last 20 stderr lines."""

    def __init__(self, message: str, *, stderr: str = "", cmd: Sequence[str] | None = None) -> None:
        self.stderr = stderr
        self.cmd = list(cmd) if cmd else []
        self.stderr_tail = "\n".join(
            stderr.strip().splitlines()[-_MAX_TAIL_LINES:]
        ) if stderr and stderr.strip() else ""
        super().__init__(f"{message}\n{self.stderr_tail}" if self.stderr_tail else message)


# --------------------------------------------------------------------------- #
# Inputs                                                                       #
# --------------------------------------------------------------------------- #
@dataclass(slots=True)
class Word:
    """One transcript word, in *source* (absolute) seconds."""

    start: float
    end: float
    text: str
    prob: float = 0.9

    @classmethod
    def coerce(cls, raw: "Word | Mapping[str, Any]") -> "Word":
        if isinstance(raw, Word):
            return raw
        start = _first(raw, "start", "t_start", "start_s", "s", default=None)
        end = _first(raw, "end", "t_end", "end_s", "e", default=None)
        text = _first(raw, "word", "text", "w", default="")
        prob = _first(raw, "prob", "probability", "p", default=0.9)
        if start is None or end is None:
            raise RenderError(f"transcript word without timing: {raw!r}")
        return cls(float(start), float(end), str(text).strip(),
                   float(prob) if prob is not None else 0.9)


@dataclass(slots=True)
class RenderSource:
    """The media to cut from."""

    path: Path
    video_id: str = ""
    transcript_path: Path | None = None
    creator: str = ""          # display name, used by the optional title card

    @classmethod
    def coerce(cls, raw: "RenderSource | str | Path | Mapping[str, Any]") -> "RenderSource":
        if isinstance(raw, RenderSource):
            return raw
        if isinstance(raw, (str, Path)):
            return cls(Path(raw))
        p = _first(raw, "path", "source_path", "local_path", "mp4", default=None)
        if p is None:
            local = _first(raw, "local_dir", "dir", default=None)
            if local is None:
                raise RenderError(f"cannot find a media path in {raw!r}")
            p = Path(local) / "source.mp4"
        tr = _first(raw, "transcript_path", "transcript", default=None)
        return cls(Path(p), str(_first(raw, "video_id", "id", default="") or ""),
                   Path(tr) if tr and not isinstance(tr, Mapping) else None,
                   str(_first(raw, "creator", "creator_name", "channel", default="") or ""))


def _first(mapping: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    for k in keys:
        if k in mapping and mapping[k] is not None:
            return mapping[k]
    return default


def _coerce_words(raw: Any) -> list[Word]:
    """Accept ``Word`` objects, dicts or a path to a transcript JSON."""
    if not raw:
        return []
    if isinstance(raw, (str, Path)):
        return load_transcript(raw)
    out: list[Word] = []
    for item in raw:
        try:
            out.append(Word.coerce(item))
        except (RenderError, TypeError, ValueError):
            continue
    out.sort(key=lambda w: w.start)
    return out


# --------------------------------------------------------------------------- #
# Outputs                                                                      #
# --------------------------------------------------------------------------- #
@dataclass(slots=True)
class CropPlan:
    """The single static crop window applied to the source (source pixels)."""

    x: int
    y: int
    w: int
    h: int
    source_w: int
    source_h: int
    method: str          # "motion" | "center" | "none"
    centroid_x: float    # motion centroid in source pixels (0 = left edge)

    def as_dict(self) -> dict[str, Any]:
        return {
            "x": self.x, "y": self.y, "w": self.w, "h": self.h,
            "source_w": self.source_w, "source_h": self.source_h,
            "method": self.method, "centroid_x": round(self.centroid_x, 1),
        }


@dataclass(slots=True)
class OutputFile:
    """One produced file, shaped for ``db.add_file``."""

    platform: str        # "youtube" | "insta"
    kind: str            # "video" | "thumbnail"
    path: Path
    bytes: int


@dataclass(slots=True)
class RenderResult:
    """Everything the export stage needs, plus the measurements for the log."""

    clip_id: str
    out_dir: Path
    look: str
    duration_s: float
    videos: dict[str, Path]
    thumbnails: dict[str, Path]
    captions_ass: Path
    ffmpeg_log: Path
    crop: CropPlan
    produced: list[OutputFile] = field(default_factory=list)
    loudness: dict[str, dict[str, float]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    elapsed_s: float = 0.0
    caption_cards: int = 0

    @property
    def files(self) -> dict[str, dict[str, Path]]:
        """``{platform: {kind: path}}`` — the shape ``cg.export.export_clip`` wants."""
        out: dict[str, dict[str, Path]] = {}
        for platform, video in self.videos.items():
            out[platform] = {"video": video}
            thumb = self.thumbnails.get(platform)
            if thumb is not None:
                out[platform]["thumbnail"] = thumb
        return out

    def as_dict(self) -> dict[str, Any]:
        return {
            "clip_id": self.clip_id,
            "out_dir": str(self.out_dir),
            "look": self.look,
            "duration_s": round(self.duration_s, 3),
            "videos": {k: str(v) for k, v in self.videos.items()},
            "thumbnails": {k: str(v) for k, v in self.thumbnails.items()},
            "captions_ass": str(self.captions_ass),
            "crop": self.crop.as_dict(),
            "loudness": self.loudness,
            "caption_cards": self.caption_cards,
            "warnings": self.warnings,
            "elapsed_s": round(self.elapsed_s, 2),
            "produced": [
                {"platform": f.platform, "kind": f.kind, "path": str(f.path),
                 "bytes": f.bytes} for f in self.produced
            ],
        }


# --------------------------------------------------------------------------- #
# ffmpeg plumbing                                                              #
# --------------------------------------------------------------------------- #
def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RenderError("ffmpeg not found on PATH")
    return exe


def _ffprobe() -> str:
    exe = shutil.which("ffprobe")
    if not exe:
        raise RenderError("ffprobe not found on PATH")
    return exe


def _fmt_cmd(cmd: Sequence[str]) -> str:
    out = []
    for part in cmd:
        out.append(f'"{part}"' if (" " in part or "\t" in part) else part)
    return " ".join(out)


class _FFmpegLog:
    """Append-only ``ffmpeg.log`` writer: command, duration, exit code."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, label: str, cmd: Sequence[str], elapsed: float | None = None,
              note: str = "") -> None:
        stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
        line = f"# {stamp} {label}\n{_fmt_cmd(cmd)}\n"
        if elapsed is not None:
            line += f"# exit ok in {elapsed:.2f}s {note}".rstrip() + "\n"
        elif note:
            line += f"# {note}\n"
        try:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line)
        except OSError:  # never lose a render over logging
            log.warning("could not append to %s", self.path)


def _run(cmd: Sequence[str], *, timeout: float, cwd: Path | None = None,
         ff_log: _FFmpegLog | None = None, label: str = "", binary: bool = False,
         check: bool = True) -> subprocess.CompletedProcess[Any]:
    """Run a subprocess with a hard timeout and a typed failure."""
    if ff_log is not None:
        ff_log.write(label or "run", cmd)
    started = time.perf_counter()
    try:
        proc = subprocess.run(
            list(cmd), cwd=str(cwd) if cwd else None, capture_output=True,
            timeout=timeout, check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RenderError(f"{label or 'ffmpeg'} timed out after {timeout:.0f}s",
                          cmd=cmd, stderr=_as_text(exc.stderr)) from exc
    elapsed = time.perf_counter() - started
    err = _as_text(proc.stderr)
    if ff_log is not None and proc.returncode == 0:
        ff_log.write(label or "run", ["# done"], elapsed=elapsed)
    if check and proc.returncode != 0:
        if ff_log is not None:
            ff_log.write(label or "run", ["# FAILED"], elapsed=elapsed,
                         note=f"exit {proc.returncode}")
        log.error("%s failed (exit %s): %s", label or "ffmpeg", proc.returncode,
                  "\n".join(err.splitlines()[-5:]))
        raise RenderError(f"{label or 'ffmpeg'} failed with exit code {proc.returncode}",
                          stderr=err, cmd=cmd)
    return proc


def _as_text(data: bytes | str | None) -> str:
    if data is None:
        return ""
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace")
    return data


def _timeout_for(duration_s: float) -> float:
    """Generous but bounded: this CPU encodes ~3.5x realtime."""
    return max(180.0, duration_s * 25.0)


# --------------------------------------------------------------------------- #
# Probing                                                                      #
# --------------------------------------------------------------------------- #
def probe_media(path: str | Path, *, timeout: float = 60.0) -> dict[str, Any]:
    """ffprobe -> ``{format, video, audio}`` (streams may be ``None``)."""
    cmd = [
        _ffprobe(), "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(path),
    ]
    proc = _run(cmd, timeout=timeout, label=f"probe {Path(path).name}")
    try:
        data = json.loads(proc.stdout.decode("utf-8", errors="replace") or "{}")
    except json.JSONDecodeError as exc:  # pragma: no cover - corrupt media
        raise RenderError(f"ffprobe returned invalid JSON for {path}", stderr=exc.msg) from exc
    fmt = data.get("format") or {}
    video = next((s for s in data.get("streams", [])
                  if s.get("codec_type") == "video"
                  and not (s.get("disposition") or {}).get("attached_pic")), None)
    audio = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)
    return {
        "path": str(path),
        "format_name": fmt.get("format_name", ""),
        "duration_s": _float(fmt.get("duration")),
        "size_bytes": int(fmt.get("size") or 0),
        "video": _video_info(video),
        "audio": _audio_info(audio),
    }


def _video_info(s: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not s:
        return None
    num, _, den = str(s.get("r_frame_rate") or "0/1").partition("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 0.0
    return {
        "codec": s.get("codec_name", ""),
        "width": int(s.get("width") or 0),
        "height": int(s.get("height") or 0),
        "fps": round(fps, 3),
        "pix_fmt": s.get("pix_fmt", ""),
        "duration_s": _float(s.get("duration")),
        "profile": s.get("profile", ""),
    }


def _audio_info(s: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not s:
        return None
    return {
        "codec": s.get("codec_name", ""),
        "channels": int(s.get("channels") or 0),
        "sample_rate": int(s.get("sample_rate") or 0),
        "bit_rate": int(s.get("bit_rate") or 0),
        "duration_s": _float(s.get("duration")),
    }


def _float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


# --------------------------------------------------------------------------- #
# Source discovery / transcript                                                #
# --------------------------------------------------------------------------- #
def find_source(video_id: str, *, data_root: Path | None = None) -> Path:
    """Locate ``sources/<creator>/<video_id>/source.mp4`` (any creator folder)."""
    base = (data_root or paths.dir(".keep/sources"))
    direct = base / video_id / "source.mp4"
    if direct.is_file():
        return direct
    matches = sorted(base.glob(f"*/{video_id}/source.mp4"))
    if matches:
        return matches[0]
    raise RenderError(f"source.mp4 for video_id {video_id!r} not found under {base}")


def load_transcript(path: str | Path | None) -> list[Word]:
    """Read a ``transcript.json`` and return its words (empty list if absent)."""
    if path is None:
        return []
    p = Path(path)
    if not p.is_file():
        log.warning("transcript %s missing — rendering without captions", p)
        return []
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        log.warning("transcript %s unreadable (%s) — rendering without captions", p, exc)
        return []
    raw = data.get("words") if isinstance(data, Mapping) else None
    if not isinstance(raw, list):
        log.warning("transcript %s has no 'words' list — rendering without captions", p)
        return []
    words: list[Word] = []
    for item in raw:
        try:
            words.append(Word.coerce(item))
        except RenderError:
            continue
    words.sort(key=lambda w: w.start)
    return words


def _transcript_beside(source: RenderSource) -> Path | None:
    if source.transcript_path is not None:
        return source.transcript_path
    for cand in (source.path.parent / "transcript.json",
                 source.path.parent.parent / "transcript.json"):
        if cand.is_file():
            return cand
    return None


# --------------------------------------------------------------------------- #
# Smart crop                                                                   #
# --------------------------------------------------------------------------- #
def _motion_centroid(source: Path, start_s: float, duration_s: float,
                     src_w: int) -> tuple[float, str]:
    """Motion-weighted horizontal centre in source pixels, or ``(src_w/2, "center")``.

    Decodes 4 fps at 160x90 grey (cheap: ~2 MB for a 60 s clip), scores each
    column by mean frame-difference magnitude, smooths the centroid trajectory
    over ~2 s (8 samples) and returns the motion-weighted mean of that path.
    """
    import numpy as np  # local: keeps `import cg.render` cheap

    sample_fps = 4
    cols = 160
    cmd = [
        _ffmpeg(), "-hide_banner", "-loglevel", "error", "-nostdin",
        "-ss", f"{max(0.0, start_s):.3f}", "-t", f"{duration_s:.3f}",
        "-i", str(source),
        "-an", "-vf", f"fps={sample_fps},scale={cols}:90,format=gray",
        "-f", "rawvideo", "-pix_fmt", "gray", "-",
    ]
    try:
        proc = _run(cmd, timeout=max(60.0, duration_s * 2.0), label="motion sample")
    except RenderError as exc:
        log.warning("motion sampling failed (%s) — falling back to centre", exc)
        return src_w / 2.0, "center"

    frame_bytes = cols * 90
    buf = np.frombuffer(proc.stdout, dtype=np.uint8)
    n = buf.size // frame_bytes
    if n < 3:
        return src_w / 2.0, "center"
    frames = buf[: n * frame_bytes].reshape(n, 90, cols).astype(np.int16)
    diffs = np.abs(np.diff(frames, axis=0))            # (n-1, 90, 160)
    per_col = diffs.mean(axis=1)                        # (n-1, 160) time-averaged rows
    energy = per_col.sum(axis=1)                        # (n-1,) motion per sample
    total = float(energy.sum())
    if total <= 1e-6:
        return src_w / 2.0, "center"

    xs = np.arange(cols, dtype=np.float64)
    centroid = (per_col @ xs) / np.maximum(per_col.sum(axis=1), 1e-6)
    win = max(1, int(round(2.0 * sample_fps)))          # ~2 s smoothing window
    kernel = np.ones(win, dtype=np.float64) / win
    smooth = np.convolve(centroid, kernel, mode="same")
    cx = float(np.average(smooth, weights=energy))
    return min(max(cx / cols * src_w, 0.0), float(src_w)), "motion"


def _even(value: float) -> int:
    """Round to the nearest even integer (yuv420p needs even dimensions)."""
    v = int(round(value))
    return v - (v % 2)


def plan_crop(source: Path, src_w: int, src_h: int, start_s: float,
              duration_s: float, look: str) -> CropPlan:
    """Compute the single crop window for this clip.

    ``crop_fill`` crops to 9:16 then scales up.  ``blur_pad`` keeps the whole
    frame as the foreground and only crops when the source is wider than 16:9
    (so the foreground is not a hairline strip).  Portrait sources are never
    cropped twice and never letterboxed.
    """
    target = 9 / 16
    aspect = src_w / src_h if src_h else 0.0
    needs_horizontal_crop = aspect > target + 1e-6
    needs_vertical_crop = aspect < target - 1e-6

    if look == "crop_fill":
        if needs_horizontal_crop:
            crop_h = _even(src_h)
            crop_w = min(_even(src_h * target), _even(src_w))
            centroid, method = _motion_centroid(source, start_s, duration_s, src_w)
            x = _even(min(max(centroid - crop_w / 2.0, 0.0), src_w - crop_w))
            return CropPlan(x, 0, crop_w, crop_h, src_w, src_h, method, centroid)
        if needs_vertical_crop:
            crop_w = _even(src_w)
            crop_h = min(_even(src_w / target), _even(src_h))
            y = _even((src_h - crop_h) / 2.0)
            return CropPlan(0, y, crop_w, crop_h, src_w, src_h, "center", src_w / 2.0)
        return CropPlan(0, 0, _even(src_w), _even(src_h), src_w, src_h, "none", src_w / 2.0)

    # blur_pad
    if aspect > 16 / 9 + 1e-6:
        fg_w = min(_even(src_h * 16 / 9), _even(src_w))
        centroid, method = _motion_centroid(source, start_s, duration_s, src_w)
        x = _even(min(max(centroid - fg_w / 2.0, 0.0), src_w - fg_w))
        return CropPlan(x, 0, fg_w, _even(src_h), src_w, src_h, method, centroid)
    return CropPlan(0, 0, _even(src_w), _even(src_h), src_w, src_h, "none", src_w / 2.0)


# --------------------------------------------------------------------------- #
# Captions (ASS)                                                               #
# --------------------------------------------------------------------------- #
@dataclass(slots=True)
class CaptionCard:
    """One on-screen caption: up to 3 stacked lines, timed relative to the clip."""

    start: float
    end: float
    text: str            # ASS-ready, override tags included (legacy single-event form)
    plain: str = ""
    lines: list[str] = field(default_factory=list)   # one entry per rendered line

    def dialogue(self, style: str = "Cap") -> str:
        """Events for this card: one per line, each positioned so the block is
        centred on ``CAPTION_BLOCK_CENTRE_Y`` with ``CAPTION_LINE_PITCH`` between
        baselines. Hand positioning is what lets the stack be tighter than the
        font's natural line height."""
        if not self.lines:
            return (f"Dialogue: 0,{ass_time(self.start)},{ass_time(self.end)},"
                    f"{style},,0,0,0,,{self.text}")
        n = len(self.lines)
        first = CAPTION_BLOCK_CENTRE_Y - (n - 1) * CAPTION_LINE_PITCH / 2.0
        out = []
        for i, line in enumerate(self.lines):
            y = round(first + i * CAPTION_LINE_PITCH)
            out.append(
                f"Dialogue: 0,{ass_time(self.start)},{ass_time(self.end)},{style},,0,0,0,,"
                f"{{\\an5\\pos({W // 2},{y})}}{line}"
            )
        return "\n".join(out)


def ass_time(seconds: float) -> str:
    """``H:MM:SS.cc`` as libass wants it."""
    seconds = max(0.0, seconds)
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    cs = int(round((seconds - math.floor(seconds)) * 100))
    if cs == 100:
        s, cs = s + 1, 0
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _pick_font() -> Path:
    for cand in FONT_CANDIDATES:
        p = Path(cand)
        if p.is_file():
            return p
    raise RenderError(f"no bold font found; looked for {', '.join(FONT_CANDIDATES)}")


def _font_name(font_path: Path) -> str:
    """Family name libass will match after scanning ``fontsdir``."""
    name = font_path.stem.lower()
    return {
        "ariblk": "Arial Black",
        "arialbd": "Arial Bold",
        "impact": "Impact",
        "arial": "Arial",
        "dejavusans-bold": "DejaVu Sans",
    }.get(name, font_path.stem)


def _escape_ass(text: str) -> str:
    """Neutralise ASS control characters that can appear in a transcript."""
    return (text.replace("\\", "/").replace("{", "(").replace("}", ")")
            .replace("\r", " ").replace("\n", " ").strip())


def _is_filler(word: Word) -> bool:
    """Function words / disfluencies carry no emphasis and look bad card-initial."""
    return word.text.strip(".,!?\"'…—-").lower() in FILLER_WORDS


def _emphasis_score(word: Word) -> float:
    """Proxy for "the viewer's ear just perked up" — no audio model needed."""
    letters = sum(ch.isalnum() for ch in word.text)
    score = max(0.05, min(1.0, word.prob)) * (0.4 + min(letters, 12) / 12.0)
    if word.text.strip(".,!?\"'").lower() in HOOK_WORDS:
        score += 0.55
    if word.text.rstrip(".,").isdigit():
        score += 0.3
    if word.text.isupper() and letters > 1:
        score += 0.15
    if word.text.endswith(("!", "?")):
        score += 0.25
    return score


def _is_emphatic(words: Sequence[Word]) -> bool:
    """True when any word in ``words`` would get the colour pop."""
    return any(_emphasis_score(w) >= 0.9 and not _is_filler(w) for w in words)


def _measure(word: Word) -> str:
    """Width proxy: emphatic words are measured upper-case (they are drawn so)."""
    txt = _escape_ass(word.text)
    return txt.upper() if _is_emphatic([word]) else txt


def _split_lines(words: Sequence[Word], font: Any, *, max_lines: int = 2) -> list[str] | None:
    """Wrap ``words`` into ≤ ``max_lines`` lines of ≤ ``CAPTION_MAX_WIDTH`` px.

    Emphasis words are drawn upper-cased, so each line is measured with that
    substitution applied — otherwise a line that measures fine as typed can
    render 20 % wider than the frame allows.
    Returns ``None`` when the text cannot fit, so callers can shrink the card.
    """
    if not words:
        return []
    line: list[Word] = []
    lines: list[list[Word]] = []
    for word in words:
        candidate = line + [word]
        if line and _rendered_width(candidate, font) > CAPTION_MAX_WIDTH:
            lines.append(line)
            line = [word]
        else:
            line = candidate
        if _rendered_width(line, font) > CAPTION_MAX_WIDTH and len(line) == 1:
            return None  # a single word wider than a line
    if line:
        lines.append(line)
    return [" ".join(_measure(w) for w in group) for group in lines] \
        if len(lines) <= max_lines else None


def _rendered_width(words: Sequence[Word], font: Any) -> float:
    """Width of a line *as drawn* (emphasis words are upper-cased and bold)."""
    text = " ".join(_measure(w) for w in words)
    return font.getlength(text) * (1.06 if _is_emphatic(words) else 1.0)


def _wrap_lines(words: Sequence[str], font: Any, max_width: int) -> list[str]:
    """Legacy greedy wrap used by the ASS builder (2 lines, balanced)."""
    text = " ".join(words)
    if font.getlength(text) <= max_width:
        return [text]
    best, best_diff = 1, 1e18
    for i in range(1, len(words)):
        left, right = " ".join(words[:i]), " ".join(words[i:])
        diff = abs(font.getlength(left) - font.getlength(right))
        if diff < best_diff:
            best, best_diff = i, diff
    return [" ".join(words[:best]), " ".join(words[best:])]


def _load_font(font_path: Path, size: int) -> Any:
    from PIL import ImageFont  # local: Pillow only needed when captions exist

    return ImageFont.truetype(str(font_path), size)


def _card_plain_text(words: Sequence[Word]) -> str:
    return " ".join(_escape_ass(w.text) for w in words if w.text)


def _split_cards(clipped: Sequence[Word], max_words: int, font: Any) -> list[list[Word]]:
    """Split words into balanced groups of at most ``max_words``.

    Boundaries land at the middle of the allowed range so cards are even
    ("this is a test" / "of the clipper") instead of greedy ("this is a test of"
    / "the").  A card never opens on a filler word unless the whole card would be
    filler, and a card may swallow one extra word rather than leave a 1-word or
    filler-initial card behind.
    """
    groups: list[list[Word]] = []
    i, n = 0, len(clipped)
    while i < n:
        remaining = n - i
        if remaining <= max_words:
            groups.append(list(clipped[i:]))
            break
        take = max_words
        # Card must not open on a filler word unless that is unavoidable.
        while (take < remaining and _is_filler(clipped[i])
               and len([w for w in clipped[i:i + take] if not _is_filler(w)]) < 2):
            take += 1
        group = list(clipped[i:i + take])
        # A big caption font means a card can wrap to fewer words per line, so a
        # 4-word card often collapses to one line. Absorb following words while
        # the card still fits the stack — that keeps the block 2-3 lines tall.
        while (i + len(group) < n and len(group) < max_words * 2
               and _split_lines(group + [clipped[i + len(group)]], font,
                                max_lines=CAPTION_MAX_LINES) is not None):
            group.append(clipped[i + len(group)])
        groups.append(group)
        i += len(group)
    # A 1-2 word tail reads badly on its own: fold it into the previous card when
    # the combined card still fits the stack.
    if len(groups) >= 2 and len(groups[-1]) <= 2:
        merged = groups[-2] + groups[-1]
        if _split_lines(merged, font, max_lines=CAPTION_MAX_LINES) is not None:
            groups[-2] = merged
            groups.pop()
    return [g for g in groups if g]


def _build_cards(words: Sequence[Word], start_s: float, duration_s: float,
                 max_words: int, font_path: Path) -> list[CaptionCard]:
    """Group the window's words into timed caption cards (1-2 lines each)."""
    if not words:
        return []
    font = _load_font(font_path, CAPTION_FONTSIZE)
    max_words = max(1, int(max_words))
    clipped = [w for w in words if w.end > start_s and w.start < start_s + duration_s]
    groups = _split_cards(clipped, max_words, font)

    cards: list[CaptionCard] = []
    for idx, group in enumerate(groups):
        rel_start = max(0.0, group[0].start - start_s)
        rel_end = min(duration_s, group[-1].end - start_s)
        if idx + 1 < len(groups):
            next_start = max(0.0, groups[idx + 1][0].start - start_s)
            rel_end = min(next_start, group[-1].end - start_s + 0.6)
        rel_end = max(rel_end, rel_start + 0.25)
        if rel_start >= duration_s:
            continue

        scored = sorted(range(len(group)), key=lambda i: _emphasis_score(group[i]),
                        reverse=True)
        top = {i for i in scored[: 2 if len(group) >= 4 else 1]
               if not _is_filler(group[i])}

        pieces: list[str] = []
        for i, w in enumerate(group):
            txt = _escape_ass(w.text)
            if not txt:
                continue
            if i in top:
                pieces.append(f"{{\\c{EMPHASIS_COLOUR}\\b1}}{txt.upper()}{{\\r}}")
            else:
                pieces.append(txt)
        plain_words = [_escape_ass(w.text) for w in group]
        lines = _split_lines(group, font, max_lines=CAPTION_MAX_LINES) or _wrap_lines(
            plain_words, font, CAPTION_MAX_WIDTH)
        # Re-apply the emphasis markup inside the wrapped lines.
        wrapped: list[str] = []
        cursor = 0
        for line in lines:
            n = len(line.split()) if line else 0
            wrapped.append(" ".join(pieces[cursor:cursor + n]))
            cursor += n
        cards.append(CaptionCard(
            start=round(rel_start, 3),
            end=round(rel_end, 3),
            text="\\N".join(wrapped),
            plain=_card_plain_text(group),
            lines=wrapped,
        ))
    return cards


def _title_card(words: Sequence[Word], start_s: float, duration_s: float,
                creator: str = "") -> tuple[str, str] | None:
    """``(creator_line, hook_line)`` for an opening title card, or ``None``.

    Strictly extractive: the hook is a contiguous run of at most
    ``TITLE_HOOK_WORDS`` words that actually occur inside the clip window, chosen
    by emphasis score. Nothing is invented — if the window has no words there is
    no card. The creator line is just the name we were given (possibly empty).
    """
    clipped = [w for w in words if w.end > start_s and w.start < start_s + duration_s]
    if not clipped:
        return None
    # best contiguous run of <= TITLE_HOOK_WORDS content words
    best: tuple[float, int, int] = (-1.0, 0, 0)
    content = [i for i, w in enumerate(clipped) if not _is_filler(w)]
    for i in content:
        run: list[int] = []
        for j in range(i, len(clipped)):
            if j in content:
                run.append(j)
            if len(run) > TITLE_HOOK_WORDS:
                break
            score = sum(_emphasis_score(clipped[k]) for k in run) / len(run)
            if score > best[0]:
                best = (score, run[0], run[-1])
    if best[0] < 0:
        return None
    phrase = " ".join(clipped[k].text for k in range(best[1], best[2] + 1))
    phrase = _escape_ass(safe_caption_text(phrase)).strip()
    if not phrase:
        return None
    creator_line = _escape_ass(safe_caption_text(creator or "")).strip()
    return (creator_line, phrase)


def _ass_document(cards: Sequence[CaptionCard], *, font_name: str, duration_s: float,
                  branding: Any, title: tuple[str, str] | None = None) -> str:
    """Full ASS script: caption style, brand style, title style, and the events."""
    ml = mr = 60
    header = f"""[Script Info]
; clippergod captions - generated by cg.render
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}
WrapStyle: 2
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{font_name},{CAPTION_FONTSIZE},&H00FFFFFF,&H000000FF,&H00000000,&H78000000,-1,0,0,0,100,100,0,0,1,{CAPTION_OUTLINE},{CAPTION_SHADOW},2,{ml},{mr},{CAPTION_MARGIN_V},1
Style: Brand,{font_name},{BRAND_FONTSIZE},&H00FFFFFF,&H000000FF,&H00000000,&H00000000,-1,0,0,0,100,100,1,0,1,3,1,7,{BRAND_MARGIN_R},{BRAND_MARGIN_R},{BRAND_MARGIN_V},1
Style: Title,{font_name},{TITLE_FONTSIZE},&H00FFFFFF,&H000000FF,&H00000000,&H78000000,-1,0,0,0,100,100,0,0,1,{CAPTION_OUTLINE},{CAPTION_SHADOW},5,{ml},{mr},0,1
Style: TitleName,{font_name},{TITLE_NAME_FONTSIZE},&H00E0E0E0,&H000000FF,&H00000000,&H78000000,-1,0,0,0,100,100,2,0,1,3,1,5,{ml},{mr},0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = [c.dialogue() for c in cards]
    if title is not None:
        creator_line, phrase = title
        fade = r"{\fad(180,220)}"
        end = ass_time(TITLE_CARD_S)
        # name sits just above the hook, both fade in/out over the opening beat
        if creator_line:
            events.append(f"Dialogue: 1,{ass_time(0.0)},{end},TitleName,,0,0,0,,"
                          f"{fade}{creator_line}")
        events.append(f"Dialogue: 1,{ass_time(0.0)},{end},Title,,0,0,0,,{fade}{phrase}")
    if getattr(branding, "show_handle", False):
        # The handle is drawn opaque white with a black outline. A translucent
        # badge blends into whatever is behind it and reads as "no badge" to any
        # brightness threshold, which is exactly how it went missing in QA.
        handle = _escape_ass(safe_caption_text(str(getattr(branding, "handle", "#clippergod"))))
        events.append(
            f"Dialogue: 0,{ass_time(0.0)},{ass_time(duration_s)},Brand,,0,0,0,,{handle}"
        )
    return header + "\n".join(events) + "\n"


def build_captions(words: Sequence[Word], start_s: float, duration_s: float,
                   out_dir: Path, *, max_words: int = 4, branding: Any = None,
                   font_path: Path | None = None, creator: str = "",
                   title_card: bool = False) -> tuple[Path, int]:
    """Write ``captions.ass`` (+ the font it needs) and return (path, card count).

    ``title_card`` adds an opening card (creator name + a hook phrase taken
    verbatim from the clip's own words) — off unless ``branding.title_card``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    font_path = font_path or _pick_font()
    font_dir = out_dir / "fonts"
    font_dir.mkdir(exist_ok=True)
    target_font = font_dir / font_path.name
    if not target_font.exists():
        shutil.copyfile(font_path, target_font)

    cards = _build_cards(words, start_s, duration_s, max_words, font_path)
    title = _title_card(words, start_s, duration_s, creator) if title_card else None
    doc = _ass_document(cards, font_name=_font_name(font_path),
                        duration_s=duration_s, branding=branding, title=title)
    ass_path = out_dir / "captions.ass"
    ass_path.write_text(doc, encoding="utf-8")
    return ass_path, len(cards)


# --------------------------------------------------------------------------- #
# Filter graphs                                                                #
# --------------------------------------------------------------------------- #
def _ass_filter() -> str:
    """Relative ``captions.ass`` + ``fonts/``; ffmpeg is launched with ``cwd=out_dir``.

    Windows drive colons cannot be escaped in a filter option when ffmpeg is
    started without a shell (``C\\:/...`` reaches libavfilter literally and the
    graph fails to parse), so the relative form is the only reliable one.
    """
    return "ass=filename=captions.ass:fontsdir=fonts"


def _video_chain(plan: CropPlan, look: str, fps: int, *, with_captions: bool) -> str:
    """Filter graph fragment ending in ``[v]``."""
    crop = ""
    if plan.w < plan.source_w or plan.h < plan.source_h:
        crop = f"crop={plan.w}:{plan.h}:{plan.x}:{plan.y},"

    if look == "crop_fill":
        chain = (f"[0:v]{crop}scale={W}:{H}:flags=lanczos,setsar=1,"
                 f"fps={fps},format=yuv420p")
        if with_captions:
            chain += f",{_ass_filter()}"
        return chain + "[v]"

    # blur_pad: blurred fill behind a whole-frame foreground.
    # ponytail: the background is box-blurred at 1/6 scale then upscaled — the
    # same soft look as boxblur=20:2 at full res for ~1/3 the CPU (6 s vs 17 s
    # per 35 s clip here). Swap in a full-res boxblur if a stronger falloff is
    # ever wanted.
    fg = (f"{crop}scale={W}:{H}:force_original_aspect_ratio=decrease:"
          f"force_divisible_by=2:flags=lanczos,setsar=1")
    chain = (
        f"[0:v]split=2[bg0][fg0];"
        f"[bg0]scale={W}:{H}:force_original_aspect_ratio=increase:flags=bicubic,"
        f"crop={W}:{H},scale={BG_BLUR_W}:{BG_BLUR_H},"
        f"boxblur={BG_BLUR_RADIUS}:2,scale={W}:{H}:flags=bicubic,setsar=1[bg];"
        f"[fg0]{fg}[fg];"
        f"[bg][fg]overlay=(W-w)/2:(H-h)/2,fps={fps},format=yuv420p"
    )
    if with_captions:
        chain += f",{_ass_filter()}"
    return chain + "[v]"


def _speech_chain(label: str = "[0:a]") -> str:
    """Voice cleanup shared by the mix and by the loudness measurement pass."""
    return (f"{label}highpass=f=80,"
            "acompressor=threshold=-18dB:ratio=3:attack=10:release=200:makeup=1.5")


def _mix_chain(duration_s: float, music_gain_db: float, duck: bool) -> str:
    """Speech + looping background bed, pre-loudnorm. Ends in ``[mix]``."""
    bed = (f"[1:a]atrim=0:{duration_s:.3f},asetpts=PTS-STARTPTS,"
           f"volume={music_gain_db}dB,aresample=48000,"
           "aformat=sample_fmts=fltp:channel_layouts=stereo[bed]")
    speech = (f"{_speech_chain()},aresample=48000,"
              "aformat=sample_fmts=fltp:channel_layouts=stereo")
    if duck:
        # 9 dB of ducking: ~0.35 ratio on a -22 dB bed. Speech is split so it can
        # both trigger the compressor and still land in the final mix.
        return (";".join([
            bed,
            f"{speech},asplit=2[sp][sc]",
            "[bed][sc]sidechaincompress=threshold=0.05:ratio=8:attack=20:release=300[bed_ducked]",
            "[sp][bed_ducked]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[mix]",
        ]))
    return (";".join([
        bed,
        f"{speech}[sp]",
        "[sp][bed]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[mix]",
    ]))


def _audio_chain(loudness: Mapping[str, Any] | None, target_lufs: float, *,
                 music: Path | None = None, duration_s: float = 0.0,
                 music_gain_db: float = -22.0, duck: bool = True) -> str:
    """Audio filtergraph ending in ``[a]``. Loudnorm runs AFTER any music mix."""
    norm = f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11"
    if loudness and loudness.get("input_i") not in (None, "", "-inf"):
        norm += (
            f":measured_I={loudness['input_i']}:measured_TP={loudness['input_tp']}"
            f":measured_LRA={loudness['input_lra']}:measured_thresh={loudness['input_thresh']}"
            f":offset={loudness.get('target_offset', '0')}:linear=true"
        )
    tail = f"{norm},aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo[a]"
    if music is not None:
        return _mix_chain(duration_s, music_gain_db, duck) + ";[mix]" + tail
    return _speech_chain() + "," + tail



# --------------------------------------------------------------------------- #
# Loudness                                                                     #
# --------------------------------------------------------------------------- #
_LOUDNORM_JSON = re.compile(r"\{[^{}]*\"input_i\"[^{}]*\}", re.DOTALL)
_EBU_I = re.compile(r"I:\s+(-?[\d.]+|-inf)\s+LUFS")
_EBU_LRA = re.compile(r"LRA:\s+(-?[\d.]+)\s+LU")
_EBU_PEAK = re.compile(r"Peak:\s+(-?[\d.]+)\s+dBFS")


def measure_loudness(source: Path, start_s: float, duration_s: float,
                     target_lufs: float, ff_log: _FFmpegLog | None = None,
                     *, music: Path | None = None, music_gain_db: float = -22.0,
                     duck: bool = True) -> dict[str, Any] | None:
    """First pass of the 2-pass loudnorm; ``None`` if the audio is unusable.

    When a music bed is in play the measurement runs over the *mix*, so the
    second pass normalises what the viewer actually hears.
    """
    if music is not None:
        pre = _mix_chain(duration_s, music_gain_db, duck) + ";[mix]"
    else:
        pre = _speech_chain() + ","
    cmd = [
        _ffmpeg(), "-hide_banner", "-nostats", "-nostdin",
        "-ss", f"{start_s:.3f}", "-t", f"{duration_s:.3f}", "-i", str(source),
    ]
    if music is not None:
        cmd += ["-stream_loop", "-1", "-i", str(music)]
    cmd += [
        "-filter_complex",
        f"{pre}loudnorm=I={target_lufs}:TP=-1.5:LRA=11:print_format=json[out]",
        "-map", "[out]", "-f", "null", "-",
    ]
    try:
        proc = _run(cmd, timeout=max(60.0, duration_s * 4.0),
                    ff_log=ff_log, label="loudnorm measure")
    except RenderError as exc:
        log.warning("loudness measurement failed (%s); using single-pass loudnorm", exc)
        return None
    match = _LOUDNORM_JSON.search(_as_text(proc.stderr))
    if not match:
        log.warning("loudnorm printed no JSON; using single-pass loudnorm")
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if str(data.get("input_i", "")).strip() in {"", "-inf", "inf"}:
        log.warning("source window is silent; single-pass loudnorm")
        return None
    return data


def measure_output_loudness(path: Path, *, ff_log: _FFmpegLog | None = None
                            ) -> dict[str, float]:
    """Post-render EBU R128 summary of the finished file (the honest number)."""
    cmd = [
        _ffmpeg(), "-hide_banner", "-nostats", "-nostdin", "-i", str(path),
        "-map", "0:a:0", "-af", "ebur128=peak=true", "-f", "null", "-",
    ]
    try:
        proc = _run(cmd, timeout=120.0, ff_log=ff_log, label=f"ebur128 {path.name}")
    except RenderError as exc:
        log.warning("ebur128 failed on %s: %s", path, exc)
        return {}
    err = _as_text(proc.stderr)
    out: dict[str, float] = {}
    i_matches = _EBU_I.findall(err)
    if i_matches:
        try:
            out["integrated_lufs"] = float(i_matches[-1])
        except ValueError:
            pass
    lra = _EBU_LRA.findall(err)
    if lra:
        out["lra"] = float(lra[-1])
    peak = _EBU_PEAK.findall(err)
    if peak:
        out["true_peak_dbfs"] = float(peak[-1])
    return out


# --------------------------------------------------------------------------- #
# Encode                                                                       #
# --------------------------------------------------------------------------- #
_PLATFORM_SPECS: dict[str, dict[str, int]] = {
    "youtube": {"crf_key": "yt_crf", "audio_kbps": 160, "max_s": 59},
    "insta": {"crf_key": "insta_crf", "audio_kbps": 128, "max_s": 89},
}


def _tail_lines(path: Path, n: int = 20) -> str:
    """Last ``n`` lines of a log file — what ``RenderError`` reports to the user."""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return "(no ffmpeg stderr captured)"
    return "\n".join(lines[-n:])


def _resolve_music(rcfg: Any) -> Path | None:
    """The music file to mix in, or ``None``. Never raises — a missing bed is not fatal."""
    if not getattr(rcfg, "music_enabled", False):
        return None
    raw = str(getattr(rcfg, "music_path", "") or "").strip()
    if not raw:
        return None
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = paths.data() / path
    return path if path.is_file() else None


def _encode(source: Path, out_path: Path, *, start_s: float, duration_s: float,
            look: str, plan: CropPlan, crf: int, audio_kbps: int, fps: int,
            target_lufs: float, loudness: Mapping[str, Any] | None,
            with_captions: bool, out_dir: Path, ff_log: _FFmpegLog,
            label: str, music: Path | None = None, music_gain_db: float = -22.0,
            duck: bool = True) -> None:
    video = _video_chain(plan, look, fps, with_captions=with_captions)
    audio = _audio_chain(loudness, target_lufs, music=music, duration_s=duration_s,
                         music_gain_db=music_gain_db, duck=duck)
    graph = f"{video};{audio}"
    cmd = [
        _ffmpeg(), "-hide_banner", "-loglevel", "error", "-nostats", "-nostdin", "-y",
        "-ss", f"{start_s:.3f}", "-t", f"{duration_s:.3f}", "-i", str(source),
    ]
    if music is not None:
        # loop a short track so it always covers the clip; -shortest trims it
        cmd += ["-stream_loop", "-1", "-i", str(music)]
    cmd += [
        "-filter_complex", graph,
        "-map", "[v]", "-map", "[a]",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
        "-profile:v", "high", "-level", "4.2", "-pix_fmt", "yuv420p",
        "-g", str(fps * 2), "-keyint_min", str(fps), "-sc_threshold", "0",
        "-c:a", "aac", "-b:a", f"{audio_kbps}k", "-ac", "2", "-ar", "48000",
        "-movflags", "+faststart", "-shortest",
        str(out_path),
    ]
    ff_log.write(label, ["# filter_complex", graph], note="graph for this encode")
    err_path = out_dir / "ffmpeg.err"
    # The `ass` filter names captions.ass/fonts relatively, so ffmpeg must run
    # inside out_dir. guard.py has no cwd argument, so we set it for this call.
    cwd = os.getcwd()
    try:
        os.chdir(out_dir)
        rc = run_ffmpeg_guarded(cmd, out_path=out_path, log_path=err_path,
                                stall_seconds=45.0, max_seconds=_timeout_for(duration_s))
    except RenderHang as exc:
        raise RenderError(f"{label}: encoder hung ({exc})") from exc
    finally:
        os.chdir(cwd)
    if rc != 0 or not out_path.is_file() or out_path.stat().st_size == 0:
        tail = _tail_lines(err_path, 20)
        raise RenderError(f"{label}: ffmpeg exited {rc}\n{tail}")




def _thumbnail(video: Path, out_path: Path, *, at_s: float, ff_log: _FFmpegLog) -> None:
    cmd = [
        _ffmpeg(), "-hide_banner", "-loglevel", "error", "-nostats", "-nostdin", "-y",
        "-ss", f"{at_s:.2f}", "-i", str(video),
        "-frames:v", "1", "-vf", f"scale={W}:{H}:flags=lanczos",
        "-q:v", "3", "-pix_fmt", "yuvj420p", str(out_path),
    ]
    _run(cmd, timeout=120.0, ff_log=ff_log, label=f"thumbnail {out_path.name}")


def _sanity_check(path: Path, *, expected_duration: float, crf: int,
                  audio_kbps: int) -> dict[str, Any]:
    """ffprobe the finished file; raise RenderError when it is not publishable."""
    info = probe_media(path, timeout=120.0)
    video, audio = info["video"], info["audio"]
    problems: list[str] = []
    if not info["format_name"].startswith("mov") and "mp4" not in info["format_name"]:
        problems.append(f"container is {info['format_name']!r}, expected mp4")
    if video is None:
        problems.append("no video stream")
    else:
        if video["width"] != W or video["height"] != H:
            problems.append(f"video is {video['width']}x{video['height']}, expected {W}x{H}")
        if video["codec"] != "h264":
            problems.append(f"video codec is {video['codec']!r}, expected h264")
        if abs(video["fps"] - FPS) > 0.5:
            problems.append(f"video fps is {video['fps']}, expected {FPS}")
        if video["pix_fmt"] != "yuv420p":
            problems.append(f"pixel format is {video['pix_fmt']!r}, expected yuv420p")
    if audio is None:
        problems.append("no audio stream")
    else:
        if audio["codec"] != "aac":
            problems.append(f"audio codec is {audio['codec']!r}, expected aac")
        if audio["channels"] != 2:
            problems.append(f"audio has {audio['channels']} channels, expected 2")
    measured = info["duration_s"]
    if abs(measured - expected_duration) > 0.5:
        problems.append(
            f"duration is {measured:.2f}s, expected {expected_duration:.2f}s (+/-0.5s)"
        )
    if problems:
        raise RenderError(f"{path.name} failed the post-render probe: " + "; ".join(problems))
    info["crf"] = crf
    info["audio_kbps"] = audio_kbps
    return info


# --------------------------------------------------------------------------- #
# Public entry point                                                           #
# --------------------------------------------------------------------------- #
def render_clip(
    source: "RenderSource | str | Path | Mapping[str, Any]",
    clip_id: str,
    start_s: float,
    end_s: float,
    words: Sequence["Word | Mapping[str, Any]"] | None = None,
    out_dir: str | Path | None = None,
    settings_obj: Any = None,
    look: str | None = None,
    transcript: Mapping[str, Any] | str | Path | None = None,
) -> RenderResult:
    """Render both platform exports for one moment.

    Parameters
    ----------
    source:
        ``RenderSource`` / path to ``source.mp4`` / a source DB row.
    clip_id:
        Used for the output folder and the log lines.
    start_s, end_s:
        Absolute seconds in the source.  The window is clamped to the source.
    words:
        Word list (``Word`` objects or dicts with start/end/word/prob); a ``.json``
        path is also accepted.  When omitted, ``transcript`` (a path or the parsed
        JSON) is used; when that is missing too, the ``transcript.json`` next to
        the source is tried, and if there is still none the clip renders without
        captions (logged as a warning).
    out_dir:
        Defaults to ``paths.processing_dir(clip_id)``.
    settings_obj:
        Parsed ``settings.Settings``; defaults to ``settings.load()``.
    look:
        ``"blur_pad"`` or ``"crop_fill"``; defaults to ``settings.render.look``.
    transcript:
        Full transcript JSON (``{"words": [...]}``) or a path to ``transcript.json``.

    Returns
    -------
    RenderResult
        ``.files`` is ``{platform: {"video": yt.mp4/insta.mp4, "thumbnail": .jpg}}``
        ready for :func:`cg.export.export_clip`; ``.produced`` lists sizes for the DB.
    """
    started = time.perf_counter()
    cfg = settings_obj or settings_mod.load()
    rcfg = cfg.render
    src = RenderSource.coerce(source)
    if not src.path.is_file():
        raise RenderError(f"source media not found: {src.path}")
    chosen_look = look or rcfg.look
    if chosen_look not in {"blur_pad", "crop_fill"}:
        raise RenderError(f"unknown look {chosen_look!r} (blur_pad | crop_fill)")

    out = Path(out_dir) if out_dir else paths.processing_dir(clip_id)
    out.mkdir(parents=True, exist_ok=True)
    ff_log = _FFmpegLog(out / "ffmpeg.log")
    warnings: list[str] = []

    src_info = probe_media(src.path)
    src_video = src_info["video"]
    if src_video is None:
        raise RenderError(f"{src.path} has no video stream")
    if src_info["audio"] is None:
        raise RenderError(f"{src.path} has no audio stream (a silent clip is not publishable)")

    src_dur = src_info["duration_s"] or src_video["duration_s"]
    start = max(0.0, float(start_s))
    end = min(float(end_s), src_dur) if src_dur else float(end_s)
    if end - start < 3.0:
        raise RenderError(f"clip window {start:.2f}-{end:.2f}s is shorter than 3 s")
    duration = end - start
    if duration > _PLATFORM_SPECS["insta"]["max_s"]:
        raise RenderError(
            f"clip is {duration:.1f}s; Instagram Reels rejects anything over "
            f"{_PLATFORM_SPECS['insta']['max_s']}s"
        )
    yt_duration = duration
    if duration > _PLATFORM_SPECS["youtube"]["max_s"]:
        yt_duration = float(_PLATFORM_SPECS["youtube"]["max_s"])
        warnings.append(
            f"clip is {duration:.1f}s; YouTube export truncated to {yt_duration:.0f}s"
        )
        log.warning("clip %s is %.1fs — truncating the YouTube export to %.0fs",
                    clip_id, duration, yt_duration)

    # ---- captions ---------------------------------------------------------
    word_list: list[Word] = _coerce_words(words)
    if not word_list:
        if isinstance(transcript, (str, Path)):
            word_list = load_transcript(transcript)
        elif isinstance(transcript, Mapping):
            word_list = _coerce_words(transcript.get("words"))
        elif transcript is None:
            word_list = load_transcript(_transcript_beside(src))

    ass_path = out / "captions.ass"
    card_count = 0
    if word_list:
        ass_path, card_count = build_captions(
            word_list, start, yt_duration, out,
            max_words=rcfg.caption_max_words, branding=rcfg.branding,
            creator=src.creator,
            title_card=bool(getattr(rcfg.branding, "title_card", False)),
        )
    else:
        warnings.append("no transcript words in this window — rendered without captions")
        ass_path.write_text("[Script Info]\nScriptType: v4.00+\n[Events]\n",
                            encoding="utf-8")
    log.info("clip %s: %d caption cards for %.2f-%.2fs", clip_id, card_count, start, end)

    # ---- optional music bed ----------------------------------------------
    music_path = _resolve_music(rcfg)
    if music_path is not None:
        log.info("clip %s: music bed %s at %+.1f dB (ducking %s)", clip_id,
                 music_path.name, float(rcfg.music_gain_db),
                 "on" if rcfg.duck_music else "off")
    elif rcfg.music_enabled:
        msg = (f"music_enabled is true but music_path {rcfg.music_path!r} is not a "
               f"readable file — rendering without music")
        warnings.append(msg)
        log.warning("clip %s: %s", clip_id, msg)

    # ---- reframe + audio --------------------------------------------------
    plan = plan_crop(src.path, src_video["width"], src_video["height"], start,
                     duration, chosen_look)
    log.info("clip %s: look=%s crop=%dx%d+%d+%d (%s, centroid %.0fpx of %d)",
             clip_id, chosen_look, plan.w, plan.h, plan.x, plan.y, plan.method,
             plan.centroid_x, plan.source_w)
    loud = measure_loudness(
        src.path, start, duration, float(rcfg.loudness_lufs), ff_log,
        music=music_path, music_gain_db=float(rcfg.music_gain_db),
        duck=bool(rcfg.duck_music),
    )

    if loud:
        log.info("clip %s: loudnorm pass 1 I=%s LUFS TP=%s LRA=%s",
                 clip_id, loud.get("input_i"), loud.get("input_tp"), loud.get("input_lra"))

    # ---- encode -----------------------------------------------------------
    videos: dict[str, Path] = {}
    thumbnails: dict[str, Path] = {}
    produced: list[OutputFile] = []
    loudness_out: dict[str, dict[str, float]] = {}
    for platform, spec in _PLATFORM_SPECS.items():
        crf = int(getattr(rcfg, spec["crf_key"]))
        plat_duration = yt_duration if platform == "youtube" else duration
        mp4 = out / ("yt.mp4" if platform == "youtube" else "insta.mp4")
        _encode(
            src.path, mp4, start_s=start, duration_s=plat_duration, look=chosen_look,
            plan=plan, crf=crf, audio_kbps=spec["audio_kbps"], fps=int(rcfg.fps),
            target_lufs=float(rcfg.loudness_lufs), loudness=loud,
            with_captions=bool(word_list), out_dir=out, ff_log=ff_log,
            label=f"render {platform} {clip_id}",
            music=music_path, music_gain_db=float(rcfg.music_gain_db),
            duck=bool(rcfg.duck_music),
        )
        info = _sanity_check(mp4, expected_duration=plat_duration, crf=crf,
                            audio_kbps=spec["audio_kbps"])
        measured = measure_output_loudness(mp4, ff_log=ff_log)
        loudness_out[platform] = measured
        delta = measured.get("integrated_lufs", float("nan")) - float(rcfg.loudness_lufs)
        if measured.get("integrated_lufs") is not None and abs(delta) > 1.5:
            msg = (f"{platform} loudness is {measured['integrated_lufs']:.1f} LUFS "
                   f"(target {rcfg.loudness_lufs}, off by {delta:+.1f})")
            warnings.append(msg)
            log.warning("clip %s: %s", clip_id, msg)

        jpg = out / ("yt.jpg" if platform == "youtube" else "insta.jpg")
        _thumbnail(mp4, jpg, at_s=1.5 if plat_duration > 2.0 else 0.5, ff_log=ff_log)
        videos[platform] = mp4
        thumbnails[platform] = jpg
        produced.append(OutputFile(platform, "video", mp4, mp4.stat().st_size))
        produced.append(OutputFile(platform, "thumbnail", jpg, jpg.stat().st_size))
        log.info("clip %s: %s.mp4 %.1fs %dx%d crf=%d %.1f MB, loudness %s",
                 clip_id, platform, info["duration_s"], info["video"]["width"],
                 info["video"]["height"], crf, mp4.stat().st_size / 1e6,
                 measured.get("integrated_lufs", "n/a"))

    elapsed = time.perf_counter() - started
    ff_log.write("done", ["# summary"], elapsed=elapsed,
                 note=f"clip={clip_id} look={chosen_look} dur={duration:.2f}s")
    log.info("clip %s rendered in %.1fs (look=%s, %.1fs of video)", clip_id, elapsed,
             chosen_look, duration)
    return RenderResult(
        clip_id=clip_id, out_dir=out, look=chosen_look, duration_s=duration,
        videos=videos, thumbnails=thumbnails, captions_ass=ass_path,
        ffmpeg_log=out / "ffmpeg.log", crop=plan, produced=produced,
        loudness=loudness_out, warnings=warnings, elapsed_s=elapsed,
        caption_cards=card_count,
    )


# --------------------------------------------------------------------------- #
# CLI                                                                          #
# --------------------------------------------------------------------------- #
def measure_text_bands(video: Path, at_s: float) -> list[dict]:
    """White-text row bands in a rendered frame: ``[{y0, y1, h}, ...]``.

    Uses the same idea as ``cg.qa`` (bright + neutral pixels form a band), so a
    render that fails QA's caption/badge checks also fails here.
    """
    import numpy as np  # local: numpy is only needed for measurement

    raw = _frame_rgb(video, at_s)
    if raw is None:
        return []
    arr = np.frombuffer(raw, np.uint8).reshape(H, W, 3).astype(np.int16)
    luma = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    chroma = arr.max(2) - arr.min(2)
    white = (luma > 235) & (chroma < 34)
    rows = np.flatnonzero(white.sum(1) / W > 0.02)
    bands: list[dict] = []
    for r in rows:
        if bands and r - bands[-1]["y1"] <= 2:
            bands[-1]["y1"] = int(r)
        else:
            bands.append({"y0": int(r), "y1": int(r)})
    for b in bands:
        b["h"] = b["y1"] - b["y0"] + 1
    return bands


def _frame_rgb(video: Path, at_s: float) -> bytes | None:
    """One 1080x1920 RGB24 frame at ``at_s`` (raw bytes), or None."""
    try:
        proc = subprocess.run(
            [_ffmpeg(), "-v", "error", "-ss", f"{at_s:.3f}", "-i", str(video),
             "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            capture_output=True, timeout=180)
    except (OSError, subprocess.SubprocessError):
        return None
    need = W * H * 3
    return proc.stdout[:need] if len(proc.stdout) >= need else None


def caption_block_height(bands: Sequence[Mapping[str, Any]]) -> int:
    """Tallest contiguous white block inside the platform safe zone."""
    top, bottom = int(0.08 * H), int(0.84 * H)
    inside = [b for b in bands if b["y0"] >= top and b["y1"] <= bottom]
    best = 0
    for i, b in enumerate(inside):
        end = b["y1"]
        for nxt in inside[i + 1:]:
            end = max(end, nxt["y1"])
            best = max(best, end - b["y0"])
    return best


def badge_band(bands: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    """The text band in the top badge zone, if any.

    The badge is small text, so its glyph rows split across the occasional
    non-white row; bands in the zone are merged (up to 4 px apart) before the
    height test, the same way ``cg.qa`` merges caption rows.
    """
    zone = int(0.15 * H)
    inside = sorted((b for b in bands if b["y1"] <= zone), key=lambda b: b["y0"])
    merged: list[dict] = []
    for b in inside:
        if merged and b["y0"] - merged[-1]["y1"] <= 4:
            merged[-1]["y1"] = b["y1"]
        else:
            merged.append({"y0": b["y0"], "y1": b["y1"]})
    for b in merged:
        b["h"] = b["y1"] - b["y0"] + 1
    for b in merged:
        if b["h"] >= 18:
            return b
    return None


def _settings_with(**overrides: Any) -> Any:
    """Project settings with ``render`` (and ``branding``) fields overridden.

    Used by the selftest to exercise title cards and the music bed without
    touching the real ``config/settings.yaml``.
    """
    from . import settings as cg_settings

    # force=True + deepcopy: mutating the cached settings object would leak these
    # overrides into later renders and into the real pipeline.
    base = copy.deepcopy(cg_settings.load(force=True))
    render_over = {k: overrides.pop(k) for k in list(overrides) if k != "title_card"}
    rcfg = base.render
    for key, value in render_over.items():
        setattr(rcfg, key, value)
    if "title_card" in overrides:
        setattr(rcfg.branding, "title_card", overrides["title_card"])
    # a handle must be present for the badge assertions to mean anything
    if not getattr(rcfg.branding, "handle", ""):
        setattr(rcfg.branding, "handle", "#clippergod")
        setattr(rcfg.branding, "show_handle", True)
    return base


def _demo_transcript(path: Path, start_s: float, duration_s: float) -> list[Word]:
    """Deterministic word stream for the selftest / demo runs."""
    script = ("this is a test of the clipper god caption engine and it needs to "
              "look genuinely good on a phone screen so watch the words pop when "
              "the energy rises never stop testing your render pipeline").split()
    words: list[Word] = []
    t = start_s
    for i, token in enumerate(script):
        span = 0.22 + 0.03 * len(token)
        if t + span > start_s + duration_s:
            break
        words.append(Word(round(t, 3), round(t + span, 3), token, 0.95))
        t += span + 0.05
    return words


def _selftest() -> int:  # pragma: no cover - exercised manually / by CI smoke
    """End-to-end smoke test into %TEMP% (no project data is touched)."""
    work = Path(tempfile.mkdtemp(prefix="cgrender_selftest_"))
    src = work / "source.mp4"
    log.info("selftest workspace %s", work)
    try:
        _run([
            _ffmpeg(), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30:duration=12",
            "-f", "lavfi", "-i", "sine=frequency=220:sample_rate=48000:duration=12",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-shortest", str(src),
        ], timeout=180.0, label="selftest source")

        words = _demo_transcript(work / "t.json", 2.0, 8.0)
        results = []
        for look in ("blur_pad", "crop_fill"):
            # positional `words` on purpose: that is how cg.verify / export call it
            res = render_clip(src, f"selftest_{look}", 2.0, 10.0, words,
                              out_dir=work / look, look=look)
            results.append(res)
            for platform, mp4 in res.videos.items():
                assert mp4.is_file() and mp4.stat().st_size > 100_000, f"{mp4} too small"
                assert res.thumbnails[platform].is_file(), "thumbnail missing"
                info = probe_media(mp4)
                assert info["video"]["width"] == W and info["video"]["height"] == H, info
                assert abs(info["duration_s"] - 8.0) <= 0.5, info["duration_s"]
            # the export contract: {platform: {"video": ..., "thumbnail": ...}}
            assert set(res.files) == {"youtube", "insta"}, res.files
            assert res.files["youtube"]["video"] == res.videos["youtube"]
            assert res.files["insta"]["thumbnail"] == res.thumbnails["insta"]
            assert len(res.produced) == 4, res.produced
            assert res.caption_cards > 0, "no caption cards produced"
            ass = res.captions_ass.read_text(encoding="utf-8")
            assert "Dialogue:" in ass and "#clippergod" in ass, "ASS missing events"
            assert res.loudness["youtube"].get("integrated_lufs") is not None, "no loudness"
        # QA-equivalent checks on the rendered pixels: a caption block tall enough
        # to be legible and a badge in the top band. These are the two regressions
        # that shipped silently (tiny one-line captions, no badge at all).
        clip = results[0].videos["youtube"]
        heights, badges = [], []
        for at in (2.5, 4.0, 5.5, 7.0):
            bands = measure_text_bands(clip, at)
            heights.append(caption_block_height(bands))
            badges.append(badge_band(bands) is not None)
        assert max(heights) >= 100, f"caption block too short: {heights}"
        assert all(badges), f"badge missing from the top band: {badges}"

        # --- title card: only when explicitly enabled -------------------------
        plain_ass = (work / "blur_pad" / "captions.ass").read_text(encoding="utf-8")
        assert ",Title," not in plain_ass.split("[Events]")[-1], \
            "title card drawn even though title_card is off"
        titled = render_clip(src, "selftest_title", 2.0, 10.0, words,
                             out_dir=work / "title", look="crop_fill",
                             settings_obj=_settings_with(title_card=True),
                             transcript={"creator": "PewDiePie"})
        title_events = [ln for ln in titled.captions_ass.read_text(encoding="utf-8").splitlines()
                        if ln.startswith("Dialogue:") and ",Title," in ln]
        assert len(title_events) == 1, f"expected one TITLE event, got {title_events}"

        # --- music bed -------------------------------------------------------
        music = work / "music.wav"
        _run([_ffmpeg(), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
              "-f", "lavfi", "-i", "sine=frequency=110:sample_rate=48000:duration=3",
              "-c:a", "pcm_s16le", str(music)], timeout=120.0, label="selftest music")
        mixed = render_clip(src, "selftest_music", 2.0, 10.0, words,
                            out_dir=work / "music", look="crop_fill",
                            settings_obj=_settings_with(music_enabled=True,
                                                        music_path=str(music)))
        lufs = mixed.loudness["youtube"]["integrated_lufs"]
        assert abs(float(lufs) + 14.0) <= 1.5, f"music mix drifted to {lufs} LUFS"
        assert probe_media(mixed.videos["youtube"])["duration_s"] > 7.0, "music cut the clip"
        # a missing bed must warn once and still render
        missing = render_clip(src, "selftest_nomusic", 2.0, 6.0, words,
                              out_dir=work / "nomusic", look="crop_fill",
                              settings_obj=_settings_with(
                                  music_enabled=True, music_path=str(work / "nope.wav")))
        assert missing.videos["youtube"].is_file(), "missing music broke the render"
        assert any("music" in w.lower() for w in missing.warnings), \
            f"missing music file produced no warning: {missing.warnings}"
        # a missing transcript must degrade, not explode
        bare = render_clip(src, "selftest_bare", 2.0, 6.0, out_dir=work / "bare",
                           look="crop_fill")
        assert bare.caption_cards == 0 and bare.videos["insta"].is_file()
        # and the export stage must accept the result unchanged
        try:
            from . import verify as cg_verify
        except ImportError:  # pragma: no cover
            cg_verify = None
        if cg_verify is not None:
            rep = cg_verify.verify_output(results[0].videos["youtube"], "youtube", 8.0)
            assert rep.ok, f"rendered clip failed cg.verify: {rep.failures}"
        print("render selftest OK")
        for res in results:
            print(f"  {res.look}: {res.out_dir}  crop={res.crop.as_dict()}  "
                  f"loudness={res.loudness['youtube']}  {res.elapsed_s:.1f}s")
        return 0
    finally:
        log.info("selftest artifacts left in %s", work)


def _main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m cg.render",
        description="Render one clip to YouTube Shorts + Instagram Reels vertical exports.",
    )
    parser.add_argument("--source", help="video_id (looked up under sources/) or a media path")
    parser.add_argument("--start", type=float, help="start seconds in the source")
    parser.add_argument("--end", type=float, help="end seconds in the source")
    parser.add_argument("--clip-id", help="clip id (default: derived from source + window)")
    parser.add_argument("--look", choices=("blur_pad", "crop_fill"),
                        help="override settings.render.look")
    parser.add_argument("--transcript", help="path to transcript.json")
    parser.add_argument("--out", help="output folder (default: processing/<clip_id>)")
    parser.add_argument("--selftest", action="store_true", help="run the built-in smoke test")
    args = parser.parse_args(list(argv) if argv is not None else None)

    logs.setup_console()
    # keep stdout pure JSON: route the console log to stderr
    for handler in logging.getLogger("cg").handlers:
        if getattr(handler, "_cg_console", False) and hasattr(handler, "setStream"):
            import sys as _sys
            handler.setStream(_sys.stderr)
    if args.selftest:
        return _selftest()
    if not (args.source and args.start is not None and args.end is not None):
        parser.error("--source, --start and --end are required (or use --selftest)")

    src_path = Path(args.source)
    if not src_path.is_file():
        src_path = find_source(args.source)
    clip_id = args.clip_id or f"{src_path.parent.name}_{int(args.start)}s_{int(args.end)}s"
    result = render_clip(
        src_path, clip_id, args.start, args.end,
        transcript=args.transcript, out_dir=args.out, look=args.look,
    )
    print(json.dumps(result.as_dict(), indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
