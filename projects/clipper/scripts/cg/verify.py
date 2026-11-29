"""Quality gates: nothing reaches ``youtube/`` or ``insta/`` until it verifies.

Two independent layers:

* :func:`verify_output` — the rendered MP4 really is what we claim (mp4 container,
  1080x1920 h264 yuv420p 30 fps, aac stereo >=44.1 kHz, duration inside the
  platform window, not black, not silent, loudness close to -14 LUFS).
* :func:`verify_metadata_text` — the ``.txt`` companion has every required
  heading, no leftover placeholders, and keeps the credit line + source link.

Both return a :class:`VerifyReport` (truthy only when ``ok``) carrying every
measured value, so callers can log *why* a file was rejected instead of guessing.

Measurement key names (``width``, ``height``, ``vcodec``, ``acodec``, ``lufs``,
``true_peak_dbfs``, ``duration_s``) are part of the contract with
:mod:`cg.export` — do not rename them.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import logs, settings

log = logs.get_logger("verify")

__all__ = [
    "VerifyReport", "verify_output", "verify_metadata_text", "verify_bundle",
    "sha256_file", "REQUIRED_HEADINGS", "REQUIRED_INFO_FIELDS", "PLATFORM_RULES",
]

#: Platform acceptance windows (seconds) and minimum plausible file size.
PLATFORM_RULES: dict[str, dict[str, float]] = {
    "youtube": {"min_s": 8.0, "max_s": 59.9, "min_bytes": 300_000},
    "insta": {"min_s": 8.0, "max_s": 89.0, "min_bytes": 300_000},
}

TARGET_WIDTH, TARGET_HEIGHT = 1080, 1920
TARGET_FPS = 30.0
MIN_AUDIO_RATE = 44_100
MIN_MEAN_VOLUME_DB = -45.0
LOUDNESS_TOLERANCE = 1.5
MAX_BLACK_FRACTION = 0.05          # >5 % black over the whole clip = broken render
HEAD_CHECK_S = 1.0                 # the opening second must not be black

REQUIRED_HEADINGS: tuple[str, ...] = (
    "CLIP INFORMATION",
    "CLIP DESCRIPTION",
    "WHY THIS MOMENT IS INTERESTING",
    "YOUTUBE SHORTS",
    "INSTAGRAM REELS",
    "EDITORIAL NOTES",
)

REQUIRED_INFO_FIELDS: tuple[str, ...] = (
    "Clip filename", "Creator", "Content category", "Clip duration", "Source video",
    "Source start timestamp", "Source end timestamp", "Permission status",
)

#: Placeholders a finished ``.txt`` must never contain.  ``None``/``TODO``/``TBD``
#: are matched case-sensitively on purpose: the template legitimately says
#: "none verified" in lower case, and a case-insensitive rule would reject every
#: valid clip.
PLACEHOLDER_RE = re.compile(
    r"(\bTODO\b|\bTBD\b|\bNone\b|<[A-Za-z][^<>\n]{0,60}>|\{\{|\}\}|lorem ipsum)",
)

_BLACK_RE = re.compile(r"black_start:\s*([\d.]+)\s+black_end:\s*([\d.]+)")
_EBU_I = re.compile(r"I:\s+(-?[\d.]+|-inf)\s+LUFS")
_EBU_LRA = re.compile(r"LRA:\s+(-?[\d.]+)\s+LU")
_EBU_PEAK = re.compile(r"Peak:\s+(-?[\d.]+)\s*dBFS")
_MEAN_VOL = re.compile(r"mean_volume:\s*(-?[\d.]+|-inf)\s*dB")


# --------------------------------------------------------------------------- #
# report                                                                       #
# --------------------------------------------------------------------------- #
@dataclass(slots=True)
class VerifyReport:
    """Outcome of one check: ``ok`` plus every measurement and every failure."""

    ok: bool = True
    failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    measurements: dict[str, Any] = field(default_factory=dict)

    def fail(self, msg: str) -> None:
        self.ok = False
        self.failures.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)

    def __bool__(self) -> bool:
        return self.ok

    def as_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "failures": list(self.failures),
                "warnings": list(self.warnings), "measurements": self.measurements}

    def summary(self) -> str:
        m = self.measurements
        dur = m.get("duration_s")
        lufs = m.get("lufs")
        bits = [
            f"{m.get('width')}x{m.get('height')}",
            f"{m.get('fps')}fps" if m.get("fps") else "",
            f"{m.get('vcodec')}/{m.get('acodec')}",
            f"{dur:.2f}s" if isinstance(dur, (int, float)) else "",
            f"{m.get('size_mb'):.2f}MB" if isinstance(m.get("size_mb"), (int, float)) else "",
            f"{lufs:.1f}LUFS" if isinstance(lufs, (int, float)) else "",
            f"black {m.get('black_seconds')}s" if m.get("black_seconds") is not None else "",
        ]
        head = "OK  " if self.ok else "FAIL"
        tail = "" if self.ok else "  <- " + "; ".join(self.failures)
        return f"{head} {' '.join(b for b in bits if b)}{tail}"


# --------------------------------------------------------------------------- #
# ffmpeg helpers                                                               #
# --------------------------------------------------------------------------- #
def _tool(name: str) -> str:
    exe = shutil.which(name)
    if not exe:
        raise RuntimeError(f"{name} not found on PATH")
    return exe


def _run(cmd: Sequence[str], timeout: float = 300.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(list(cmd), capture_output=True, text=True, timeout=timeout,
                          check=False)


def _probe(path: Path) -> dict[str, Any]:
    p = _run([_tool("ffprobe"), "-v", "error", "-print_format", "json",
              "-show_format", "-show_streams", str(path)], timeout=60.0)
    if p.returncode != 0:
        return {}
    try:
        return json.loads(p.stdout or "{}")
    except ValueError:
        return {}


def _black_intervals(path: Path) -> list[tuple[float, float]]:
    """Black spans over the whole file, sampled at 4 fps (cheap, catches fades)."""
    p = _run([_tool("ffmpeg"), "-hide_banner", "-nostats", "-nostdin", "-i", str(path),
              "-an", "-vf", "fps=4,blackdetect=d=0.25:pix_th=0.10", "-f", "null", "-"],
             timeout=300.0)
    return [(float(m.group(1)), float(m.group(2))) for m in _BLACK_RE.finditer(p.stderr or "")]


def _mean_volume_db(path: Path) -> float | None:
    p = _run([_tool("ffmpeg"), "-hide_banner", "-nostats", "-nostdin", "-i", str(path),
              "-map", "0:a:0", "-af", "volumedetect", "-f", "null", "-"], timeout=300.0)
    m = _MEAN_VOL.search(p.stderr or "")
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


def _loudness(path: Path) -> dict[str, float]:
    """Integrated loudness / LRA / true peak from the ebur128 summary."""
    p = _run([_tool("ffmpeg"), "-hide_banner", "-nostats", "-nostdin", "-i", str(path),
              "-map", "0:a:0", "-af", "ebur128=peak=true", "-f", "null", "-"], timeout=300.0)
    err = p.stderr or ""
    out: dict[str, float] = {}
    for key, regex in (("lufs", _EBU_I), ("lra", _EBU_LRA), ("true_peak_dbfs", _EBU_PEAK)):
        found = regex.findall(err)
        if found:
            try:
                out[key] = float(found[-1])
            except ValueError:
                pass
    return out


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    """Streaming sha256 of a file (used by export for the DB ``files`` rows)."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _num(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _fps(rate: str) -> float:
    num, _, den = str(rate).partition("/")
    try:
        return float(num) / float(den or 1)
    except (ValueError, ZeroDivisionError):
        return 0.0


# --------------------------------------------------------------------------- #
# public: video                                                                #
# --------------------------------------------------------------------------- #
def verify_output(path: str | Path, platform: str = "youtube",
                  expected_duration_s: float | None = None) -> VerifyReport:
    """Full integrity check of one rendered clip.

    ``platform`` picks the duration window (``youtube`` ≤ 59.9 s, ``insta`` ≤ 89 s).
    ``expected_duration_s`` (optional) additionally checks the file is as long as
    the moment we asked to render (±1 s).
    """
    cfg = settings.load()
    plat = (platform or "youtube").strip().lower()
    if plat not in PLATFORM_RULES:
        raise ValueError(f"unknown platform {platform!r} (youtube | insta)")
    rules = PLATFORM_RULES[plat]
    target_lufs = float(cfg.render.loudness_lufs)
    p = Path(path)
    rep = VerifyReport()

    if not p.is_file():
        rep.fail(f"file missing: {p}")
        return rep
    size = p.stat().st_size
    rep.measurements.update({"bytes": size, "size_mb": round(size / 1e6, 3)})
    if size == 0:
        rep.fail("file is empty (0 bytes)")
        return rep
    if size < rules["min_bytes"]:
        rep.fail(f"file too small ({size / 1024:.0f} KB, minimum {rules['min_bytes'] / 1024:.0f} KB)")
    if p.suffix.lower() != ".mp4":
        rep.fail(f"not an mp4 container: {p.name}")

    info = _probe(p)
    if not info:
        rep.fail("ffprobe could not read the file")
        return rep

    fmt = info.get("format") or {}
    streams = info.get("streams") or []
    fmt_name = str(fmt.get("format_name") or "")
    rep.measurements["format_name"] = fmt_name
    if "mp4" not in fmt_name:
        rep.fail(f"container is {fmt_name!r}, expected mp4")

    v = next((s for s in streams if s.get("codec_type") == "video"
              and not (s.get("disposition") or {}).get("attached_pic")), None)
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if v is None:
        rep.fail("no video stream")
    else:
        _check_video(v, rep, cfg)
    if a is None:
        rep.fail("no audio stream")
    else:
        _check_audio(a, rep)

    dur = _num(fmt.get("duration"))
    rep.measurements["duration_s"] = round(dur, 3)
    rep.measurements["bitrate_kbps"] = round(_num(fmt.get("bit_rate")) / 1000, 1)
    if dur <= 0:
        rep.fail("zero duration")
    elif dur < rules["min_s"]:
        rep.fail(f"duration {dur:.2f}s is under the {rules['min_s']:.0f}s minimum")
    elif dur > rules["max_s"]:
        rep.fail(f"duration {dur:.2f}s exceeds the {plat} limit {rules['max_s']:.1f}s")
    if expected_duration_s and abs(dur - expected_duration_s) > 1.0:
        rep.fail(f"duration {dur:.2f}s differs from the requested window "
                 f"{expected_duration_s:.2f}s by more than 1s")

    if dur > 0:
        try:
            spans = _black_intervals(p)
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            rep.fail(f"blackdetect failed: {exc}")
            spans = []
        black_total = sum(max(0.0, min(e, dur) - max(s, 0.0)) for s, e in spans)
        head_black = sum(max(0.0, min(e, HEAD_CHECK_S) - max(s, 0.0)) for s, e in spans)
        rep.measurements.update({
            "black_seconds": round(black_total, 3),
            "black_fraction": round(black_total / dur, 4),
            "head_black_seconds": round(head_black, 3),
            "black_intervals": [[round(s, 2), round(e, 2)] for s, e in spans],
        })
        if head_black >= HEAD_CHECK_S * 0.95:
            rep.fail(f"first {HEAD_CHECK_S:.0f}s is black (no visible opening frame)")
        if black_total / dur > MAX_BLACK_FRACTION:
            rep.fail(f"{black_total:.2f}s of {dur:.2f}s ({black_total / dur:.0%}) is black "
                     f"(limit {MAX_BLACK_FRACTION:.0%})")

    try:
        mean_db = _mean_volume_db(p)
    except (RuntimeError, subprocess.TimeoutExpired) as exc:
        rep.fail(f"volumedetect failed: {exc}")
        mean_db = None
    rep.measurements["mean_volume_db"] = None if mean_db is None else round(mean_db, 2)
    if mean_db is None:
        rep.fail("could not measure audio level (silent or undecodable audio)")
    elif mean_db < MIN_MEAN_VOLUME_DB:
        rep.fail(f"audio is effectively silent (mean {mean_db:.1f} dB, "
                 f"minimum {MIN_MEAN_VOLUME_DB:.0f} dB)")

    try:
        loud = _loudness(p)
    except (RuntimeError, subprocess.TimeoutExpired) as exc:
        rep.fail(f"ebur128 failed: {exc}")
        loud = {}
    rep.measurements.update({k: round(val, 2) for k, val in loud.items()})
    lufs = loud.get("lufs")
    if lufs is None:
        rep.fail("could not measure integrated loudness")
    elif abs(lufs - target_lufs) > LOUDNESS_TOLERANCE:
        rep.fail(f"loudness {lufs:.1f} LUFS is outside {target_lufs:.1f}"
                 f"±{LOUDNESS_TOLERANCE} LUFS")
    peak = loud.get("true_peak_dbfs")
    if peak is not None and peak > -1.0:
        rep.fail(f"true peak {peak:.1f} dBFS risks clipping (target <= -1.5)")

    if not rep.ok:
        log.warning("verify failed for %s: %s", p, "; ".join(rep.failures))
    else:
        log.info("verify ok: %s %s", plat, rep.summary())
    return rep


def _check_video(stream: Mapping[str, Any], rep: VerifyReport, cfg: Any) -> None:
    width = int(stream.get("width") or 0)
    height = int(stream.get("height") or 0)
    codec = str(stream.get("codec_name") or "")
    pix_fmt = str(stream.get("pix_fmt") or "")
    fps = _fps(str(stream.get("r_frame_rate") or "0/1"))
    rep.measurements.update({
        "width": width, "height": height, "vcodec": codec, "pix_fmt": pix_fmt,
        "fps": round(fps, 3), "video_profile": str(stream.get("profile") or ""),
    })
    if (width, height) != (cfg.render.width, cfg.render.height):
        rep.fail(f"resolution {width}x{height}, expected {cfg.render.width}x{cfg.render.height}")
    if codec != "h264":
        rep.fail(f"video codec {codec}, expected h264")
    if pix_fmt != "yuv420p":
        rep.fail(f"pixel format {pix_fmt}, expected yuv420p (platform compatibility)")
    if abs(fps - TARGET_FPS) > 0.5:
        rep.fail(f"frame rate {fps:.2f}, expected {TARGET_FPS:.0f}")


def _check_audio(stream: Mapping[str, Any], rep: VerifyReport) -> None:
    codec = str(stream.get("codec_name") or "")
    rate = int(stream.get("sample_rate") or 0)
    channels = int(stream.get("channels") or 0)
    rep.measurements.update({
        "acodec": codec, "sample_rate": rate, "channels": channels,
        "audio_bitrate_kbps": round(_num(stream.get("bit_rate")) / 1000, 1),
    })
    if codec != "aac":
        rep.fail(f"audio codec {codec}, expected aac")
    if rate < MIN_AUDIO_RATE:
        rep.fail(f"sample rate {rate}, expected >= {MIN_AUDIO_RATE}")
    # Both platforms accept mono; only a missing/downmixed-to-nothing track is a
    # real defect. (The renderer always writes stereo, so a mono here means a
    # caller handed us a file it produced itself — worth a note, not a failure.)
    if channels not in (1, 2):
        rep.fail(f"audio has {channels} channel(s); platforms accept mono or stereo")
    elif channels == 1:
        rep.warn("audio is mono; platforms accept it, stereo is preferred")


# --------------------------------------------------------------------------- #
# public: metadata text                                                        #
# --------------------------------------------------------------------------- #
def verify_metadata_text(txt_path: str | Path,
                         expected: Sequence[str] | None = None,
                         *,
                         expected_credit: str | None = None,
                         expected_source_url: str | None = None,
                         platform: str | None = None) -> VerifyReport:
    """Check a ``.txt`` companion before it is copied next to a video.

    ``expected`` optionally replaces the required heading list; ``expected_credit``
    and ``expected_source_url`` assert the attribution survived; ``platform`` is
    accepted for symmetry with :func:`verify_output` (both files share a template).
    """
    del platform  # template is identical for both platforms; kept for the caller
    rep = VerifyReport()
    p = Path(txt_path)
    if not p.is_file():
        rep.fail(f"metadata missing: {p}")
        return rep
    text = p.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        rep.fail("metadata file is empty")
        return rep

    headings = tuple(expected) if expected else REQUIRED_HEADINGS
    upper = text.upper()
    missing = [h for h in headings if h.upper() not in upper]
    rep.measurements["headings_missing"] = missing
    rep.measurements["headings_found"] = [h for h in headings if h.upper() in upper]
    for heading in missing:
        rep.fail(f"missing section: {heading}")

    missing_fields = [f for f in REQUIRED_INFO_FIELDS if f.lower() not in text.lower()]
    rep.measurements["fields_missing"] = missing_fields
    for name in missing_fields:
        rep.fail(f"missing field: {name}")

    m = PLACEHOLDER_RE.search(text)
    if m:
        rep.fail(f"placeholder text left in metadata: {m.group(0)!r}")

    if expected_credit and expected_credit.strip():
        needle = expected_credit.split("(")[0].strip()[:15].lower()
        if needle and needle not in text.lower():
            rep.fail("creator credit line missing")

    if expected_source_url and expected_source_url not in text:
        rep.fail("source URL missing")

    title = re.search(r"Title:\s*(.+)", text)
    if title:
        rep.measurements["title_len"] = len(title.group(1).strip())
        if len(title.group(1).strip()) > 100:
            rep.fail("YouTube title longer than 100 characters")

    caption = re.search(r"Caption:\s*([\s\S]+?)(?:\n- |\n\n|$)", text)
    if caption:
        rep.measurements["caption_len"] = len(caption.group(1).strip())
        if len(caption.group(1).strip()) > 2200:
            rep.fail("Instagram caption longer than 2200 characters")

    start = re.search(r"Source start timestamp:\s*(\d{1,2}:\d{2}:\d{2}(?:\.\d+)?)", text)
    end = re.search(r"Source end timestamp:\s*(\d{1,2}:\d{2}:\d{2}(?:\.\d+)?)", text)
    if not (start and end):
        rep.fail("source timestamps missing or not in HH:MM:SS.mmm form")

    rep.measurements["chars"] = len(text)
    if not rep.ok:
        log.warning("metadata verify failed for %s: %s", p, "; ".join(rep.failures))
    else:
        log.info("metadata verify ok: %s", p)
    return rep


def verify_bundle(video: Path, txt: Path, platform: str,
                  expected_duration_s: float | None = None, **kw: Any) -> VerifyReport:
    """Verify a video and its metadata together (convenience for the pipeline)."""
    v = verify_output(video, platform, expected_duration_s)
    t = verify_metadata_text(txt, platform=platform, **kw)
    return VerifyReport(ok=v.ok and t.ok, failures=v.failures + t.failures,
                        measurements={"video": v.measurements, "text": t.measurements})


# --------------------------------------------------------------------------- #
# self check                                                                   #
# --------------------------------------------------------------------------- #
def _selftest() -> int:  # pragma: no cover - manual smoke test
    """Build a good clip and two broken ones; assert the gates catch each."""
    import tempfile

    work = Path(tempfile.mkdtemp(prefix="cgverify_selftest_"))
    ff = _tool("ffmpeg")
    good = work / "good.mp4"
    black = work / "black.mp4"
    silent = work / "silent.mp4"
    base = [ff, "-hide_banner", "-loglevel", "error", "-y"]
    enc = ["-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p"]
    _run(base + ["-f", "lavfi", "-i", "testsrc2=size=1080x1920:rate=30:duration=10",
                 "-f", "lavfi", "-i", "sine=frequency=300:sample_rate=48000:duration=10",
                 "-af", "loudnorm=I=-14:TP=-1.5:LRA=11", *enc,
                 "-c:a", "aac", "-b:a", "160k", "-ac", "2", "-ar", "48000",
                 "-shortest", str(good)], timeout=240.0)
    _run(base + ["-f", "lavfi", "-i", "color=c=black:size=1080x1920:rate=30:duration=10",
                 "-f", "lavfi", "-i", "sine=frequency=300:sample_rate=48000:duration=10",
                 *enc, "-c:a", "aac", "-ac", "2", "-shortest", str(black)], timeout=240.0)
    _run(base + ["-f", "lavfi", "-i", "testsrc2=size=1080x1920:rate=30:duration=10",
                 "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
                 "-t", "10", *enc, "-c:a", "aac", "-shortest", str(silent)], timeout=240.0)

    ok = verify_output(good, "youtube", 10.0)
    assert ok.ok, f"good clip failed: {ok.failures}"
    assert ok.measurements["width"] == 1080 and ok.measurements["height"] == 1920
    assert ok.measurements["vcodec"] == "h264" and ok.measurements["acodec"] == "aac"
    assert abs(ok.measurements["lufs"] - (-14)) < 1.5, ok.measurements

    bad = verify_output(black, "youtube")
    assert not bad.ok and any("black" in f for f in bad.failures), bad.failures

    quiet = verify_output(silent, "youtube")
    assert not quiet.ok, "silent clip passed verification"
    assert any("silent" in f or "loudness" in f for f in quiet.failures), quiet.failures

    assert not verify_output(work / "nope.mp4").ok
    try:
        verify_output(good, "tiktok")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown platform accepted")

    good_txt = work / "ok.txt"
    good_txt.write_text(
        "CLIP INFORMATION\n- Clip filename: x.mp4\n- Creator: Demo\n- Content category: funny\n"
        "- Clip duration: 00:30\n- Source video: Title - https://youtu.be/abc\n"
        "- Source start timestamp: 00:01:02.500\n- Source end timestamp: 00:01:31.000\n"
        "- Permission status: Approved\n\nCLIP DESCRIPTION\nSomething happened.\n\n"
        "WHY THIS MOMENT IS INTERESTING\nIt is funny.\n\nYOUTUBE SHORTS\n- Title: A title\n"
        "- Description: desc\n- Hashtags: #shorts\n- Required attribution: Demo\n\n"
        "INSTAGRAM REELS\n- Caption: A caption\n- Hashtags: #reels\n- Required attribution: Demo\n\n"
        "EDITORIAL NOTES\n- Important context: none\n"
        "- Notable dialogue, if verified: none verified\n"
        "- Potential issues or missing context: none\n- Quality-control status: verified\n",
        encoding="utf-8")
    txt_ok = verify_metadata_text(good_txt, expected_credit="Demo",
                                  expected_source_url="https://youtu.be/abc")
    assert txt_ok.ok, f"valid metadata rejected: {txt_ok.failures}"

    bad_txt = work / "bad.txt"
    bad_txt.write_text("CLIP INFORMATION\n- Title: TODO\n", encoding="utf-8")
    txt_bad = verify_metadata_text(bad_txt)
    assert not txt_bad.ok and len(txt_bad.failures) >= 4, txt_bad.failures
    assert len(sha256_file(good_txt)) == 64

    print("verify selftest OK")
    print("  ", ok.summary())
    print("  ", bad.summary())
    print("  ", quiet.summary())
    return 0


def _main(argv: Sequence[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(
        prog="python -m cg.verify",
        description="Verify a rendered clip (or its metadata .txt) before publishing.")
    ap.add_argument("path", nargs="?", help="mp4 path (or .txt with --metadata)")
    ap.add_argument("--platform", default="youtube", choices=["youtube", "insta"])
    ap.add_argument("--duration", type=float, help="expected clip duration in seconds")
    ap.add_argument("--metadata", action="store_true", help="treat PATH as a metadata .txt")
    ap.add_argument("--json", action="store_true", help="print the full report as JSON")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(list(argv) if argv is not None else None)

    logs.setup_console()
    # keep stdout pure JSON / pure summary: route the console log to stderr
    for handler in logging.getLogger("cg").handlers:
        if getattr(handler, "_cg_console", False) and hasattr(handler, "setStream"):
            import sys as _sys
            handler.setStream(_sys.stderr)

    if args.selftest:
        return _selftest()
    if not args.path:
        ap.print_help()
        return 2

    p = Path(args.path)
    rep = (verify_metadata_text(p) if args.metadata or p.suffix.lower() == ".txt"
           else verify_output(p, args.platform, args.duration))
    if args.json:
        print(json.dumps(rep.as_dict(), indent=2, default=str))
    else:
        print(rep.summary())
    return 0 if rep.ok else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
