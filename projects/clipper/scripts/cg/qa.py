"""Independent, measurement-only QA for a vertical clip.

    python -m cg.qa <file.mp4> [--json]
    python -m cg.qa --selftest

Exit 0 = PASS, 1 = FAIL, 2 = usage error.

Everything is measured from ONE rawvideo decode at 270x480 (yuv420p) plus one
ffprobe and one cropdetect pass; numpy does the rest. There is no OCR and no
vision model, so the numbers below prove *layout and signal* facts (geometry,
padding, chroma, blackness, text bands, badge persistence) -- never that the
caption text is correct or that the badge is the right logo. Those still need a
human or a vision model; this tool only refuses to lie about what it measured.

ponytail: these are heuristics on downsampled pixels, tuned in LIMITS. They are
honest measurements, not content recognition -- retune LIMITS per project rather
than growing the code.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np

__all__ = ["analyse", "main", "_selftest"]

FFMPEG = "ffmpeg"
FFPROBE = "ffprobe"

#: Analysis grid. 1080x1920 clips land on an exact 4x reduction.
SW, SH = 270, 480

#: One table for every threshold, so a human can retune without reading code.
LIMITS = {
    "content_ratio_min": 0.80,     # content box smaller than this in an axis => padding suspected
    "padding_detail_min": 2.0,     # stddev of 8x8 block means; blur fill > 2, dead padding ~0-1
    "chroma_p99_min": 8.0,         # |U-128| / |V-128| p99 below this => greyscale
    "black_luma": 12.0,            # frame mean luma below this counts as black
    "black_fraction_max": 0.10,
    "black_run_max_s": 1.5,
    "caption_height_min": 100,     # full-res px; the combined caption BLOCK height
    "caption_block_min": 100,      # a caption block is >=2 lines of ~50px glyphs
    "caption_line_min": 30,        # one rendered caption line is at least this tall
    "caption_block_max_gap": 90,   # lines further apart than this are not one card
    "caption_gap_rows": 24,        # merge caption rows across the gaps inside one glyph/line
    "caption_frame_frac_min": 0.60,
    "badge_persist_min": 0.70,
    "safe_top": 0.08,
    "safe_bottom": 0.84,
    "band_frac": 0.15,             # top/bottom band searched for the badge
    "bright": 200,                 # luma above this counts as burned-in text (white, post-encode)
    "bright_row_frac": 0.02,       # row needs this share of bright px to be a text row
    "caption_white_frac": 0.80,    # caption glyphs are white; background highlights are not
    "badge_h_min_px": 18,          # a 4px bright run is a highlight edge, not text
    "badge_w_min_px": 40,
    "badge_width_max_frac": 0.60,  # a handle like "#clippergod" is not tiny
    "badge_col_persist": 0.60,     # column must be white in this share of frames
    "warning_len_min": 0,          # placeholder kept for backwards-compatible callers
    "samples": 10,                 # frames used for colour / captions / badge
    "black_fps": 4.0,              # sampling rate for the blackness sweep
}


# --------------------------------------------------------------------------- #
# process helpers
# --------------------------------------------------------------------------- #
def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, errors="replace")


def _need_tools() -> None:
    for tool in (FFMPEG, FFPROBE):
        if not shutil.which(tool):
            raise SystemExit(f"qa: {tool} not found on PATH")


def _fps(text: str) -> float:
    try:
        return float(Fraction(text))
    except (ValueError, ZeroDivisionError):
        return 0.0


# --------------------------------------------------------------------------- #
# 1. geometry
# --------------------------------------------------------------------------- #
def probe(path: Path) -> dict:
    cp = _run([FFPROBE, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)])
    if cp.returncode != 0:
        raise SystemExit(f"qa: ffprobe failed on {path}: {cp.stderr.strip()[:300]}")
    data = json.loads(cp.stdout or "{}")
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if video is None:
        raise SystemExit(f"qa: no video stream in {path}")
    duration = data.get("format", {}).get("duration") or video.get("duration") or 0.0
    return {
        "width": int(video.get("width") or 0),
        "height": int(video.get("height") or 0),
        "fps": round(_fps(video.get("avg_frame_rate") or video.get("r_frame_rate") or "0"), 3),
        "vcodec": video.get("codec_name"),
        "acodec": audio.get("codec_name") if audio else None,
        "pix_fmt": video.get("pix_fmt"),
        "duration_s": round(float(duration), 3),
        "nb_frames": int(video.get("nb_frames") or 0),
        "size_bytes": int(data.get("format", {}).get("size") or 0),
    }


# --------------------------------------------------------------------------- #
# 2a. content box (ffmpeg cropdetect)
# --------------------------------------------------------------------------- #
def cropdetect(path: Path) -> dict | None:
    cp = _run([FFMPEG, "-hide_banner", "-nostats", "-v", "info", "-nostdin", "-i", str(path),
               "-an", "-sn", "-vf", "cropdetect=limit=24:round=2:reset=0", "-f", "null", "-"])
    box = None
    for line in (cp.stderr or "").splitlines():
        if "crop=" in line:
            tail = line[line.rindex("crop=") + 5:].split()[0]
            try:
                w, h, x, y = (int(v) for v in tail.split(":"))
            except ValueError:
                continue
            box = {"w": w, "h": h, "x": x, "y": y}
    return box


# --------------------------------------------------------------------------- #
# single decode pass
# --------------------------------------------------------------------------- #
def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            break
        buf += chunk
    return bytes(buf)


def decode(path: Path, geo: dict) -> dict:
    """One pass: every frame's mean luma, plus ~10 stored Y/U/V frames."""
    fps = geo["fps"] or 30.0
    total = geo["nb_frames"] or max(1, int(round(geo["duration_s"] * fps)))
    step = max(1, int(round(total / LIMITS["samples"])))
    bstep = max(1, int(round(fps / LIMITS["black_fps"])))

    ysize = SW * SH
    csize = (SW // 2) * (SH // 2)
    fsize = ysize + 2 * csize

    cmd = [FFMPEG, "-v", "error", "-nostdin", "-i", str(path), "-an", "-sn",
           "-vf", f"scale={SW}:{SH}:flags=area", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdout is not None

    luma: list[float] = []
    frames: list[dict] = []
    idx = 0
    try:
        while True:
            buf = _read_exact(proc.stdout, fsize)
            if len(buf) < fsize:
                break
            y = np.frombuffer(buf, np.uint8, ysize, 0).reshape(SH, SW)
            u = np.frombuffer(buf, np.uint8, csize, ysize).reshape(SH // 2, SW // 2)
            v = np.frombuffer(buf, np.uint8, csize, ysize + csize).reshape(SH // 2, SW // 2)
            if idx % bstep == 0:
                luma.append(float(y.mean()))
            if idx % step == 0 and len(frames) < LIMITS["samples"]:
                # Measure captions/badge at full resolution: at 270x480 a single
                # caption glyph row is darker than the 235 threshold and the whole
                # band collapses into a few pixels. Chroma is upscaled to match.
                hi = _hi_res(path, idx, geo)
                frames.append({"i": idx, "t": round(idx / fps, 3),
                               "Y": (hi[0] if hi is not None else y).copy(),
                               "U": (hi[1] if hi is not None else u).copy(),
                               "V": (hi[2] if hi is not None else v).copy()})
            idx += 1
    finally:
        proc.stdout.close()
        proc.wait()

    return {
        "frames": frames,
        "luma": np.asarray(luma, dtype=np.float64),
        "decoded": idx,
        "fps": fps,
        "black_step_s": bstep / fps,
        "sample_step": step,
    }


# --------------------------------------------------------------------------- #
# 1b. hi-res frames for text detection
# --------------------------------------------------------------------------- #
def _hi_res(path: Path, frame_index: int, geo: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """One full-resolution Y/U/V frame (glyph height can only be measured here)."""
    cmd = [FFMPEG, "-v", "error", "-nostdin", "-i", str(path), "-an", "-sn",
           "-vf", f"select=eq(n\\,{frame_index})", "-frames:v", "1",
           "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"]
    proc = subprocess.run(cmd, capture_output=True)
    data = proc.stdout or b""
    W, H = geo["width"], geo["height"]
    need = W * H + 2 * (W // 2) * (H // 2)
    if len(data) < need:
        return None
    y = np.frombuffer(data, np.uint8, W * H, 0).reshape(H, W)
    off = W * H
    csize = (W // 2) * (H // 2)
    u = np.frombuffer(data, np.uint8, csize, off).reshape(H // 2, W // 2)
    v = np.frombuffer(data, np.uint8, csize, off + csize).reshape(H // 2, W // 2)
    return y, u, v


# --------------------------------------------------------------------------- #
# 2b. letterbox vs blurred fill
# --------------------------------------------------------------------------- #
def _block_means(arr: np.ndarray) -> np.ndarray:
    bh, bw = (SH // 8) * 8, (SW // 8) * 8
    return arr[:bh, :bw].astype(np.float32).reshape(bh // 8, 8, bw // 8, 8).mean((1, 3))


def _detail(frame: dict, box: dict) -> float:
    """stddev of 8x8 block means in the region OUTSIDE the content box.

    Luma-only on purpose: a blurred colour fill and dead black padding differ in
    luma texture, but a *greyscale* source also has zero chroma, so mixing chroma
    into this metric would make a grey letterbox look like a "blurred fill".
    """
    x0, x1 = box["x"] / box["sx"], (box["x"] + box["w"]) / box["sx"]
    y0, y1 = box["y"] / box["sy"], (box["y"] + box["h"]) / box["sy"]
    nby, nbx = (SH // 8), (SW // 8)
    cy = (np.arange(nby) * 8 + 4)[:, None]
    cx = (np.arange(nbx) * 8 + 4)[None, :]
    outside = ~((cy >= y0) & (cy < y1) & (cx >= x0) & (cx < x1))
    if outside.sum() < 0.01 * outside.size:
        return None
    return float(_block_means(frame["Y"])[outside].std())


def letterbox(geo: dict, box: dict | None, frames: list[dict]) -> dict:
    W, H = geo["width"], geo["height"]
    if box is None or box["w"] <= 0 or box["h"] <= 0:
        return {"letterboxed": False, "source": "none", "content_box": None,
                "content_ratio": [1.0, 1.0], "outside_detail": None,
                "outside_pct": 0.0, "note": "cropdetect returned no crop (content fills frame)"}
    ratio = [round(box["w"] / W, 3), round(box["h"] / H, 3)]
    details = [d for d in (_detail(f, box) for f in frames) if d is not None]
    detail = round(float(np.median(details)), 3) if details else None
    outside_pct = round(100.0 * (1.0 - (box["w"] * box["h"]) / (W * H)), 1)
    small = min(ratio) < LIMITS["content_ratio_min"]
    uniform = detail is not None and detail < LIMITS["padding_detail_min"]
    return {
        "letterboxed": bool(small and uniform),
        "source": "cropdetect",
        "content_box": {"x": box["x"], "y": box["y"], "w": box["w"], "h": box["h"]},
        "content_ratio": ratio,
        "outside_detail": detail,
        "outside_pct": outside_pct,
        "note": ("content smaller than frame but outside region has detail "
                 "(blurred fill)" if small and not uniform else
                 "content fills frame" if not small else
                 "dead padding: uniform outside content box"),
    }


# --------------------------------------------------------------------------- #
# 3. colour
# --------------------------------------------------------------------------- #
def colour(frames: list[dict]) -> dict:
    if not frames:
        return {"greyscale": True, "u_mean": None, "u_p99": None, "v_mean": None,
                "v_p99": None, "frames": 0}
    u = np.concatenate([np.abs(f["U"].astype(np.int16) - 128).ravel() for f in frames])
    v = np.concatenate([np.abs(f["V"].astype(np.int16) - 128).ravel() for f in frames])
    u_p99, v_p99 = float(np.percentile(u, 99)), float(np.percentile(v, 99))
    return {
        "greyscale": bool(max(u_p99, v_p99) < LIMITS["chroma_p99_min"]),
        "u_mean": round(float(u.mean()), 2), "u_p99": round(u_p99, 2),
        "v_mean": round(float(v.mean()), 2), "v_p99": round(v_p99, 2),
        "frames": len(frames),
    }


# --------------------------------------------------------------------------- #
# 4. blackness
# --------------------------------------------------------------------------- #
def _longest_run(mask: np.ndarray, step_s: float) -> float:
    best = cur = 0
    for v in mask:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return round(best * step_s, 2)


def black(dec: dict, box: dict | None) -> dict:
    luma = dec["luma"]
    step_s = dec["black_step_s"]
    if luma.size == 0:
        return {"black_fraction": 1.0, "longest_black_run_s": 0.0, "frames": 0,
                "sample_fps": round(1 / step_s, 2), "mean_luma_min": None}
    mask = luma < LIMITS["black_luma"]
    out = {
        "black_fraction": round(float(mask.mean()), 3),
        "longest_black_run_s": _longest_run(mask, step_s),
        "frames": int(luma.size),
        "sample_fps": round(1 / step_s, 2),
        "mean_luma_min": round(float(luma.min()), 1),
        "mean_luma_median": round(float(np.median(luma)), 1),
    }
    # Context only: a dead letterbox makes the full-frame mean dark by itself.
    if box is not None:
        ys = slice(int(round(box["y"] / box["sy"])), int(round((box["y"] + box["h"]) / box["sy"])))
        xs = slice(int(round(box["x"] / box["sx"])), int(round((box["x"] + box["w"]) / box["sx"])))
        cm = np.array([float(f["Y"][ys, xs].mean()) for f in dec["frames"]])
        if cm.size:
            cmask = cm < LIMITS["black_luma"]
            out["content_mean_luma_min"] = round(float(cm.min()), 1)
            out["content_black_fraction"] = round(float(cmask.mean()), 3)
            out["content_longest_black_run_s"] = _longest_run(cmask, dec["sample_step"] / dec["fps"])
    return out


# --------------------------------------------------------------------------- #
# 5. captions
# --------------------------------------------------------------------------- #
def _white_mask(f: dict) -> np.ndarray:
    """Pixels that look like burned-in caption/badge text: bright AND neutral.

    Measured at full resolution, so a caption band's height is the real glyph
    height rather than whatever survives a downscale.
    """
    y = f["Y"]
    h, w = y.shape
    u = np.repeat(np.repeat(f["U"], 2, 0), 2, 1)[:h, :w]
    v = np.repeat(np.repeat(f["V"], 2, 0), 2, 1)[:h, :w]
    return (y > LIMITS["bright"]) & (u > 111) & (u < 145) & (v > 111) & (v < 145)


def _runs(flags: np.ndarray, gap: int = 0) -> list[tuple[int, int]]:
    """Merge consecutive true rows (tolerating up to ``gap`` false rows).

    Works from the false rows rather than the true ones so a band can only split
    where a gap is at most ``gap`` rows wide. (The old version scanned true rows
    and lost track of the intermediate false rows, so a stray bright row 5000 px
    away could join a caption band.)
    """
    if flags.size == 0 or not flags.any():
        return []
    idx = np.flatnonzero(flags)
    breaks = np.flatnonzero(np.diff(idx) > gap + 1)
    starts = np.concatenate(([0], breaks + 1))
    ends = np.concatenate((breaks, [idx.size - 1]))
    return [(int(idx[s]), int(idx[e])) for s, e in zip(starts, ends)]


def captions(geo: dict, frames: list[dict]) -> dict:
    H = geo["height"]                     # frames are full resolution
    per_frame = []
    good = 0
    for f in frames:
        # A caption glyph is WHITE: bright AND near-neutral. A bright background
        # (a lamp, a face, white text in a game HUD) is usually warm or blue, so
        # requiring neutrality stops the detector inventing caption bands.
        white = _white_mask(f)
        rows = white.sum(1) / f["Y"].shape[1] > LIMITS["bright_row_frac"]
        bands = []
        for a, b in _runs(rows, LIMITS["caption_gap_rows"]):
            y0, y1 = int(a), int(b + 1)
            h = y1 - y0
            safe = y0 >= LIMITS["safe_top"] * H and y1 <= LIMITS["safe_bottom"] * H
            bands.append({"y0": y0, "y1": y1, "h": h, "safe": bool(safe)})
        # One caption card = 1-3 rendered lines. Measure the block from the first
        # line's top to the last line's bottom, but never treat background text
        # hundreds of px away as part of the same card.
        lines = [b for b in bands if b["safe"] and b["h"] >= LIMITS["caption_line_min"]]
        block = 0
        for i, b in enumerate(lines):
            end = b["y1"]
            block = max(block, end - b["y0"])
            for nxt in lines[i + 1:]:
                if nxt["y0"] - end > LIMITS["caption_block_max_gap"]:
                    break
                end = max(end, nxt["y1"])
                block = max(block, end - b["y0"])
        if block >= LIMITS["caption_block_min"]:
            good += 1
        per_frame.append({"frame": f["i"], "t": f["t"], "bands": bands,
                          "largest_safe_h": block})
    n = len(frames)
    return {
        "frames": n,
        "frames_with_caption": good,
        "fraction": round(good / n, 3) if n else 0.0,
        "min_height_px": LIMITS["caption_block_min"],
        "safe_zone_y": [int(LIMITS["safe_top"] * H), int(LIMITS["safe_bottom"] * H)],
        "bands": per_frame,
    }


# --------------------------------------------------------------------------- #
# 6. badge
# --------------------------------------------------------------------------- #
def badge(geo: dict, frames: list[dict]) -> dict:
    W, H = geo["width"], geo["height"]
    sx, sy = W / SW, H / SH
    n = len(frames)
    out = {"found": False, "box": None, "band": None, "persistence": 0.0,
           "samples": n, "candidates": []}
    if n == 0:
        return out
    lo = int(round(LIMITS["band_frac"] * H))
    # Frames that are mostly white (a fade, a flash, a white-on-white moment) are
    # not evidence either way, and must not dilute the persistence measure.
    all_masks = [_white_mask(f) for f in frames]
    all_masks = [m if m.mean() < 0.20 else np.zeros_like(m) for m in all_masks]
    for name, y0, y1 in (("top", 0, lo), ("bottom", H - lo, H)):
        band_masks = [m[y0:y1] for m in all_masks]
        # A badge is text that is there in EVERY (or nearly every) frame. Counting
        # columns that are white in most frames drops scrolling video content.
        stable = np.mean(band_masks, axis=0) >= LIMITS["badge_col_persist"]
        for a, b in _runs(stable.any(0), gap=8):
            w_px = b - a + 1
            if not (LIMITS["badge_w_min_px"] <= w_px <= LIMITS["badge_width_max_frac"] * W):
                continue
            stacked = np.stack([m[:, a:b + 1].any(1) for m in band_masks])
            rows = np.flatnonzero(stacked.mean(0) >= LIMITS["badge_col_persist"])
            if rows.size == 0 or rows[-1] - rows[0] + 1 < LIMITS["badge_h_min_px"]:
                continue          # a 4px bright run is a highlight edge, not text
            persist = float(stacked[:, rows].any(1).mean())
            out["candidates"].append({
                "band": name, "x0": a, "x1": b + 1, "y0": y0 + int(rows[0]),
                "y1": y0 + int(rows[-1]) + 1, "w": int(w_px),
                "h": int(rows[-1] - rows[0] + 1), "persistence": round(persist, 2)})
    if out["candidates"]:
        best = max(out["candidates"], key=lambda c: (c["persistence"], c["w"] * c["h"]))
        out.update({"found": True, "box": {k: best[k] for k in ("x0", "y0", "x1", "y1", "w", "h")},
                    "band": best["band"], "persistence": best["persistence"]})
    return out


# --------------------------------------------------------------------------- #
# 7. verdict
# --------------------------------------------------------------------------- #
def _geometry_ok(geo: dict) -> bool:
    return (geo["width"], geo["height"]) == (1080, 1920) and geo["vcodec"] == "h264" \
        and geo["acodec"] == "aac" and geo["pix_fmt"] == "yuv420p"


def analyse(path: str | Path) -> dict:
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f"qa: no such file: {p}")
    _need_tools()
    geo = probe(p)
    cbox = cropdetect(p)
    if cbox is not None:
        cbox["sx"], cbox["sy"] = geo["width"] / SW, geo["height"] / SH
    dec = decode(p, geo)
    lb = letterbox(geo, cbox, dec["frames"])
    col = colour(dec["frames"])
    blk = black(dec, cbox)
    cap = captions(geo, dec["frames"])
    bdg = badge(geo, dec["frames"])

    failed = []
    if lb["letterboxed"]:
        failed.append("letterboxed")
    if col["greyscale"]:
        failed.append("greyscale")
    if not (blk["black_fraction"] < LIMITS["black_fraction_max"]
            and blk["longest_black_run_s"] < LIMITS["black_run_max_s"]):
        failed.append("black")
    if cap["fraction"] < LIMITS["caption_frame_frac_min"]:
        failed.append("captions")
    if not bdg["found"]:
        failed.append("badge")
    if not _geometry_ok(geo):
        failed.append("geometry")

    return {
        "file": str(p),
        "geometry": geo,
        "letterbox": lb,
        "colour": col,
        "black": blk,
        "captions": cap,
        "badge": bdg,
        "verdict": {"result": "FAIL" if failed else "PASS", "failed": failed},
    }


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #
def _summary(r: dict) -> str:
    g, lb, c, b, cap, bd, v = (r["geometry"], r["letterbox"], r["colour"], r["black"],
                               r["captions"], r["badge"], r["verdict"])
    box = lb["content_box"]
    lines = [
        f"{Path(r['file']).name}",
        f"  geometry   {g['width']}x{g['height']} {g['fps']}fps {g['vcodec']}/{g['acodec']} "
        f"{g['pix_fmt']} {g['duration_s']}s",
        f"  letterbox  {'YES' if lb['letterboxed'] else 'no'}  content="
        + (f"{box['w']}x{box['h']}@{box['x']},{box['y']} ({lb['content_ratio'][0]:.2f}/{lb['content_ratio'][1]:.2f}) "
           f"outside_detail={lb['outside_detail']}" if box else "fills frame"),
        f"  colour     {'GREYSCALE' if c['greyscale'] else 'ok'}  |U-128| p99={c['u_p99']} "
        f"|V-128| p99={c['v_p99']} mean={c['u_mean']}/{c['v_mean']}",
        f"  black      fraction={b['black_fraction']} longest_run={b['longest_black_run_s']}s "
        f"min_luma={b['mean_luma_min']} ({b['frames']} frames @{b['sample_fps']}fps)",
        f"  captions   {cap['frames_with_caption']}/{cap['frames']} frames with a "
        f">={cap['min_height_px']}px band in the safe zone ({cap['fraction']:.0%})",
        f"  badge      {'FOUND ' + json.dumps(bd['box']) if bd['found'] else 'not found'}",
        f"  verdict    {v['result']}" + (f" — failed: {', '.join(v['failed'])}" if v["failed"] else ""),
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# selftest
# --------------------------------------------------------------------------- #
def _lavfi(path: Path, graph: str, seconds: float, *, with_audio: bool = True) -> None:
    """Render a synthetic clip; ``with_audio=False`` for a video-only (scaled) source."""
    inputs = ["-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30"]
    maps = []
    if with_audio:
        inputs += ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000"]
        maps = ["-map", "[v]", "-map", "1:a", "-c:a", "aac", "-shortest"]
    else:
        maps = ["-map", "[v]", "-an"]
    cmd = [FFMPEG, "-y", "-v", "error", *inputs, "-t", str(seconds),
           "-filter_complex", graph, *maps,
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
           str(path)]
    cp = _run(cmd)
    if cp.returncode != 0:
        raise RuntimeError(f"ffmpeg synth failed: {cp.stderr.strip()[:600]}")


def _selftest() -> int:
    """Three synthetic clips: a good render must PASS; a letterboxed/greyscale one
    and a caption-less one must FAIL (the two ways a render quietly goes wrong)."""
    tmp = Path(tempfile.mkdtemp(prefix="cgqa_"))
    good, bad = tmp / "good.mp4", tmp / "bad.mp4"
    bare = tmp / "bare.mp4"
    fg_y = (1920 - 608) // 2
    # Colourful, textured fill + a big caption block + a badge + a foreground
    # rectangle. Written as ONE chain on ONE lavfi source: merging two separately
    # filtered lavfi streams through overlay makes ffmpeg negotiate a grey format,
    # which made the synthetic "good" clip measure as greyscale.
    blk = "color=c=black:s=1080x1920:r=30"
    fill = (f"{blk},format=yuv420p,"
            "noise=alls=60:allf=t+u,"
            "eq=contrast=1.6:brightness=0.35:gamma=1.4,"
            "boxblur=6:2,")
    fg_box = "drawbox=x=0:y=660:w=1080:h=600:color=0x2E7D32:t=fill,"
    captions = ("drawbox=x=90:y=1320:w=900:h=120:color=white:t=fill,"
                "drawbox=x=880:y=60:w=70:h=44:color=white:t=fill,")
    good_graph = fill + captions + fg_box + "format=yuv420p[v]"
    # correctly framed and colourful, but no captions and no badge
    bare_graph = fill + fg_box + "format=yuv420p[v]"
    bad_graph = (
        "[0:v]scale=1080:608,hue=s=0,format=yuv420p,"
        f"pad=1080:1920:0:{fg_y}:black,format=yuv420p[v]"
    )
    problems: list[str] = []
    try:
        _lavfi(good, good_graph, 4.0)
        _lavfi(bad, bad_graph, 4.0)
        _lavfi(bare, bare_graph, 4.0, with_audio=False)
        rg = analyse(good)
        rb = analyse(bad)
        rn = analyse(bare)
        if rg["verdict"]["result"] != "PASS":
            problems.append(f"good clip did not PASS (failed: {rg['verdict']['failed']})")
            for key in ("letterbox", "colour", "black", "captions", "badge"):
                problems.append(f"    {key}: {json.dumps(rg[key])[:400]}")
        if rb["verdict"]["result"] != "FAIL":
            problems.append("letterboxed/greyscale clip did not FAIL")
        for name in ("letterboxed", "greyscale"):
            if name not in rb["verdict"]["failed"]:
                problems.append(f"bad clip did not report '{name}' "
                                f"(failed: {rb['verdict']['failed']})")
        if rn["verdict"]["result"] != "FAIL":
            problems.append("caption-less clip did not FAIL")
        for name in ("captions", "badge"):
            if name not in rn["verdict"]["failed"]:
                problems.append(f"caption-less clip did not report '{name}' "
                                f"(failed: {rn['verdict']['failed']})")
        for r in (rg, rb, rn):
            print(_summary(r))
            print()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    if problems:
        print("\nSELFTEST FAILED")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("\nSELFTEST OK: good clip PASS; letterboxed+greyscale clip FAIL "
          "(letterboxed, greyscale); caption-less clip FAIL (captions, badge)")
    return 0


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m cg.qa", description="measure a vertical clip")
    ap.add_argument("file", nargs="?", help="clip to inspect")
    ap.add_argument("--json", action="store_true", help="print only the JSON report")
    ap.add_argument("--selftest", action="store_true", help="run the synthetic selftest")
    args = ap.parse_args(argv)

    if args.selftest:
        return _selftest()
    if not args.file:
        ap.print_usage(sys.stderr)
        print("qa: error: a clip path or --selftest is required", file=sys.stderr)
        return 2
    try:
        report = analyse(args.file)
    except SystemExit as exc:            # _need_tools / probe / missing file
        print(exc, file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(_summary(report))
    return 0 if report["verdict"]["result"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
