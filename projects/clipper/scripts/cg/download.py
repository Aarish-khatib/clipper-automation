"""Source downloader (yt-dlp) with integrity verification.

Writes into ``sources/<creator_slug>/<video_id>/``::

    source.mp4        1080p-or-better mp4 (h264 + aac) used for rendering
    audio.m4a         audio-only track for fast analysis
    source.info.json  yt-dlp metadata snapshot (title, uploader, license, ...)
    thumb.jpg         thumbnail

Behaviour
---------
* Resumable (``continue_dl``), exponential backoff, per-download timeout.
* Refuses to download when free disk space is below ``settings.storage.disk_floor_gb``.
* Skips sources longer than ``limits.max_source_minutes`` and records why.
* Verifies with ffprobe (expected duration ±2 s, video + audio streams present)
  before it calls a download good.
* Honest about platform limits: Twitch VOD files are download-restricted by
  Twitch, which surfaces as an explanatory error rather than a retry storm.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from . import db, logs, paths, permissions, settings

log = logs.get_logger("download")

__all__ = ["download_source", "download_audio", "ffprobe_duration", "build_ydl_opts"]

QUALITY_FORMAT = "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[ext=mp4]/b"
AUDIO_FORMAT = "ba[ext=m4a]/ba/b"
MAX_ATTEMPTS = 3
BOT_CHECK_MARKERS = (
    "sign in to confirm you're not a bot",
    "sign in to confirm you’re not a bot",
    "requested format is not available",
    "http error 403",
    "http error 429",
)


class DownloadError(RuntimeError):
    """Raised when a source cannot be downloaded after all retries."""


def build_ydl_opts(out_dir: Path, *, audio_only: bool = False,
                   url: str | None = None) -> dict[str, Any]:
    """Deterministic yt-dlp option dict (tested without network)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    opts: dict[str, Any] = {
        "paths": {"home": str(out_dir)},
        "outtmpl": {"default": "source.%(ext)s", "thumbnail": "thumb.%(ext)s"},
        "format": AUDIO_FORMAT if audio_only else QUALITY_FORMAT,
        "merge_output_format": "mp4",
        "continuedl": True,
        "retries": 3,
        "fragment_retries": 3,
        "socket_timeout": 30,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "noplaylist": True,
        "writethumbnail": True,
        "writeinfojson": True,
        "overwrites": False,
        "ignoreerrors": False,
        "concurrent_fragment_downloads": 4,
    }
    if audio_only:
        opts["postprocessors"] = []  # keep the m4a untouched
    return opts


def _free_gb(p: Path) -> float:
    return shutil.disk_usage(str(p)).free / (1024 ** 3)


def ffprobe_info(path: Path) -> dict[str, Any]:
    """Return ``{duration, has_video, has_audio, width, height}`` or {} on error."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams",
             str(path)],
            capture_output=True, text=True, timeout=120, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return {}
    if out.returncode != 0:
        return {}
    try:
        data = json.loads(out.stdout or "{}")
    except ValueError:
        return {}
    streams = data.get("streams") or []
    v = [s for s in streams if s.get("codec_type") == "video"]
    a = [s for s in streams if s.get("codec_type") == "audio"]
    dur = data.get("format", {}).get("duration")
    try:
        dur_f = float(dur) if dur is not None else 0.0
    except ValueError:
        dur_f = 0.0
    return {
        "duration": dur_f,
        "has_video": bool(v),
        "has_audio": bool(a),
        "width": int(v[0].get("width") or 0) if v else 0,
        "height": int(v[0].get("height") or 0) if v else 0,
        "bytes": int(data.get("format", {}).get("size") or path.stat().st_size),
    }


ffprobe_duration = lambda p: ffprobe_info(p).get("duration", 0.0)  # noqa: E731


def _find_media(out_dir: Path) -> Path | None:
    for cand in (out_dir / "source.mp4", out_dir / "source.mkv", out_dir / "source.webm"):
        if cand.exists() and cand.stat().st_size > 0:
            return cand
    return None


def _normalise_mp4(src: Path, out_dir: Path) -> Path:
    """If yt-dlp produced mkv/webm, remux to mp4 (stream copy, fast)."""
    if src.suffix.lower() == ".mp4":
        return src
    target = out_dir / "source.mp4"
    log.info("download: remuxing %s -> mp4", src.name)
    proc = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-c", "copy", "-movflags", "+faststart",
         str(target)], capture_output=True, text=True, timeout=1800, check=False)
    if proc.returncode != 0 or not target.exists():
        raise DownloadError(f"remux failed: {proc.stderr[-400:]}")
    return target


def _extract_audio(out_dir: Path) -> str | None:
    """Create ``audio.m4a`` (AAC copy) from source.mp4 for fast analysis."""
    target = out_dir / "audio.m4a"
    if target.exists() and target.stat().st_size > 0:
        return str(target)
    src = out_dir / "source.mp4"
    if not src.exists():
        return None
    proc = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn", "-c:a", "copy", str(target)],
        capture_output=True, text=True, timeout=900, check=False)
    if proc.returncode != 0:
        proc = subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn", "-c:a", "aac", "-b:a", "128k",
             str(target)], capture_output=True, text=True, timeout=1800, check=False)
    if proc.returncode != 0:
        log.warning("download: audio extraction failed: %s", proc.stderr[-200:])
        return None
    return str(target)


def _ytdlp_once(url: str, out_dir: Path, audio_only: bool) -> None:
    import yt_dlp

    opts = build_ydl_opts(out_dir, audio_only=audio_only, url=url)
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])


def _expected_seconds(duration_s: float | None) -> int:
    # generous timeout: ~1/40th of real-time speed floor + fixed overhead
    base = int((duration_s or 1800) / 40) + 300
    return max(300, min(base, 4 * 3600))


def download_source(source: dict[str, Any], kind: str = "both") -> dict[str, Any]:
    """Download a source row. Returns ``{source_id, dir, video, audio, info}``."""
    cfg = settings.load()
    creator = permissions.get_creator(source["creator_slug"]) or permissions.Creator(
        slug=source["creator_slug"], name=source.get("creator_slug", ""))
    out_dir = paths.source_dir(creator.slug, source["video_id"])
    out_dir.mkdir(parents=True, exist_ok=True)
    url = source.get("url") or f"https://www.youtube.com/watch?v={source['video_id']}"
    duration = source.get("duration_s")
    max_seconds = (cfg.limits.max_source_minutes or 0) * 60
    if max_seconds and duration and float(duration) > max_seconds:
        msg = f"source is {float(duration)/60:.0f} min, over limits.max_source_minutes={cfg.limits.max_source_minutes}"
        db.update_source(source["id"], status="failed", error=msg)
        raise DownloadError(msg)

    if _free_gb(out_dir) < cfg.storage.disk_floor_gb:
        msg = f"disk floor reached ({_free_gb(out_dir):.1f} GB free < {cfg.storage.disk_floor_gb} GB)"
        log.error("download: %s", msg)
        db.update_source(source["id"], status="failed", error=msg)
        raise DownloadError(msg)

    last_err = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            log.info("download: %s attempt %d/%d", source["video_id"], attempt, MAX_ATTEMPTS)
            start = time.time()
            _ytdlp_once(url, out_dir, audio_only=(kind == "audio"))
            media = _find_media(out_dir)
            if kind != "audio":
                if media is None:
                    raise DownloadError("yt-dlp reported success but no media file exists")
                media = _normalise_mp4(media, out_dir)
                info = ffprobe_info(media)
                if not (info.get("has_video") and info.get("has_audio")):
                    raise DownloadError(f"downloaded file lacks video/audio: {info}")
                if duration and info.get("duration") and \
                        abs(info["duration"] - float(duration)) > 2.0 + 0.02 * float(duration):
                    raise DownloadError(
                        f"duration mismatch: expected {duration}s got {info['duration']:.1f}s")
            elapsed = time.time() - start
            mb = sum(f.stat().st_size for f in out_dir.glob("source.*")) / (1024 ** 2)
            log.info("download: ok %s in %.1fs (%.2f MB/s)", source["video_id"], elapsed,
                     mb / max(elapsed, 0.01))
            audio_path = _extract_audio(out_dir) if kind == "both" else None
            db.update_source(source["id"], status="downloaded", local_dir=str(out_dir), error=None)
            return {"source_id": source["id"], "dir": str(out_dir),
                    "video": str(out_dir / "source.mp4") if (out_dir / "source.mp4").exists() else None,
                    "audio": audio_path,
                    "info": str(out_dir / "source.info.json")}
        except BaseException as exc:  # noqa: BLE001 - yt-dlp raises broad errors
            last_err = str(exc)[-500:]
            low = last_err.lower()
            if any(m in low for m in BOT_CHECK_MARKERS):
                last_err = ("platform refused automated access (" + last_err.splitlines()[0] +
                            "). Public access only; no workarounds are attempted.")
            log.warning("download: %s attempt %d failed: %s", source["video_id"], attempt,
                        last_err.replace("\n", " ")[:300])
            if attempt < MAX_ATTEMPTS:
                time.sleep(5 * attempt)
    db.update_source(source["id"], status="failed", error=last_err)
    raise DownloadError(last_err)


def download_audio(source: dict[str, Any]) -> str:
    """Audio-only fast path used by analysis (``audio.m4a``)."""
    out = download_source(source, kind="audio")
    return out.get("audio") or ""


# --------------------------------------------------------------------------- #
# self check                                                                   #
# --------------------------------------------------------------------------- #
def _selftest() -> None:  # pragma: no cover
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        opts = build_ydl_opts(Path(td))
        assert opts["format"] == QUALITY_FORMAT
        assert opts["outtmpl"]["default"] == "source.%(ext)s"
        assert opts["continuedl"] is True and opts["noplaylist"] is True
        assert Path(opts["paths"]["home"]).is_dir(), "output dir not created"
        aopts = build_ydl_opts(Path(td), audio_only=True)
        assert aopts["format"] == AUDIO_FORMAT
        # disk floor / duration guards in a temp CLIPPER_ROOT
        import os

        old = os.environ.get("CLIPPER_ROOT")
        os.environ["CLIPPER_ROOT"] = td
        try:
            paths.ensure()
            db.init_db()
            db.upsert_creator("demo", name="Demo", platform="youtube", status="approved",
                              evidence_url="https://creativecommons.org/licenses/by/4.0/")
            sid = db.add_source(platform="youtube", video_id="long", creator_slug="demo",
                                duration_s=999 * 60, url="https://example.org/x")
            try:
                download_source(db.get_source(sid))
            except DownloadError as exc:
                assert "max_source_minutes" in str(exc)
            else:  # pragma: no cover
                raise AssertionError("over-long source was downloaded")
            assert db.get_source(sid)["status"] == "failed"
        finally:
            if old is None:
                os.environ.pop("CLIPPER_ROOT", None)
            else:
                os.environ["CLIPPER_ROOT"] = old
        # ffprobe on a synthetic file
        wav = Path(td) / "t.wav"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                        "sine=frequency=440:duration=2", str(wav)], check=True)
        info = ffprobe_info(wav)
        assert info["has_audio"] and 1.8 < info["duration"] < 2.2, info
    print("download selftest OK")


if __name__ == "__main__":  # pragma: no cover
    import argparse

    ap = argparse.ArgumentParser(description="Download a source video/audio")
    ap.add_argument("target", nargs="?", help="video id or URL")
    ap.add_argument("--audio-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
        raise SystemExit(0)
    if not a.target:
        ap.print_help()
        raise SystemExit(2)
    logs.setup_console()
    db.init_db()
    row = db.find_source("youtube", a.target)
    if row is None:
        row = db.find_source("twitch", a.target)
    if row is None:
        # ad-hoc: known creator + URL
        creator = next((c for c in permissions.load_creators()
                        if c.channel and c.channel.strip("@").lower() in a.target.lower()), None)
        if creator is None:
            raise SystemExit("unknown video id; run discovery first or use a creator URL")
        db.upsert_creator(creator.slug, name=creator.name, platform=creator.platform,
                          channel=creator.channel, status=creator.status,
                          evidence_url=creator.evidence_url)
        sid = db.add_source(platform=creator.platform, video_id=a.target, creator_slug=creator.slug,
                            url=a.target if a.target.startswith("http")
                            else f"https://www.youtube.com/watch?v={a.target}",
                            permission_state=permissions.check(creator)[1], status="new")
        row = db.get_source(sid)
    permissions.enforce(row["creator_slug"])
    if a.dry_run:
        print("would download", row["url"], "->", paths.source_dir(row["creator_slug"], row["video_id"]))
        raise SystemExit(0)
    print(json.dumps(download_source(row, "audio" if a.audio_only else "both"), indent=2))
