"""Speech transcription + audio features (faster-whisper, CPU only).

Outputs, written next to the source media in ``sources/<creator>/<video_id>/``:

``audio16k.wav``       16 kHz mono PCM — reused by rendering / loudness checks
``transcript.json``    ``{language, duration, words:[{i,start,end,word,prob}],
                        segments:[{start,end,text}]}``
``audio_features.json`` ``{rms_db:[...], rms_hop_s:0.5, duration}``

The model is downloaded once into ``projects/clipper/models`` (free, ~500 MB for
``small``) and reused offline afterwards.
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

from . import db, logs, paths, settings

log = logs.get_logger("analyze")

__all__ = ["analyze_source", "extract_16k_wav", "audio_features", "load_transcript",
           "words_between"]

MIN_WORDS = 20


def _model_dir() -> Path:
    p = paths.dir(".keep/models")
    p.mkdir(parents=True, exist_ok=True)
    return p


def _media_path(source: dict[str, Any]) -> Path:
    d = Path(source.get("local_dir") or paths.source_dir(source["creator_slug"],
                                                         source["video_id"]))
    for name in ("source.mp4", "source.mkv", "source.webm", "audio.m4a"):
        p = d / name
        if p.exists():
            return p
    raise FileNotFoundError(f"no media found in {d}")


def extract_16k_wav(media: Path, out_wav: Path) -> Path:
    """Decode to 16 kHz mono PCM16 (whisper-friendly, ~115 MB/hour)."""
    if out_wav.exists() and out_wav.stat().st_size > 1024:
        return out_wav
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_wav.with_suffix(".tmp.wav")
    proc = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(media), "-vn", "-ac", "1", "-ar", "16000",
         "-c:a", "pcm_s16le", str(tmp)],
        capture_output=True, text=True, timeout=4 * 3600, check=False)
    if proc.returncode != 0 or not tmp.exists():
        raise RuntimeError(f"ffmpeg audio extraction failed: {proc.stderr[-400:]}")
    tmp.replace(out_wav)
    return out_wav


def audio_features(wav: Path, hop_s: float = 0.5) -> dict[str, Any]:
    """Per-``hop_s`` RMS level in dBFS (numpy, streaming-friendly for 1 h+ files)."""
    import numpy as np

    rate = 16000
    hop = max(1, int(rate * hop_s))
    levels: list[float] = []
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(wav), "-f", "s16le", "-acodec", "pcm_s16le",
         "-ar", str(rate), "-ac", "1", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdout is not None
    carry = b""
    try:
        while True:
            chunk = proc.stdout.read(hop * 2 * 200)
            if not chunk:
                break
            buf = carry + chunk
            usable = (len(buf) // (hop * 2)) * hop * 2
            if usable:
                arr = np.frombuffer(buf[:usable], dtype=np.int16).astype(np.float32) / 32768.0
                blocks = arr.reshape(-1, hop)
                rms = np.sqrt((blocks ** 2).mean(axis=1))
                levels.extend((20.0 * np.log10(np.maximum(rms, 1e-6))).tolist())
            carry = buf[usable:]
        if len(carry) > hop:
            arr = np.frombuffer(carry[: (len(carry) // 2) * 2], dtype=np.int16).astype(np.float32) / 32768.0
            rms = float(np.sqrt((arr ** 2).mean()))
            levels.append(20.0 * math.log10(max(rms, 1e-6)))
    finally:
        proc.stdout.close()
        proc.wait(timeout=30)
    return {"rms_db": [round(float(v), 2) for v in levels], "rms_hop_s": hop_s,
            "duration": round(len(levels) * hop_s, 2)}


def _select_model(cfg: settings.WhisperCfg):
    """Pick a model that fits CPU/RAM; honours a user override in settings."""
    import multiprocessing

    cpu = os.cpu_count() or 4
    model = cfg.model
    if model in {"medium", "large-v3"} and cpu < 8:
        log.warning("analyze: %s on a %d-thread CPU will be very slow; using small instead",
                    model, cpu)
        model = "small"
    return model


_model_cache: dict[tuple[str, str, str], Any] = {}


def _whisper():
    from faster_whisper import WhisperModel

    cfg = settings.load().whisper
    model_name = _select_model(cfg)
    key = (model_name, cfg.compute_type, cfg.device)
    if key not in _model_cache:
        os.environ.setdefault("HF_HOME", str(_model_dir()))
        log.info("analyze: loading whisper model %s (%s/%s) from %s", model_name,
                 cfg.compute_type, cfg.device, _model_dir())
        t0 = time.time()
        _model_cache[key] = WhisperModel(
            model_name, device=cfg.device, compute_type=cfg.compute_type,
            download_root=str(_model_dir()), cpu_threads=max(1, (os.cpu_count() or 4) - 1))
        log.info("analyze: model ready in %.1fs", time.time() - t0)
    return _model_cache[key], cfg


def _pcm16(wav: Path) -> "Any":
    """Decode a 16 kHz mono wav into a float32 numpy array (bypasses pyav).

    faster-whisper 1.2 passes ``metadata_errors`` to PyAV, which PyAV 19 removed;
    feeding it raw PCM avoids PyAV entirely.
    """
    import numpy as np

    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(wav), "-f", "s16le",
                          "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", "-"],
                         capture_output=True, check=True, timeout=3600).stdout
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def transcribe(wav: Path) -> dict[str, Any]:
    """Run faster-whisper and normalise into the project transcript schema."""
    model, cfg = _whisper()
    t0 = time.time()
    segments_iter, info = model.transcribe(
        _pcm16(wav), beam_size=cfg.beam_size, vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
        word_timestamps=True, condition_on_previous_text=False)
    words: list[dict[str, Any]] = []
    segments: list[dict[str, Any]] = []
    last_log = time.time()
    for seg in segments_iter:
        text = (seg.text or "").strip()
        if text:
            segments.append({"start": round(seg.start, 3), "end": round(seg.end, 3), "text": text})
        for w in (seg.words or []):
            token = (w.word or "").strip()
            if not token:
                continue
            words.append({"i": len(words), "start": round(w.start, 3), "end": round(w.end, 3),
                          "word": token, "prob": round(float(getattr(w, "probability", 0.0)), 3)})
        if time.time() - last_log > 20:
            log.info("analyze: transcribed %.0fs of audio (%d words)", seg.end, len(words))
            last_log = time.time()
    duration = float(getattr(info, "duration", 0.0) or (segments[-1]["end"] if segments else 0.0))
    _mark_words(words, segments, wav)
    log.info("analyze: done in %.1fs (%.2fx realtime), %d words, language=%s", time.time() - t0,
             duration / max(time.time() - t0, 0.001), len(words), getattr(info, "language", "?"))
    return {"language": getattr(info, "language", "unknown"), "duration": round(duration, 2),
            "words": words, "segments": segments,
            "duration_language_probability": round(float(getattr(info, "language_probability", 0.0)), 3),
            "transcribe_seconds": round(time.time() - t0, 1)}


# --------------------------------------------------------------------------- #
# word confidence: does the audio actually say this word?                      #
# --------------------------------------------------------------------------- #
# ponytail: whisper's word probabilities are badly calibrated on OOD/AI-edited
# audio ("Fan paned." came back at prob 0.99 while the audio says "Damn, you're
# fast"), so the transcripts alone cannot police their own quotes. The cheap
# cross-check is to ask an independent, differently-trained model what it hears
# in the SAME span... only `small` is a genuinely independent opinion, because
# `tiny.en` shares tiny's weights and its errors are correlated: on the
# markiplier clip above, tiny.en blessed 100% of the hallucinated lines and only
# disagreed on ONE word in the whole window. So: `small` cross-check by default
# (~+0.36x of the total transcription time), and `agree` is left None when the
# second model is the same family as the first -- a false vote of confidence is
# worse than no vote. Set analyze.cross_check: false to skip it entirely.
# --------------------------------------------------------------------------- #
CROSS_CHECK_MODEL = "small"


def _second_opinion(name: str, wav: Path) -> set[str] | None:
    """Vocabulary heard in ``wav`` by an independent model, or None if unavailable."""
    cfg = settings.load()
    if not cfg.analyze.cross_check:
        return None
    if name.split("-")[0].split(".")[0] == cfg.whisper.model.split("-")[0].split(".")[0]:
        log.warning("analyze: cross-check model %s is the same family as %s; "
                    "not voting (correlated errors)", name, cfg.whisper.model)
        return None
    try:
        model = _load_secondary(name)
        heard: set[str] = set()
        for seg in model.transcribe(_pcm16(wav), beam_size=1, word_timestamps=False,
                                    condition_on_previous_text=False)[0]:
            heard.update(_norm_words(seg.text or ""))
        return heard
    except Exception as exc:                    # noqa: BLE001 - never block analysis
        log.warning("analyze: cross-check model unavailable (%s); quotes left unverified", exc)
        return None


def _mark_words(words: list[dict[str, Any]], segments: list[dict[str, Any]],
                wav: Path) -> None:
    """Stamp ``agree`` on every word: True when a second model hears it too."""
    if not words:
        return
    heard = _second_opinion(CROSS_CHECK_MODEL, wav)
    if heard is None:
        for w in words:
            w["agree"] = None
        return
    agreed = 0
    for w in words:
        key = _norm_words(w["word"])
        ok = bool(key) and all(t in heard for t in key)
        w["agree"] = ok
        agreed += ok
    log.info("analyze: word cross-check %s: %d/%d words agreed (%.0f%%)", CROSS_CHECK_MODEL,
             agreed, len(words), 100.0 * agreed / len(words))
    for seg in segments:
        inside = [w["agree"] for w in words
                  if w["start"] >= seg["start"] - 0.2 and w["end"] <= seg["end"] + 0.2]
        seg["agree_frac"] = round(sum(1 for a in inside if a) / len(inside), 3) if inside else None


_SECONDARY: dict[str, Any] = {}
_WORD_RE = re.compile(r"[a-z0-9']+")


def _norm_words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower().replace("\u2019", "'"))


def _load_secondary(name: str) -> Any:
    from faster_whisper import WhisperModel
    if name not in _SECONDARY:
        _SECONDARY[name] = WhisperModel(name, device="cpu", compute_type="int8",
                                        download_root=str(_model_dir()))
    return _SECONDARY[name]


def analyze_source(source: dict[str, Any], force: bool = False) -> dict[str, Any]:
    """Transcribe + measure one source; updates the ``sources`` row."""
    media = _media_path(source)
    out_dir = media.parent
    tpath = out_dir / "transcript.json"
    fpath = out_dir / "audio_features.json"
    if tpath.exists() and fpath.exists() and not force:
        data = json.loads(tpath.read_text(encoding="utf-8"))
        db.update_source(source["id"], status="analyzed")
        return data

    started = db.now_iso()
    t0 = time.time()
    wav = extract_16k_wav(media, out_dir / "audio16k.wav")
    feats = audio_features(wav)
    fpath.write_text(json.dumps(feats), encoding="utf-8")
    data = transcribe(wav)
    if len(data["words"]) < MIN_WORDS:
        db.update_source(source["id"], status="rejected", error="no usable speech detected")
        db.run_log_add("analyze", started_at=started, finished_at=db.now_iso(), ok=False,
                       detail=f"{source['video_id']}: {len(data['words'])} words")
        log.warning("analyze: %s rejected — only %d words", source["video_id"], len(data["words"]))
        return data
    tpath.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    db.update_source(source["id"], status="analyzed", error=None)
    db.run_log_add("analyze", started_at=started, finished_at=db.now_iso(), ok=True,
                   detail=f"{source['video_id']}: {len(data['words'])} words in {time.time()-t0:.0f}s")
    db.add_job("highlights", source_id=source["id"])
    return data


def load_transcript(source: dict[str, Any]) -> dict[str, Any]:
    media = _media_path(source)
    p = media.parent / "transcript.json"
    if not p.exists():
        raise FileNotFoundError(f"transcript missing for {source['video_id']}; run cg.analyze first")
    return json.loads(p.read_text(encoding="utf-8"))


def words_between(transcript: dict[str, Any], start: float, end: float) -> list[dict[str, Any]]:
    return [w for w in transcript.get("words", []) if w["end"] > start and w["start"] < end]


# --------------------------------------------------------------------------- #
# self check                                                                   #
# --------------------------------------------------------------------------- #
def _selftest() -> None:  # pragma: no cover
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        wav = tdp / "six.wav"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                        "sine=frequency=440:duration=6", "-ac", "2", "-ar", "44100", str(wav)],
                       check=True)
        out = extract_16k_wav(wav, tdp / "a16.wav")
        assert out.exists() and out.stat().st_size > 1000
        feats = audio_features(out, hop_s=0.5)
        assert 11 <= len(feats["rms_db"]) <= 13, len(feats["rms_db"])
        assert all(-60 < v < 0 for v in feats["rms_db"]), feats["rms_db"][:5]
        assert abs(feats["duration"] - 6.0) < 0.6
        # pure silence must read very low
        sil = tdp / "sil.wav"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                        "anullsrc=r=16000:cl=mono", "-t", "3", str(sil)], check=True)
        sfeat = audio_features(sil)
        assert max(sfeat["rms_db"]) < -50, sfeat["rms_db"][:3]
    print("analyze selftest OK (audio features)")


if __name__ == "__main__":  # pragma: no cover
    import argparse

    ap = argparse.ArgumentParser(description="Transcribe a source video")
    ap.add_argument("target", nargs="?")
    ap.add_argument("--force", action="store_true")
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
    row = db.find_source("youtube", a.target) or db.find_source("twitch", a.target)
    if row is None:
        p = Path(a.target)
        if not p.exists():
            raise SystemExit(f"source {a.target!r} not found")
        sid = db.add_source(platform="local", video_id=p.stem, creator_slug="local",
                            title=p.name, url=str(p), status="downloaded")
        db.upsert_creator("local", name="Local file", platform="local", status="approved",
                          evidence_url="local")
        db.update_source(sid, local_dir=str(p.parent))
        row = db.get_source(sid)
    data = analyze_source(row, force=a.force)
    print(json.dumps({k: data[k] for k in ("language", "duration", "transcribe_seconds")},
                     indent=2), f"{len(data['words'])} words")
