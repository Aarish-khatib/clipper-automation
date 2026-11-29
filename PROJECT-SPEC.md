# CLIPPERGOD — Clipper Automation: shared engineering spec

Read this first. It is the contract every module implements against.
Project root (engineering): `C:\Projects\Projects\clipper automation`
Runtime data root (all user-facing data): `<PROJECT_ROOT>\projects\clipper`

## 0. Facts about the machine (verified 2026-10-24)

- Windows 11 Pro, 11th Gen Intel i5-1145G7 (4c/8t), 15.7 GB RAM, **no NVIDIA GPU** (so faster-whisper runs on CPU, int8).
- Python 3.14 venv at `<PROJECT_ROOT>\.venv\Scripts\python.exe`. Use ONLY this interpreter to run project code.
- Installed in venv: yt-dlp, faster-whisper, numpy, pillow, requests, pyyaml, google-api-python-client (unused now), pywin32 NOT installed.
- FFmpeg 8.1.1 (`ffmpeg`, `ffprobe`) available on PATH (gyan.dev full build). Text/caption filters, libx264, aac available.
- C: has ~139 GB free.
- `yt-dlp --flat-playlist` works without cookies for public channel listing (verified on @MrBeast).
- No paid services anywhere. No publishing APIs (user uploads manually).

## 1. Product in one paragraph

A local, scheduled system that finds recently published long-form videos/streams from
creators whose **clipping permission is recorded in `projects/clipper/config/creators.yaml`**,
ranks them, downloads audio cheaply, transcribes with faster-whisper, detects and scores
highlight moments, cuts + reframes to 9:16, burns styled captions, loudness-normalises,
renders two platform exports (YouTube Shorts + Instagram Reels), writes a factual clip
description + platform-specific publishing text, stores everything in SQLite, and drops
finished videos into `projects/clipper/youtube/videos` and `projects/clipper/insta/videos`
with matching `.txt` metadata. Target: up to 10 finished clips/day; produce fewer rather than
duplicate or use unauthorized sources.

## 2. Folder contract (user-mandated; do not add top-level folders)

```
projects/clipper/
  youtube/{videos,metadata,thumbnails}/   # FINAL, upload-ready only
  insta/{videos,metadata,thumbnails}/
  sources/        # downloaded source media, per creator subfolder: sources/<creator_slug>/<video_id>/
  processing/     # all temp: audio, title cards, partial renders. <job_id>/
  queue/          # job manifests awaiting processing / review (JSON + human README)
  archive/        # finished/historical manifests, retired sources
  logs/           # clipper.log (rotating), errors.log
  config/         # creators.yaml, settings.yaml (user-editable), .env (optional secrets; none needed)
  database/       # clipper.db (SQLite)
  scripts/        # ALL production python lives here (package `cg`), no code elsewhere
  tests/          # pytest suite (synthetic fixtures only); from the repo root:
                  #   pytest projects/clipper/tests -q
  models/         # faster-whisper model cache (HF_HOME / model dir)
  reports/        # daily-YYYY-MM-DD.md, index.csv, weekly-*, disk-*
  README.md
```
Tests live at `<PROJECT_ROOT>\projects\clipper\tests\` and write ONLY into a pytest tmp dir.
No files outside these locations (no desktop/Downloads litter).

## 3. Naming / IDs (hard requirement)

- `clip_id = <creator_slug>_<topic_slug>_<NNN>` e.g. `mrbeast_surprising_reaction_001`,
  `kaicenat_stream_highlight_001`. `NNN` is zero-padded, monotonically increasing per
  `<creator_slug>_<topic_slug>` prefix (next = max existing for that prefix + 1). Never reuse.
- `<topic_slug>` is a 2-3 word lowercase slug describing the moment (from title/detected category).
- Files per clip, identical basename across platforms:
  - `youtube/videos/<clip_id>.mp4`, `youtube/metadata/<clip_id>.txt`, `youtube/thumbnails/<clip_id>.jpg`
  - `insta/videos/<clip_id>.mp4`, `insta/metadata/<clip_id>.txt`, `insta/thumbnails/<clip_id>.jpg`
- No `final.mp4`, no random suffixes, no timestamps in filenames.

## 4. Permission model (non-negotiable)

`config/creators.yaml` is the single source of truth. Entry:

```yaml
- slug: mrbeast              # used in filenames; lowercase [a-z0-9_]
  name: MrBeast
  platform: youtube          # youtube | twitch | other
  channel: "@MrBeast"        # youtube handle / channel id / twitch login
  status: approved           # approved | pending_review | disabled
  permission:
    evidence_url: https://...   # REQUIRED when status=approved: link to creator's terms/clip policy/video description
    terms: "clip channels may repost with credit and link"
    credit_text: "Video by MrBeast"    # exact attribution line required
    credit_link_required: true
    expiry: 2026-12-31                 # optional; past expiry => treated as pending_review
  notes: ""
  categories: [entertainment]
```

Rules: only `status: approved` AND permission evidence present AND not expired may be
processed. Everything else goes to `queue/review-<date>.json` and the DB `sources` table with
`permission_state` and a reason. Permission text and credit line are injected verbatim into
metadata; permission status is written into every `.txt`. A code path that processes a source
without `approved` state must raise `PermissionError`.

## 5. SQLite schema (owner: agent DB)

DB path `database/clipper.db`, WAL mode, `PRAGMA foreign_keys=ON`.

```sql
creators(slug PK, name, platform, channel, status, evidence_url, terms, credit_text,
         credit_link_required INT, expiry, categories_json, updated_at)
sources(id PK, platform, video_id, creator_slug FK->creators.slug, title, url, published_at,
        duration_s, view_count, like_count, comment_count, score REAL, score_json,
        permission_state TEXT, permission_reason TEXT, status TEXT,  -- new|queued|downloaded|analyzed|rejected|failed|skipped
        local_dir, is_live INT, error TEXT, discovered_at, updated_at,
        UNIQUE(platform, video_id))
moments(id PK, source_id FK->sources.id, start_s REAL, end_s REAL, score REAL, score_json,
        hook_json, transcript_text, status TEXT, -- candidate|selected|used|rejected
        used_clip_id TEXT, created_at, UNIQUE(source_id, start_s, end_s))
clips(clip_id PK, source_id FK, start_s, end_s, category, topic_slug, description,
      why_interesting, yt_title, yt_description, yt_hashtags, insta_caption, insta_hashtags,
      phash TEXT, transcript_phash TEXT, duration_s, status TEXT, -- rendered|published|archived|failed
      video_kind TEXT,           -- name-only | composite
      permission_status TEXT, created_at, updated_at)
files(clip_id FK, platform TEXT, kind TEXT, path TEXT, bytes INT, sha256 TEXT,
      PRIMARY KEY(clip_id, platform, kind))
jobs(id PK, kind TEXT, source_id, clip_id, status TEXT,  -- queued|running|done|failed|cancelled
     attempts INT DEFAULT 0, max_attempts INT DEFAULT 3, last_error TEXT,
     heartbeat_at, created_at, updated_at,
     UNIQUE(kind, COALESCE(source_id,-1), COALESCE(clip_id,'')))
run_log(id PK, run_date TEXT, stage TEXT, started_at, finished_at, ok INT, detail TEXT)
kv(key PK, value TEXT)   -- automation_paused ('1'/'0'), daily_target, last_run_date, counters
quota_usage(id PK, day TEXT, name TEXT, count INT, UNIQUE(day,name))
```

Single writer rule: all DB access goes through `cg/db.py` (`connect()`, `init_db()`, typed
helpers). Every job transition is a small transaction. Jobs must be resumable:
on startup `recover()` flips `running` jobs older than `stale_after_minutes` (default 90) back
to `queued` (attempts += 1; failed after max_attempts).

## 6. Pipeline stages (each its own module; all importable, all CLI-testable)

| Stage | Module | Input → Output |
|---|---|---|
| discover | `cg/discover.py` | creators.yaml → `sources` rows (`status=new`) with score |
| gate | `cg/permissions.py` | source row → permission_state + review queue file |
| download | `cg/download.py` | source → `sources/<creator>/<video_id>/source.mp4` + `source.info.json`; also audio-only mode `audio.m4a` for analysis |
| analyze | `cg/analyze.py` | source → `processing/<src>/transcript.json` (word timestamps), `segments.json`; updates sources.status=analyzed |
| highlights | `cg/highlights.py` | transcript → `moments` rows (candidates, scored) |
| copywriting | `cg/copywriter.py` | moment + transcript + source → clip description, why, yt_text, insta_text |
| render | `cg/render.py` | moment + source → 2 mp4s (9:16, captions, loudnorm) + jpgs |
| verify | `cg/verify.py` | files → valid? (ffprobe, duration, streams, non-black, audio level, size) |
| publish-out | `cg/export.py` | verify ok → atomic move into youtube/ + insta/ folders, write `.txt`, update DB, queue/ index |
| pipeline | `cg/pipeline.py` | orchestration of one job / one daily run, retries, pause flag, budget |
| scheduler | `cg/scheduler.py` | Windows-free loop runner (python) + Task Scheduler registration helper |
| report | `cg/report.py` | daily markdown + `reports/index.csv` + disk usage |

Env facts to respect: CPU-only; keep peak RAM bounded by analysing ONE source at a time
(concurrency=1 by default, configurable), `faster-whisper` model `small` int8 CPU (fallback
`base` if RAM/time is bad), beam_size=1 for speed, VAD on.

### Highlight algorithm (owner: agent Highlights) — quality bar

Input: word-level transcript JSON `{"language":..., "words":[{t_start,t_end,word,prob}], "segments":[{start,end,text}]}`.
Output: 3-6 candidates per source with `start,end,score,reason,hook_text`.

Requirements:
- Snap boundaries to sentence/word boundaries (never mid-word; avoid mid-sentence start).
- Duration 20-58 s (target ~32 s), fits Shorts/Reels.
- Candidate generation by sliding windows over sentence groups; drop windows with
  silence > 2.0 s, speech density < 0.45, or that need more than one sentence of prior context.
- Score (0-1, explainable, store components in score_json): hook strength (first 2 s:
  exclamation/emotion words, question, number/big claim, laughter markers, profanity-lite),
  energy (words/sec after trim, burstiness), keyword salience (frequency + surprise vs
  document), payoff structure (setup→turn near 70-85% mark), ending quality (sentence-final
  punctuation, no cliffhanger), category fit.
- Dedup: MMR over word-shingles (5-gram) Jaccard ≥ 0.35 → keep higher score; also skip windows
  overlapping already-used `moments` of the same source (>50% overlap).
- Never invent text: captions use the transcript words verbatim.

### Render spec (owner: agent Render)

- Vertical 1080x1920, 30 fps, libx264 (profile high, CRF 20-23 by platform, `-pix_fmt yuv420p`,
  `+faststart`), AAC 128-160 kbps 44.1k stereo, YouTube export ≤ 59.9 s, Insta export ≤ 89 s.
- Reframing: no GPU face tracking available. Use a cheap center-of-speech heuristic — pick the
  crop x-offset from (a) audio energy stereo balance if stereo, else (b) scene-change-weighted
  motion centroid computed on a decimated frame sample (e.g. 4 fps, 160px wide), smoothed and
  clamped; fallback = center. Blurred-background letterbox (`boxblur` + `overlay`) is the default
  look for 16:9 sources; `crop_fill` alternative via config. Document the tradeoff honestly.
- Captions: word-timed ASS subtitles or PIL-generated PNG overlays; max 3-4 words per card,
  2 lines max, bold font with outline+shadow, safe margins (top 12%, bottom 18%), emphasis
  (ALL CAPS/colour) on the 1-3 highest-energy words; verified synchronised to ±80 ms.
- Audio: `loudnorm I=-14 TP=-1.5` (both platforms), gentle `acompressor`, high-pass 80 Hz;
  light silence trim at head/tail (≤0.25 s) only.
- Branding: small bottom-corner `#clippergod` text (configurable on/off, opacity) — no big watermark.
- Title card: optional 0.8 s brand intro is OFF by default (config `branding.title_card: false`).
- Everything must be deterministic and re-runnable; write FFmpeg command lines to
  `processing/<job>/ffmpeg.log` for debuggability.

### Metadata `.txt` format (owner: agent CopyWriter)

Exact template (both folders, platform section order differs as described in the brief):

```
CLIP INFORMATION
- Clip filename: <clip_id>.mp4
- Creator: <name>
- Content category: <category>
- Clip duration: <mm:ss>
- Source video: <title> - <url>
- Source start timestamp: <HH:MM:SS.mmm>
- Source end timestamp: <HH:MM:SS.mmm>
- Permission status: <e.g. "Approved - creator clip policy terms; credit required (evidence: url)" >

CLIP DESCRIPTION
<2-5 factual sentences: what happens, who, context, key moment, ending. Mark unknown as "unknown".>

WHY THIS MOMENT IS INTERESTING
<1-2 sentences, no view guarantees>

YOUTUBE SHORTS
- Title: <≤100 chars>
- Description: <text>
- Hashtags: <#tags>
- Required attribution: <credit line + source link>

INSTAGRAM REELS
- Caption: <≤2200 chars>
- Hashtags: <#tags>
- Required attribution: <credit line + source link>

EDITORIAL NOTES
- Important context: <...>
- Notable dialogue, if verified: "<verbatim quote from transcript>" | none verified
- Potential issues or missing context: <...>
- Quality-control status: <verified: 1080x1920 h264/aac, loudness -14 LUFS, captions synced (±80ms)>
```

Copywriting model: no LLM API available → deterministic, grounded templates driven by the
transcript (owner agent CopyWriter chooses extractive approach: pick the 1-2 key sentences
near the payoff, compress, never fabricate names/facts; mark unknowns explicitly). Platform
text must differ (YouTube: search-friendly title + context line; Instagram: conversational
hook line + emoji-free hook, hashtags 8-12 relevant, credit line).

## 7. Config files (owner: agent Core)

`config/settings.yaml` — daily_target (10), timezone (Asia/Kolkata), max_source_minutes,
analysis concurrency=1, whisper model/size, per-stage limits, dedup thresholds, render knobs,
retention (keep source days 7, keep processing 0, keep finished forever), disk floor GB (5),
schedule times, branding block, output knobs. Strict schema validation with clear errors and
`settings.example.yaml` next to it. Never silently ignore unknown keys (warn).

## 8. Code conventions

- Python 3.11+ style, stdlib first (subprocess, sqlite3, json, pathlib, dataclasses, argparse).
- Package `scripts/cg/` with `__init__.py`; each module has `if __name__ == "__main__":` CLI or a
  `scripts/cli.py` entry. Type hints; no prints in library code — use `logging` from `cg/logs.py`
  (`clipper.log`, `errors.log`, rotating 5x5MB, no secrets in logs).
- Never delete originals or unrelated files. Deletes only inside `processing/` and only with
  retention checks. Destructive ops require `--yes` or config.
- Every subprocess call has a timeout, captures stderr, and raises a typed error with the tail.
- All paths resolved from one `cg/paths.py` (`ROOT`, `DATA`, subfolders) — no scattered paths.
- Units: seconds as float internally, format with `format_ts()` for `HH:MM:SS.mmm`.

## 9. Testing (owner: agent QA + every agent for its module)

- Unit tests (pytest) under `<PROJECT_ROOT>\projects\clipper\tests\` with synthetic fixtures (tiny wav/mp4 made
  with FFmpeg lavfi, fake transcripts) — must pass offline in < 60 s.
- Integration test `--demo` mode: generates a synthetic 45 s "streamer" clip with TTS-free tone
  audio and a generated transcript, runs the whole pipeline end-to-end in `dry_run` (writes into
  a tmp output root), asserts 2 videos + 2 txt + DB rows.
- Live test with authorized CC-BY source is a manual step documented in README.
- Honest reporting: a component is only "verified" if a test exercised it.

## 10. What each agent owns (disjoint writes)

| Agent | Write scope |
|---|---|
| Core | `scripts/cg/{__init__,paths,settings,logs,db,permissions}.py`, `config/*.yaml`, `queue/README.md` |
| Discovery | `scripts/cg/{discover,download}.py`, `config/creators.yaml` (seeds) |
| Highlights | `scripts/cg/{analyze,highlights}.py` |
| Render | `scripts/cg/{render,verify}.py` |
| Copy | `scripts/cg/{copywriter,export}.py` |
| Orchestration | `scripts/cg/{pipeline,scheduler,report,cli}.py`, `scripts/*.bat`, `scripts/register_task.ps1` |
| QA | `tests/**`, `scripts/cg/selftest.py` (may only add this file) |

Nobody edits another agent's files. Requests for cross-module changes go to the Lead.
