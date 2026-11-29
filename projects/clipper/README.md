# clippergod

Automatic short-clip factory for **YT Shorts + IG Reels**. It watches creators you
have permission to clip, finds the strongest moments, cuts them vertical with
burned captions, writes the copy, and drops finished files into folders you upload
by hand. No accounts, no APIs, no subscriptions — FFmpeg + faster-whisper + SQLite
on your own machine.

```
discover → permission gate → download → transcribe → find moments → render 9:16
        → write copy → QC gate → youtube/videos + insta/videos (manual upload)
```

## What it does NOT do

- It does not log into YouTube or Instagram. **You upload the files yourself.**
- It does not invent facts. Copy is extracted from the transcript; unknowns are marked.
- It does not clip a creator whose permission is `disabled` or unrecorded. Who counts
  as permitted is decided by `rights.mode` in `config/settings.yaml`:

| `rights.mode` | what it means |
|---|---|
| `owner_attested` | The owner states in writing that they hold permission (NDAs / direct agreements) for every creator in `config/creators.yaml` and will attach the documents when uploading. Every clip's metadata repeats that claim and the date it was made. The claim is the owner's, recorded verbatim — not a fact Clipper verified. |
| `evidence_none` | Strict mode: only creators with a real public `evidence_url` are clipped; everyone else stops at the review queue. Switch with one line in `settings.yaml`. |

Either way, `permission.evidence_url`, `terms` and `credit_text` are copied into every
clip's `.txt`, so a strike or a claim always has a paper trail.

---

## 1. Folder layout

```
projects/clipper/
├── youtube/                       ← open this to upload to Shorts
│   └── 2026-10/day-07/mrbeast/
│       ├── videos/      mrbeast_hot_wings_001.mp4
│       ├── metadata/    mrbeast_hot_wings_001.txt   (title, description, hashtags, credit)
│       └── thumbnails/  mrbeast_hot_wings_001.jpg
├── insta/                         ← open this to upload to Reels
│   └── 2026-10/day-07/mrbeast/  (same three folders, Reels-specific copy)
├── config/            creators.yaml  ← the creator allowlist
│                      settings.yaml  ← target, schedule, render look
├── reports/           daily-YYYY-MM-DD.md, index.csv, kpis.json, CHECKLIST.md, health.json
├── database/          clipper.db (SQLite, WAL) — the single source of truth
├── logs/              clipper.log, errors.log (rotated)
├── scripts/           code (cg/ package, dashboard/, launchers)
├── tests/             pytest suite
└── .keep/             machine data you never need to open
    ├── sources/       downloaded source video + transcript, per creator/video
    ├── processing/    render scratch — safe to delete at any time
    ├── models/        whisper model cache (re-downloadable)
    ├── queue/         run-*.json, review-*.json, last-run.json
    └── archive/       clips retired by retention (moved, never deleted)
```

**Why it looks like this.** You upload a day at a time, so every clip lands under
the day it was made: open `youtube/2026-10/day-07/`, and you see exactly that
day's creators, one folder each, with the video, its copy and its thumbnail
together. The month level keeps 30 day-folders from becoming one endless list.
Nothing you open sits next to 2 GB of raw video — that lives in `.keep/`.

**Naming rule:** every clip is `<creator_slug>_<topic>_<NNN>` — e.g.
`mrbeast_surprising_reaction_001.mp4`. The same id is used in both platform
folders, so a clip is always traceable across YouTube, Instagram, the database
and `reports/index.csv`. No `final.mp4`, no timestamps in filenames, no random names.

---

## 2. Install (one time)

```powershell
cd "C:\Projects\Projects\clipper automation"
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Requires **FFmpeg + ffprobe on PATH** (already installed here: 8.1.1 full build).

Initialise:

```powershell
cd projects\clipper\scripts
..\..\..\.venv\Scripts\python.exe -m cg init
..\..\..\.venv\Scripts\python.exe -m cg doctor     # tells you exactly what is missing
```

## 3. The only thing you must fill in: permissions

Clip channels live and die by permission. The public example
`config/creators.example.yaml` is an empty allowlist. Copy it to
`config/creators.yaml` and add only creators for whom you have permission.
The real `creators.yaml` and `settings.yaml` are per-machine owner data and are
ignored by Git. Do not publish either file.

`rights.mode: evidence_none` is the conservative setting: only an approved
creator with a public evidence URL can pass. `rights.mode: owner_attested`
records the owner's explicit claim that permission exists, including the
attestation date and owner name when configured. The program copies that claim
into output metadata but cannot independently verify private agreements. Use
that mode only when the owner can substantiate the claim outside this tool.

```yaml
[]
```

After documenting permission in the creator's entry, approve it using the CLI
from `scripts/`:

Run `python -m cg approve --help` to see the exact options. Supply the creator's
real slug, a real public evidence URL when using `evidence_none`, the permitted
terms, and the exact credit. Then run `python -m cg creators` to check the saved
permission state.

Anything discovered for a non-approved creator is written to
`queue/review-YYYY-MM-DD.json` instead of being downloaded.

## 4. Run it

```powershell
cd projects\clipper\scripts

..\..\..\.venv\Scripts\python.exe -m cg status      # target progress, queue, next run
..\..\..\.venv\Scripts\python.exe -m cg health      # is anything silently broken? (exit 1 = yes)
..\..\..\.venv\Scripts\python.exe -m cg run         # one full cycle now
..\..\..\.venv\Scripts\python.exe -m cg loop        # stay resident, run at 09:00 & 21:00 (Asia/Kolkata)
..\..\..\.venv\Scripts\python.exe -m cg dashboard --open   # local UI on http://127.0.0.1:8765
```

The dashboard has six panels: **Today** (target progress, per-creator count, disk),
**Ready to upload** (thumbnail, title, duration, and buttons that reveal the
YouTube/Instagram folders in Explorer — this is the panel you use every day),
**QA** (run `cg.qa` on any clip from a button), **Pipeline health** (queued/running/
failed jobs with their error text, last run outcome), **Creators**, and a permanent
notice stating who the clips are cleared for and on what basis.

Daily double-click launchers live in `projects\clipper\scripts\`:

| file | what it does |
|---|---|
| `start_clipper.bat` | starts the resident scheduler (runs at startup and at every configured time) |
| `run_once.bat` | one cycle, window stays open with the result |
| `open_today.bat` | **start here every day**: opens today's `youtube/` and `insta/` day folders plus the dashboard |
| `dashboard.bat` | opens the local dashboard |
| `register_task.ps1` | (optional) registers the scheduler with Windows Task Scheduler at logon — see §7 |

## 5. What lands where, and what to do with it

After a run, for each clip you get six files:

```
youtube/videos/mrbeast_surprising_reaction_001.mp4
youtube/metadata/mrbeast_surprising_reaction_001.txt
youtube/thumbnails/mrbeast_surprising_reaction_001.jpg
insta/videos/mrbeast_surprising_reaction_001.mp4
insta/metadata/mrbeast_surprising_reaction_001.txt
insta/thumbnails/mrbeast_surprising_reaction_001.jpg
```

Open the `.txt`, copy the title/description/caption/hashtags, upload the `.mp4`,
post. The `.txt` always contains the creator credit and the source link — keep
them, they are the condition of the permission.

The `.txt` sections (fixed template): `CLIP INFORMATION`, `CLIP DESCRIPTION`
(what actually happens), `WHY THIS MOMENT IS INTERESTING`, `YOUTUBE SHORTS`,
`INSTAGRAM REELS`, `EDITORIAL NOTES`. The YouTube file lists the YouTube section
first; the Instagram file lists the Instagram section first.

`reports/index.csv` is the master list: clip id, creator, category, timestamps,
source URL, both file paths, permission status.

## 6. Quality gates (why a file is missing)

A clip is only published if it passes:

- **Permission** — allowed by the configured mode, with valid public evidence or
  a recorded owner attestation; expired permissions are blocked.
- **Render** — 1080x1920, h264 + aac, yuv420p, correct duration, audio present.
- **Loudness** — -14 LUFS integrated, true peak ≤ -1.5 dBTP for both platforms.
- **Visual** — no black/letterboxed output, blur-pad background present, a caption
  block ≥100 px tall in ≥60 % of sampled frames, and the brand badge present in the
  top band (`python -m cg.qa <file.mp4>`, run inside `pipeline.render_moment` so a
  failed clip never reaches `youtube/` or `insta/`).
- **Metadata** — all six headings, no `TODO`/placeholder text, credit + source URL present.

Failed clips stay in `processing/` with `ffmpeg.log` and `status=qc_failed`; the
reason appears in `logs/errors.log`, the dashboard "Failed jobs" panel and the daily
report.

### Inspecting a clip yourself

```powershell
cd projects\clipper\scripts
..\..\..\.venv\Scripts\python.exe -m cg.qa ..\youtube\videos\<clip_id>.mp4          # human summary, exit 0/1
..\..\..\.venv\Scripts\python.exe -m cg.qa ..\youtube\videos\<clip_id>.mp4 --json   # every measurement
```

## 7. Schedule (optional)

The resident loop (`start_clipper.bat`) is the simplest option. To start it
automatically at logon:

```powershell
cd projects\clipper\scripts
powershell -ExecutionPolicy Bypass -File .\register_task.ps1
```

Unregister with `Unregister-ScheduledTask -TaskName clippergod` .
Run times are in `config/settings.yaml` → `schedule.run_times` (24h, local,
`Asia/Kolkata`). Editing them is picked up by the running loop within 5 minutes.

## 8. Tests and diagnostics

```powershell
cd projects\clipper\scripts
..\..\..\.venv\Scripts\python.exe -m cg selftest         # every module's self-check (21 modules)
..\..\..\.venv\Scripts\python.exe -m pytest ..\tests -q  # full suite (117 tests, ~14 s)
..\..\..\.venv\Scripts\python.exe -m cg health           # 10 live checks; exit 1 when something is red
..\..\..\.venv\Scripts\python.exe -m cg checklist        # what YOU still need to do (reports/CHECKLIST.md)
..\..\..\.venv\Scripts\python.exe -m cg kpis             # measured throughput, jobs, disk, cost (reports/kpis.json)
..\..\..\.venv\Scripts\python.exe -m cg archive          # retention dry-run (--apply to execute)
```

`cg health` is the one to wire into your morning routine: it reports ffmpeg/yt-dlp/
whisper availability, free disk against the floor, database integrity, jobs stuck
running past `jobs.stale_after_minutes`, failures in the last 24 h, clips stuck in
`qc_failed`, whether the last scheduled run finished, and whether today's target is
at risk. It writes `reports/health.json`.

## 9. Disk & retention

`python -m cg archive` implements the policy below (dry-run by default; `--apply`
executes). It never deletes a file it cannot find in the database, and never
deletes a transcript.

Sources are large. `settings.yaml` → `retention` keeps sources for N days after a
clip is exported and keeps the `archive/` copy of retired clips. The pipeline
refuses to download below `storage.disk_floor_gb` free space. A 2-hour stream VOD is
~1-3 GB; 10 clips/day off long VODs will eat ~30-60 GB/month unless retention is
lowered.

## 10. Honest limits (measured on this machine, 2026-10-24)

Measured tonight, not estimated:

| step | measurement |
|---|---|
| transcription, whisper `tiny` int8 | **22–24x realtime** (29.5 min transcribed in 74 s; 11.7 min in 31.7 s) |
| transcription, whisper `small` int8 | 3.0x realtime (46 min in 936 s) — used as the *second opinion* only |
| word-consensus check (tiny + small) | +0.36x, i.e. ~1.4x the tiny-only transcription time |
| render, both platform variants | **68.6 s mean per clip** (8 measured samples: 2-pass loudnorm, libx264 veryfast) |
| daily output achieved | **8 clips in one evening**, 0 render failures, 16/16 files passing QA |
| recurring cost | **₹0/month**, ₹0 API spend |

- **CPU only, no GPU.** The ceiling comes from `limits.max_sources_per_run` ×
  `limits.max_clips_per_source` × runs/day, not from the renderer. With the default
  settings the honest ceiling is **~18 clips/day** — your target of 10/day needs 4–5
  short sources and about 1.4 h of machine time (transcription is the expensive step).
  Raise `limits.max_source_minutes` only if you accept ~1 min of machine time per
  video-minute.
- **Quotes are cross-checked, not trusted.** Whisper's own confidence is unreliable on
  edited/AI-narrated audio (a line it labelled "Fan paned." at 99 % confidence is
  really "Damn, you're fast"), so a second, independently-trained model re-hears the
  audio and every word the two disagree on is barred from being quoted. Consequence:
  on heavily edited audio a clip may carry no quotation marks at all — that is the
  gate working, not a bug.
- **Copy is extractive, not creative.** It quotes and frames what was said; a human
  editor would write better hooks. Structure, compliance lines and hashtags are
  handled for you.
- **No face tracking.** Portrait reframing uses blur-pad (safe, nothing lost) or a
  motion-centroid crop. Talking-head clips with a static frame stay centred.
- **Discovery is a watchlist poll**, not an algorithm: it fetches recent uploads
  per approved channel via yt-dlp. YouTube rate-limits aggressive polling; two runs
  a day is well inside safe limits. Twitch VODs are subscriber-gated for most
  streamers, so add their YouTube channels instead (already the case for Kai Cenat,
  xQc, Adin Ross, Pokimane, Valkyrae, Sykkuno, HasanAbi, Asmongold, Ninja, shroud,
  Typical Gamer, Clix, Jynxzi, CaseOh, Ludwig).

## License

MIT (see the parent clipper automation/LICENSE).
