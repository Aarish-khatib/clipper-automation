# clippergod

One-time setup for a zero-cost, manual-upload clipping system. Everything runs
locally; there is no hosted service, no API key, no subscription.

## 1. Python environment

Already created in this project:

```
C:\Projects\Projects\clipper automation\.venv
```

To rebuild it from scratch:

```powershell
cd "C:\Projects\Projects\clipper automation"
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` pins: `yt-dlp`, `faster-whisper`, `ctranslate2`, `av`, `numpy`,
`Pillow`, `PyYAML`, `requests`, `pytest`.

## 2. FFmpeg

FFmpeg **and** ffprobe must be on PATH (the project was developed against the
gyan.dev 8.x full build). Verify:

```powershell
ffmpeg -version
ffprobe -version
```

## 3. Initialise

```powershell
cd "C:\Projects\Projects\clipper automation\projects\clipper\scripts"
..\..\..\.venv\Scripts\python.exe -m cg init
..\..\..\.venv\Scripts\python.exe -m cg doctor
```

`doctor` prints a checklist: ffmpeg, whisper, yt-dlp, timezone, database, disk
space, and — the important one — **how many creators are approved**.

## 4. First run

```powershell
..\..\..\.venv\Scripts\python.exe -m cg creators     # who is approved?
..\..\..\.venv\Scripts\python.exe -m cg run          # one cycle
..\..\..\.venv\Scripts\python.exe -m cg status       # progress against today's target
```

Before any creator is approved, a run is expected to produce **zero clips** and
write the discovered videos into `queue/review-YYYY-MM-DD.json` instead. That is
the permission gate working, not a bug.

## 5. Everyday use

Double-click in `projects\clipper\scripts\`:

* `start_clipper.bat` — starts the resident scheduler (leave it open)
* `run_once.bat` — runs one cycle immediately
* `dashboard.bat` — local web dashboard
* `doctor.bat` — environment check

Optional: start the scheduler at logon with
`powershell -ExecutionPolicy Bypass -File .\register_task.ps1`.

## 6. Upload

`youtube\videos\` and `insta\videos\` hold the finished files; the matching
`.txt` in the `metadata\` folder is the copy to paste. Uploading is manual by
design — the system never touches your accounts.

## 7. Where things go wrong

* `logs\errors.log` — exceptions with tracebacks
* `reports\daily-<date>.md` — what happened today, and why if the target was missed
* `reports\index.csv` — every clip ever made, with both platform paths
* `processing\<clip_id>\ffmpeg.log` — the literal FFmpeg command lines and stderr
  for anything that failed QC
