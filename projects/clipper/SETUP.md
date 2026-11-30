# clippergod

One-time setup for a zero-cost, manual-upload clipping system. Everything runs
locally; there is no hosted service, no API key, no subscription.

## 1. Python environment

Open PowerShell in the root of your clone (the folder with `requirements.txt`). Create the virtual environment there:

```powershell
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

From the clone root, switch to the scripts folder. Keep this PowerShell window open for the remaining commands.

```powershell
cd projects\clipper\scripts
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

From `projects\clipper\scripts`, run
`..\..\..\.venv\Scripts\python.exe -m cg wheretoday` or double-click
`open_today.bat`. The command shows the current day’s output locations. Within
`projects\clipper\youtube` and `projects\clipper\insta`, open the
`YYYY-MM\day-DD\creator` folder. Upload the MP4 from `videos` and paste
the matching `.txt` from `metadata`.

## 7. Where things go wrong

* `logs\errors.log` — exceptions with tracebacks
* `reports\daily-<date>.md` — what happened today, and why if the target was missed
* `reports\index.csv` — every clip ever made, with both platform paths
* `processing\<clip_id>\ffmpeg.log` — the literal FFmpeg command lines and stderr
  for anything that failed QC
