# Project: clipper automation

Root note for the parent workspace. The actual product lives in
[`projects/clipper/`](projects/clipper/README.md).

[![CI](https://github.com/Aarish-khatib/clipper-automation/actions/workflows/ci.yml/badge.svg)](https://github.com/Aarish-khatib/clipper-automation/actions/workflows/ci.yml)

## What is here

| path | what it is |
|---|---|
| `PROJECT-SPEC.md` | the binding contract: folder layout, naming, permission model, DB schema, per-module specs, agent write scopes |
| `projects/clipper/` | product source, local configuration, databases, and generated output |
| `projects/clipper/README.md` | user guide: install, permissions, running it, what lands where |
| `projects/clipper/SETUP.md` | one-time setup checklist |
| `requirements.txt` | Python dependencies for the project venv |
| `LICENSE` | MIT, `Copyright (c) 2026 Aarish` |
| `.github/workflows/ci.yml` | CI: pytest suite on windows-latest and ubuntu-latest |
| `.venv/` | Python 3.14 environment with yt-dlp, faster-whisper, numpy, Pillow, PyYAML |

## Quick start

```powershell
cd "C:\Projects\Projects\clipper automation\projects\clipper\scripts"
..\..\..\.venv\Scripts\python.exe -m cg doctor
```

`doctor` is the single source of truth for "is this machine able to produce a
clip right now". The product ships with an empty, restrictive example allowlist.
The working machine's creator list and settings are local owner data and must
not be published. In `owner_attested` mode the software records the owner's
permission claim; it does not verify agreements independently. Use
`evidence_none` when every processed creator must have a public evidence URL.

## The 60-second version of how it works

1. `cg discover` polls each *approved* creator's recent uploads (yt-dlp, no API key).
2. Each candidate video is scored (recency, velocity, engagement, duration fit).
3. Permission is checked again per source; unapproved → `queue/review-<date>.json`.
4. Approved sources download, then transcribe locally with faster-whisper.
5. Moment detection picks 10-45 s windows that have a hook, a payoff and an end.
6. The renderer cuts 9:16 with burned captions and a `#clippergod` handle.
7. Copy is generated from the transcript only (no invented facts), QC-gated.
8. Files land in `youtube/` and `insta/` with a matching `.txt` for you to upload.

## Daily operation

* `start_clipper.bat` — resident scheduler, runs at 09:00 and 21:00 IST
* `run_once.bat` — one cycle now
* `dashboard.bat` — local dashboard (pause/resume, target, queue, failures, logs)
* `doctor.bat` — environment + permission check
* `reports/daily-<date>.md` — what was made today and why anything was missed

## Non-negotiables built into the code

* No automatic publishing, no OAuth, no account access — you upload by hand.
* A creator is processed only through the configured permission mode: a public
  evidence URL in `evidence_none`, or an explicit owner claim in
  `owner_attested`. Owner attestation is not independent verification.
* Credits and source links are written into every `.txt` automatically.
* Nothing is published unless it passes the render, loudness, visual and metadata gates.

## License

MIT. See LICENSE.
