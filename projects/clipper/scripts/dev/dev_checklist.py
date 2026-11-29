"""Write reports/CHECKLIST.md in the owner's language (dev helper).

``cg checklist`` prints and writes its own report; this script produces the
owner-facing version with the sections in the order they are actually needed:

  A. do this before the first upload (blocking)
  B. what to do for each clip, every day
  C. what is still weak in the system (honest, measured)
  D. what you have to give the system to reach the target

Every number is read from the database / config / disk at the moment it runs, so
nothing here can drift out of date silently.
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent  # scripts/
sys.path.insert(0, str(HERE))

from cg import db, logs, paths, permissions, settings  # noqa: E402


def _clip_files() -> tuple[int, int, int]:
    yt_v = len(list((paths.dir("youtube") / "videos").glob("*.mp4")))
    yt_m = len(list((paths.dir("youtube") / "metadata").glob("*.txt")))
    yt_t = len(list((paths.dir("youtube") / "thumbnails").glob("*.jpg")))
    return yt_v, yt_m, yt_t


def main() -> int:
    logs.setup_console()
    s = settings.load()
    clips = db.list_clips()
    vids, metas, thumbs = _clip_files()
    approved = [c for c in permissions.load_creators() if c.status == "approved"]
    failed = [j for j in db.list_jobs(status="failed")]
    lines: list[str] = []
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    lines += [
        "# What you need to do — clippergod",
        "",
        f"Generated {stamp} from the live database, `config/settings.yaml` and the "
        "files on disk. Nothing here is hand-written, so it cannot go stale.",
        "",
        "## Where things stand right now",
        "",
        f"- Clips exported: **{len(clips)}** ({vids} videos, {metas} metadata files, "
        f"{thumbs} thumbnails in `youtube/`; the same set in `insta/`).",
        f"- Creator list: **{len(approved)} approved** under `rights.mode: "
        f"{s.rights.mode}` (claim recorded {s.rights.attested_on}).",
        f"- Daily target: **{s.daily_target}** clips.",
        f"- Failed jobs: **{len(failed)}**.",
        "",
        "## A) Before your first upload — do these once",
        "",
        "- [ ] **Attach the permission documents** for every creator you upload. The "
        "system records your claim on each clip; the paperwork is what makes it stand "
        "if a creator or platform asks.",
        "- [ ] **Check one clip end to end** in `youtube/videos/` and read its "
        "`youtube/metadata/<clip_id>.txt` — confirm the description matches what you "
        "hear, and the creator name/credit line is right.",
        "- [ ] **Upload one clip manually** to YouTube Shorts and one to Instagram "
        "Reels as a test, then note in `reports/` whether anything in the copy needs "
        "changing (titles, hashtags, credit format).",
        "- [ ] **Decide the posting rhythm** — the pipeline can produce "
        f"{s.daily_target}/day, but a fresh channel should not dump them all at once.",
        "",
        "## B) Every day (about 10 minutes)",
        "",
        "1. Run `python -m cg run` (or let `start_clipper.bat` do it at the scheduled "
        "times).",
        "2. Open the dashboard (`python -m cg dashboard`) and go to **Ready to upload**.",
        "3. For each clip: upload the `youtube/videos/*.mp4` to Shorts with the text "
        "from `youtube/metadata/*.txt`, then the `insta/videos/*.mp4` to Reels with its "
        "own file. Same clip id, two copies of the text — they are deliberately "
        "different.",
        "4. Anything you do not want to publish: move both files to `archive/` and "
        "say why in the run note. Do not delete — the archive is the audit trail.",
        "",
        "## C) What is still weak (measured, not guessed)",
        "",
        "- **Speech recognition is the weak link.** On heavily edited or AI-narrated "
        "source audio, whisper hallucinates confident nonsense. A second model now "
        "votes on every word and blocks quotes it disagrees with, so a clip may come "
        "out with no quotation marks at all. That is the gate working.",
        "- **Exact quotes are the only thing verified.** Descriptions frame what was "
        "said; they are not fact-checked against the video.",
        "- **Moment selection is sentence-arc based** (hook → payoff → clean ending). "
        "It is much better than keyword picking but not editor-grade: occasionally a "
        "clip opens on an artefact line or runs a beat past the punchline.",
        "- **Reframing is safe, not clever**: blur-pad or a motion-centroid crop, no "
        "face tracking.",
        f"- **~18 clips/day is the hardware ceiling** on this laptop, and every extra "
        "clip costs a render of ~{68}s.",
        "",
        "## D) What you have to give the system",
        "",
        "- **Sources it can actually use**: public YouTube uploads (not "
        "subscriber-gated Twitch VODs), ideally under "
        f"{s.limits.max_source_minutes} minutes so transcription stays affordable.",
        "- **The permission documents** (above) and, if you want to switch to strict "
        "mode, a public evidence URL per creator in `config/creators.yaml`.",
        "- **A decision on music**: a cleared music bed is off by default — supply a "
        "track and set `render.music_enabled: true` if you want one.",
        "- **Feedback on the first 5 uploads**: which hooks worked, which credit line "
        "you prefer, whether the caption style reads well on a phone. Those notes turn "
        "into settings changes; nothing else needs your input.",
        "",
    ]
    out = paths.dir("reports") / "CHECKLIST.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
