"""Single entry point: ``python -m cg <command>``.

    python -m cg doctor                 # environment + config health check
    python -m cg status                 # counts, target progress, scheduler state
    python -m cg discover [--limit N]   # find sources, gate by permission
    python -m cg run [--no-discover]    # one full cycle (download → export)
    python -m cg loop                   # stay resident, run on schedule
    python -m cg dashboard [--open]     # local web dashboard
    python -m cg report [--weekly]      # write the daily/weekly report
    python -m cg creators               # list permission status
    python -m cg approve SLUG --evidence URL [--terms TEXT] [--credit TEXT]
    python -m cg selftest               # run every module's self check
    python -m cg checklist              # write + print reports/CHECKLIST.md
    python -m cg kpis                   # write reports/kpis.json
    python -m cg archive [--apply]      # retention housekeeping (dry-run first)
    python -m cg health [--offline]     # "is anything silently broken?" (exit 1 if red)
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from . import db, logs, paths, settings

COMMANDS = ("doctor", "status", "discover", "run", "loop", "dashboard", "report", "creators",
            "approve", "selftest", "init", "checklist", "kpis", "archive", "health",
            "wheretoday")


def _p(*a, **kw) -> None:
    """Print, downgrading characters the console codepage cannot encode.

    Windows consoles default to cp1252, where the rupee sign in the KPI output
    raises UnicodeEncodeError; the JSON on disk keeps the real character.
    """
    try:
        print(*a, **kw)
    except UnicodeEncodeError:
        print(*(str(x).encode("ascii", "replace").decode("ascii") for x in a), **kw)


# --------------------------------------------------------------------------- #
# commands                                                                     #
# --------------------------------------------------------------------------- #
def cmd_init(_: argparse.Namespace) -> int:
    paths.ensure()
    db.init_db()
    cfg = settings.load()
    _p(f"created {paths.data()} layout, database, and default config")
    _p(f"daily_target={cfg.daily_target} run_times={cfg.schedule.run_times} tz={cfg.timezone}")
    return 0


def cmd_doctor(_: argparse.Namespace) -> int:
    problems = 0
    _p("clippergod doctor")
    _p("-" * 60)
    _p(f"python          {sys.version.split()[0]}  ({sys.executable})")
    for tool in ("ffmpeg", "ffprobe"):
        exe = shutil.which(tool)
        if exe:
            out = subprocess.run([tool, "-version"], capture_output=True, text=True)
            _p(f"{tool:<15} {out.stdout.splitlines()[0][:60] if out.stdout else 'ok'}")
        else:
            _p(f"{tool:<15} MISSING — install ffmpeg and add it to PATH")
            problems += 1
    try:
        import faster_whisper  # noqa: F401

        _p("faster-whisper  ok")
    except ImportError:
        _p("faster-whisper  MISSING — pip install faster-whisper")
        problems += 1
    try:
        import yt_dlp

        _p(f"yt-dlp          {yt_dlp.version.__version__}")
    except ImportError:
        _p("yt-dlp          MISSING — pip install yt-dlp")
        problems += 1
    cfg = settings.load()
    tz_ok = settings._has_zoneinfo(cfg.timezone)
    tz_msg = "system tzdata found" if tz_ok else "no tzdata; fixed +05:30 fallback offset in use"
    _p(f"timezone        {cfg.timezone} — {tz_msg}")
    if not tz_ok:
        _p("                (Asia/Kolkata falls back to a fixed +05:30 offset; fine)")
    paths.ensure()
    db.init_db()
    stats = db.stats()
    _p(f"database        {paths.db_path()}  ({stats['creators_total']} creators, "
       f"{stats['sources_total']} sources, {stats['clips_total']} clips)")
    from . import permissions

    creators = permissions.load_creators(force=True)
    approved = [c for c in creators if c.status == "approved"]
    _p(f"permission      {len(approved)} approved of {len(creators)} in config/creators.yaml")
    if not approved:
        _p("                BLOCKER: no creator is approved, so no source can be processed.")
        _p("                Add evidence links to config/creators.yaml (see README).")
        problems += 1
    out = paths.dir(".keep/processing") / "_doctor_write_test.tmp"
    try:
        out.write_text("ok", encoding="utf-8")
        out.unlink()
        _p("disk write      ok")
    except OSError as exc:
        _p(f"disk write      FAILED: {exc}")
        problems += 1
    free_gb = shutil.disk_usage(paths.data()).free / 1024 ** 3
    _p(f"free space      {free_gb:.1f} GB")
    if free_gb < 10:
        _p("                WARNING: under 10 GB free — the pipeline will refuse to download")
        problems += 1
    model_dir = paths.dir(".keep/models")
    _p(f"whisper model   {cfg.whisper.model} ({'cached' if any(model_dir.iterdir()) else 'downloads on first run (~500 MB small)'})")
    _p("-" * 60)
    _p("no blocking problems" if problems == 0 else f"{problems} problem(s) to fix above")
    return 0 if problems == 0 else 1


def cmd_status(_: argparse.Namespace) -> int:
    from . import pipeline, scheduler

    stats = db.stats()
    cfg = settings.load()
    from . import permissions

    if stats["creators_total"] != len(permissions.load_creators()):
        _p(f"WARNING: the creators table has {stats['creators_total']} row(s) but "
           f"config/creators.yaml lists {len(permissions.load_creators())} — they are not "
           "synced; the YAML file is the permission source of truth")
    try:
        today = pipeline.clips_today()
        paused = pipeline.is_paused()
    except Exception as exc:                                       # noqa: BLE001
        # ponytail: degrades instead of dying when cg/render.py fails to import
        _p(f"WARNING: pipeline unavailable ({type(exc).__name__}: {str(exc)[:100]}) — "
           "using DB counts")
        today, paused = _clips_today(), _is_paused()
    sched = scheduler.status()
    _p(f"target       {today}/{cfg.daily_target} clips finished today")
    _p(f"paused       {paused}")
    _p(f"next run     {sched['next_run']} ({cfg.timezone}), times {sched['run_times']}")
    _p(f"sources      {stats['sources_total']} total | new {stats['sources_new']} | analyzed "
       f"{stats['sources_analyzed']} | failed {stats['sources_failed']} | "
       f"pending-permission {stats['sources_pending_review']}")
    _p(f"moments      {stats['moments']} detected, {stats['moments_used']} used")
    _p(f"clips        {stats['clips_total']}")
    _p(f"jobs         queued {stats['jobs_queued']}, running {stats['jobs_running']}, "
       f"failed {stats['jobs_failed']}")
    return 0


def cmd_discover(a: argparse.Namespace) -> int:
    from . import discover

    result: dict = {}
    targets = list(a.creator or [])
    wanted = None if not targets else [t.strip() for t in targets]
    for creator in (wanted or [None]):
        if creator:
            res = discover.run(creator, limit=a.limit)
            result[creator] = res
            _p(json.dumps(res, indent=2, default=str))
        else:
            from . import permissions

            for c in permissions.load_creators():
                if c.status != "approved":
                    continue
                res = discover.run(c.slug, limit=a.limit)
                result[c.slug] = res
                _p(f"{c.slug}: {res.get('new', 0)} new, {res.get('gated', 0)} gated, "
                   f"{res.get('filtered', 0)} filtered")
    return 0


def cmd_run(a: argparse.Namespace) -> int:
    from . import pipeline

    summary = pipeline.run_daily(discover_first=not a.no_discover, max_sources=a.max_sources)
    _p(json.dumps(summary, indent=2, default=str))
    return 0


def cmd_loop(_: argparse.Namespace) -> int:
    from . import scheduler

    scheduler.loop()
    return 0


def cmd_dashboard(a: argparse.Namespace) -> int:
    # the UI lives in scripts/dashboard (sibling of the package), not in cg/
    import sys
    from pathlib import Path

    scripts_dir = str(Path(__file__).resolve().parent.parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from dashboard import server

    server.serve(a.port, open_browser=a.open)
    return 0


def cmd_report(a: argparse.Namespace) -> int:
    from . import report

    p = report.write_weekly() if a.weekly else report.write_daily()
    _p(str(p))
    return 0


def cmd_creators(_: argparse.Namespace) -> int:
    from . import permissions

    rows = permissions.load_creators(force=True)
    width = max((len(c.slug) for c in rows), default=10)
    for c in sorted(rows, key=lambda x: (x.status != "approved", x.slug)):
        flag = "OK " if c.status == "approved" else "-- "
        _p(f"{flag}{c.slug:<{width}}  {c.status:<15} {c.name}"
           + (f"  [{c.evidence_url}]" if c.evidence_url else ""))
    return 0


def cmd_approve(a: argparse.Namespace) -> int:
    """Approve a creator by editing creators.yaml in place (evidence is mandatory)."""
    import re

    cfg_file = paths.data() / "config" / "creators.yaml"
    text = cfg_file.read_text(encoding="utf-8")
    slug = a.slug.strip().lower()
    if not re.search(rf"slug:\s*{re.escape(slug)}\b", text):
        _p(f"slug {slug!r} not found in {cfg_file}")
        return 2
    if not a.evidence.startswith(("http://", "https://")):
        _p("--evidence must be an http(s) URL that shows the creator's clipping permission")
        return 2
    lines = text.splitlines()
    inside = False
    out: list[str] = []
    seen = {"status": False, "evidence_url": False, "terms": False, "credit_text": False}
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("- slug:") or stripped.startswith("slug:"):
            inside = re.search(rf"slug:\s*{re.escape(slug)}\b", stripped) is not None
        if inside:
            indent = line[: len(line) - len(line.lstrip())]
            for key, value in (("status", "approved"), ("evidence_url", a.evidence),
                               ("terms", a.terms), ("credit_text", a.credit)):
                if stripped.startswith(f"{key}:"):
                    seen[key] = True
                    if value is not None:
                        line = f"{indent}{key}: {value}"
            if stripped.startswith("slug:") or stripped.startswith("- slug:"):
                pass
            # pending_permission placeholder is not a real key; ignore
        out.append(line)
    # if a field was missing, append it right after the slug line
    for key, value in (("status", "approved"), ("evidence_url", a.evidence),
                       ("terms", a.terms), ("credit_text", a.credit)):
        if not seen[key] and value is not None:
            idx = next(i for i, l in enumerate(out)
                       if re.search(rf"slug:\s*{re.escape(slug)}\b", l))
            indent = " " * (len(out[idx]) - len(out[idx].lstrip()) + 2)
            out.insert(idx + 1, f"{indent}{key}: {value}")
    cfg_file.write_text("\n".join(out) + "\n", encoding="utf-8")
    from . import permissions

    creator = permissions.get_creator(slug, force=True)
    allowed, state, reason = permissions.check(creator)
    _p(f"{slug}: status={state} allowed={allowed} — {reason}")
    return 0 if allowed else 1


def _local_day_start() -> str:
    """Midnight today in the configured zone, as an aware ISO string.

    Same boundary ``pipeline.clips_today()`` uses, but without importing the
    pipeline (which pulls in cg.render).
    """
    from datetime import datetime

    return datetime.now(settings.tzinfo()).replace(hour=0, minute=0, second=0,
                                                   microsecond=0).isoformat()


def _clips_today() -> int:
    return len(db.list_clips(since=_local_day_start()))


def _is_paused() -> bool:
    return db.get_kv("automation_paused") == "1"


def cmd_checklist(_: argparse.Namespace) -> int:
    from . import checklist

    _p(checklist.render())
    _p(f"\nwritten: {checklist.write()}")
    return 0


def cmd_wheretoday(_: argparse.Namespace) -> int:
    """Print today's upload folders (one path per line) for the launcher.

    Prints only folders that exist, so ``open_today.bat`` never opens an empty
    window: if today has no batch yet it prints nothing and says why on stderr.
    """
    from . import paths

    month, batch = paths.export_batch()
    printed = 0
    for platform in paths.PLATFORMS:
        folder = paths.dir(platform) / month / batch
        if folder.is_dir() and any(folder.iterdir()):
            print(str(folder))
            printed += 1
    if not printed:
        print(f"no upload batch for {month}/{batch} yet", file=sys.stderr)
        return 1
    return 0


def cmd_kpis(_: argparse.Namespace) -> int:
    from . import kpis

    summary = kpis.collect()
    _p(kpis.render_text(summary))
    _p(f"\nwritten: {kpis.write()}")
    return 0


def cmd_archive(a: argparse.Namespace) -> int:
    from . import archive

    result = archive.run(apply=a.apply)
    _p(json.dumps(result, indent=2, default=str))
    mode = "APPLIED" if result["apply"] else "DRY RUN (nothing moved; pass --apply to execute)"
    verb = "archived" if result["apply"] else "would archive"
    _p(f"\n{mode}: {result['moved']} clip(s) {verb}, {result['sources_deleted']} source media "
       f"deleted, {result['processing_cleared']} processing folders cleared, "
       f"{result['orphans']} orphan(s) skipped, {result['bytes_freed']} bytes reclaimed")
    return 0


def cmd_health(a: argparse.Namespace) -> int:
    from . import health

    return health.main(["--offline"] if getattr(a, "offline", False) else [])


def cmd_selftest(_: argparse.Namespace) -> int:
    import importlib

    modules = ["paths", "settings", "logs", "db", "permissions", "guard", "discover", "download",
               "analyze", "highlights", "render", "copywriter", "clipvideos", "qa", "export",
               "verify", "pipeline", "scheduler", "report", "health", "dashboard"]
    failures = []
    for name in modules:
        try:
            mod = importlib.import_module(f"cg.{name}")
        except Exception as exc:                                   # noqa: BLE001
            failures.append((name, f"import failed: {exc}"))
            continue
        fn = getattr(mod, "_selftest", None)
        if fn is None:
            continue
        try:
            fn()
        except Exception as exc:                                   # noqa: BLE001
            failures.append((name, str(exc)[:400]))
    _p("")
    if failures:
        for name, err in failures:
            _p(f"FAIL  {name}: {err}")
        return 1
    _p(f"all {len(modules)} modules OK")
    return 0


# --------------------------------------------------------------------------- #
# argparse                                                                     #
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="cg", description="clippergod automation")
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("init").set_defaults(func=cmd_init)
    sub.add_parser("doctor").set_defaults(func=cmd_doctor)
    sub.add_parser("status").set_defaults(func=cmd_status)
    sub.add_parser("creators").set_defaults(func=cmd_creators)
    sub.add_parser("selftest").set_defaults(func=cmd_selftest)

    d = sub.add_parser("discover")
    d.add_argument("--creator", action="append", metavar="SLUG",
                   help="creator slug to target (repeatable; default: all approved)")
    d.add_argument("--limit", type=int, default=10)
    d.set_defaults(func=cmd_discover)

    r = sub.add_parser("run")
    r.add_argument("--no-discover", action="store_true")
    r.add_argument("--max-sources", type=int)
    r.set_defaults(func=cmd_run)

    sub.add_parser("loop").set_defaults(func=cmd_loop)

    db_cmd = sub.add_parser("dashboard")
    db_cmd.add_argument("--port", type=int, default=8765)
    db_cmd.add_argument("--open", action="store_true")
    db_cmd.set_defaults(func=cmd_dashboard)

    rp = sub.add_parser("report")
    rp.add_argument("--weekly", action="store_true")
    rp.set_defaults(func=cmd_report)

    ap_ = sub.add_parser("approve")
    ap_.add_argument("slug")
    ap_.add_argument("--evidence", required=True)
    ap_.add_argument("--terms", default="clipping and reposting with credit permitted")
    ap_.add_argument("--credit", default=None)
    ap_.set_defaults(func=cmd_approve)

    sub.add_parser("checklist", help="write reports/CHECKLIST.md from live state"
                   ).set_defaults(func=cmd_checklist)
    sub.add_parser("kpis", help="write reports/kpis.json"
                   ).set_defaults(func=cmd_kpis)
    sub.add_parser("wheretoday",
                   help="print the upload folders for today, one per line"
                   ).set_defaults(func=cmd_wheretoday)
    ar = sub.add_parser("archive", help="retention housekeeping (dry-run unless --apply)")
    ar.add_argument("--apply", action="store_true", help="actually move/delete files")
    ar.set_defaults(func=cmd_archive)
    hl = sub.add_parser("health", help="is anything silently broken? (exit 1 if red)")
    hl.add_argument("--offline", action="store_true", help="skip the yt-dlp network probe")
    hl.set_defaults(func=cmd_health)
    return ap


def main(argv: list[str] | None = None) -> int:
    logs.setup_console()
    args = build_parser().parse_args(argv)
    paths.ensure()
    db.init_db()
    return int(args.func(args) or 0)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
