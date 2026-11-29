"""Owner-facing dashboard for clippergod — what to upload, what is broken, who is cleared.

    python scripts/dashboard/server.py [--port 8765] [--open]

Read-only except three deliberate actions: reveal a folder in Explorer, run
``cg.qa`` on one clip, and copy paths (client-side only). Binds to 127.0.0.1,
ships no external assets, and imports the pipeline's own helpers
(:mod:`cg.db`, :mod:`cg.settings`, :mod:`cg.permissions`, :mod:`cg.qa`) instead
of re-reading the database by hand — the single exception is the ``run_log``
tail, which has no helper.

Every panel is built from what is really on disk: a missing thumbnail, a clip
whose video was never rendered, or a creator that is not cleared is *shown*,
never hidden. ``/api/state`` is one payload; the page renders it.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

_SCRIPTS = Path(__file__).resolve().parent.parent
if str(_SCRIPTS) not in sys.path:                     # run as a plain script, not a package
    sys.path.insert(0, str(_SCRIPTS))

from cg import db, logs, paths, permissions, qa, settings   # noqa: E402

log = logs.get_logger("dashboard")

UI_PATH = Path(__file__).resolve().parent / "ui.html"
QA_CACHE = Path(__file__).resolve().parent / "qa-cache.json"
CLIP_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_]{0,79}$")
CACHE_TTL_S = 4.0
_qa_lock = threading.Lock()
_state_cache: dict[str, Any] = {}


# --------------------------------------------------------------------------- #
# small readers                                                                #
# --------------------------------------------------------------------------- #
def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write_json(path: Path, payload: Any) -> None:
    tmp = path.with_suffix(".json.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        tmp.replace(path)
    except OSError as exc:
        log.warning("dashboard: cannot write %s: %s", path, exc)


def _mmss(seconds: float | None) -> str:
    if not seconds or seconds <= 0:
        return "–"
    s = int(round(float(seconds)))
    return f"{s // 60}:{s % 60:02d}"


def clip_title(clip_id: str, creator: str | None = None) -> str:
    """Title line of the YOUTUBE SHORTS block in the clip's metadata ``.txt``.

    Exports are grouped per creator (``youtube/<creator>/metadata/<clip>.txt``),
    so the creator folder is part of the lookup; when it is not known the file is
    searched for in every creator folder before giving up.
    """
    if creator:
        candidates = sorted(paths.dir("youtube").glob(f"*/*/{creator}/metadata/{clip_id}.txt"))
    else:
        candidates = sorted(paths.dir("youtube").glob(f"*/*/*/metadata/{clip_id}.txt"))
    for txt in candidates:
        try:
            lines = txt.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        return _title_from_lines(lines)
    return ""


def _title_from_lines(lines: list[str]) -> str:
    in_yt = False
    for line in lines:
        stripped = line.strip()
        if stripped.upper().startswith("YOUTUBE SHORTS"):
            in_yt = True
            continue
        if in_yt and stripped.upper().startswith("INSTAGRAM REELS"):
            break
        if in_yt and stripped.lower().startswith("- title:"):
            return stripped.split(":", 1)[1].strip()
    return ""


def _clip_path(platform: str, folder: str, creator: str, clip_id: str, ext: str,
               created_at: str | None) -> Path | None:
    """Where a clip's file lives, or ``None`` when it is not on disk.

    Exports sit in ``<platform>/<YYYY-MM>/day-NN/<creator>/<folder>/``. The day is
    derived from the clip's own timestamp; if the file is not there (an old batch,
    a hand-moved file) the creator's folders are searched rather than guessed.
    """
    try:
        expected = paths.export_dir(platform, creator, folder, created_at) / f"{clip_id}{ext}"
    except (ValueError, KeyError):
        expected = None
    if expected is not None and expected.is_file():
        return expected
    hits = sorted((paths.dir(platform)).glob(f"*/*/{creator}/{folder}/{clip_id}{ext}"))
    return hits[-1] if hits else expected


def _creator_of(clip: dict[str, Any], slugs: list[str]) -> str:
    src = db.get_source(clip.get("source_id")) if clip.get("source_id") else None
    if src and src.get("creator_slug"):
        return str(src["creator_slug"])
    cid = str(clip.get("clip_id") or "")
    for slug in sorted(slugs, key=len, reverse=True):   # longest match wins: foo_bar before foo
        if cid.startswith(slug + "_"):
            return slug
    return "?"


def _qa_cache() -> dict[str, Any]:
    data = _read_json(QA_CACHE)
    return data if isinstance(data, dict) else {}


def _stamp(path: Path) -> str:
    try:
        st = path.stat()
        return f"{int(st.st_mtime)}:{st.st_size}"
    except OSError:
        return ""


# --------------------------------------------------------------------------- #
# state                                                                        #
# --------------------------------------------------------------------------- #
def _today_clips() -> tuple[int, list[dict[str, Any]]]:
    """Clips whose created_at falls on today's local date (settings timezone)."""
    tz = settings.tzinfo()
    today = datetime.now(tz).date()
    rows = db.list_clips(limit=500)
    kept = []
    for c in rows:
        ts = str(c.get("created_at") or "")
        try:
            d = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        except ValueError:
            continue
        if d.tzinfo is None:
            d = d.replace(tzinfo=tz)
        if d.astimezone(tz).date() == today:
            kept.append(c)
    return len(kept), kept


def build_state() -> dict[str, Any]:
    """Everything the page needs, assembled from the real files and the DB."""
    cfg = settings.load()
    creators = permissions.load_creators()
    slugs = [c.slug for c in creators]
    qcache = _qa_cache()

    all_clips = db.list_clips(limit=300)
    rows: list[dict[str, Any]] = []
    for c in all_clips:
        cid = str(c["clip_id"])
        creator = _creator_of(c, slugs)
        created = str(c.get("created_at") or "") or None
        yt = _clip_path("youtube", "videos", creator, cid, ".mp4", created)
        ig = _clip_path("insta", "videos", creator, cid, ".mp4", created)
        thumb = _clip_path("youtube", "thumbnails", creator, cid, ".jpg", created)
        if thumb is None:
            thumb = _clip_path("insta", "thumbnails", creator, cid, ".jpg", created)
        yt = yt or Path()
        ig = ig or Path()
        cached = qcache.get(cid) or {}
        fresh = bool(cached) and cached.get("key") == _stamp(yt if yt.is_file() else ig)
        month, day = paths.export_batch(created)
        rows.append({
            "clip_id": cid,
            "creator": creator,
            "batch": f"{month}/{day}",
            "title": clip_title(cid, creator) or (c.get("yt_title") or "") or "(no metadata .txt)",
            "duration_s": c.get("duration_s"),
            "duration_label": _mmss(c.get("duration_s")),
            "status": c.get("status"),
            "created_at": c.get("created_at"),
            "thumb_url": f"/media/thumb/{cid}" if thumb and thumb.is_file() else "",
            "yt_path": str(yt) if yt.is_file() else "",
            "insta_path": str(ig) if ig.is_file() else "",
            "yt_exists": yt.is_file(), "insta_exists": ig.is_file(),
            "qa": ({"result": cached.get("result"), "failed": cached.get("failed") or [],
                    "at": cached.get("at"), "stale": not fresh} if cached else None),
        })

    today_n, today_rows = _today_clips()
    per: dict[str, int] = {}
    for c in today_rows:
        per[_creator_of(c, slugs)] = per.get(_creator_of(c, slugs), 0) + 1
    try:
        usage = shutil.disk_usage(str(paths.data()))
        disk = {"free_gb": round(usage.free / 1024 ** 3, 1),
                "total_gb": round(usage.total / 1024 ** 3, 1)}
    except OSError:
        disk = {"free_gb": None, "total_gb": None}

    counts = db.job_counts()
    failed = [{"id": j["id"], "kind": j["kind"], "target": j.get("clip_id") or j.get("source_id"),
               "attempts": j.get("attempts"), "max_attempts": j.get("max_attempts"),
               "error": (j.get("last_error") or "").strip()}
              for j in db.list_jobs(status="failed", limit=15)]
    active = [{"id": j["id"], "kind": j["kind"], "status": j["status"],
               "target": j.get("clip_id") or j.get("source_id"), "attempts": j.get("attempts")}
              for j in db.list_jobs(status=("queued", "running"), limit=12)]

    last_run = None
    try:
        with db.connect() as conn:                     # no helper for run_log; one read-only query
            row = conn.execute(
                "SELECT stage, run_date, started_at, finished_at, ok, detail FROM run_log "
                "ORDER BY id DESC LIMIT 1").fetchone()
        if row is not None:
            last_run = dict(row)
    except Exception as exc:                           # noqa: BLE001
        log.warning("dashboard: run_log unreadable: %s", exc)

    rights = cfg.rights
    notice = ""
    if rights.mode == "owner_attested":
        notice = (f"Every clip is produced under the owner's written permission claim dated "
                  f"{rights.attested_on or 'an unrecorded date'}; attach the documents when "
                  f"uploading. This is the owner's claim, not a verified fact.")
    creator_rows = []
    for c in creators:
        allowed, state, reason = permissions.check(c)
        creator_rows.append({"slug": c.slug, "name": c.name or c.slug, "platform": c.platform,
                             "status": c.status, "allowed": allowed, "state": state,
                             "reason": reason, "evidence_url": c.evidence_url})

    return {
        "version": 2,
        "generated_at": datetime.now(settings.tzinfo()).isoformat(timespec="seconds"),
        "today": {"clips": today_n, "target": cfg.daily_target,
                  "by_creator": [{"creator": k, "count": v}
                                 for k, v in sorted(per.items(), key=lambda kv: -kv[1])],
                  "disk_free_gb": disk["free_gb"], "disk_total_gb": disk["total_gb"],
                  "disk_floor_gb": cfg.storage.disk_floor_gb},
        "clips": rows,
        "jobs": {"counts": counts, "failed": failed, "active": active},
        "last_run": last_run,
        "creators": creator_rows,
        "rights": {"mode": rights.mode, "attested_by": rights.attested_by,
                   "attested_on": rights.attested_on, "notice": notice},
        "paused": db.get_kv("automation_paused", "0") == "1",
        "paths": {"data_root": str(paths.data()),
                  "youtube": str(paths.dir("youtube")),
                  "insta": str(paths.dir("insta"))},
    }


def cached_state() -> dict[str, Any]:
    now = time.time()
    hit = _state_cache.get("v")
    if hit and now - hit[0] < CACHE_TTL_S:
        return hit[1]
    state = build_state()
    _state_cache["v"] = (now, state)
    return state


# --------------------------------------------------------------------------- #
# actions                                                                      #
# --------------------------------------------------------------------------- #
def reveal(clip_id: str, platform: str) -> dict[str, Any]:
    """Open Explorer with the clip selected (or its day folder when absent)."""
    row = db.get_clip(clip_id) or {}
    creator = _creator_of(row, [c.slug for c in permissions.load_creators()])
    target = _clip_path(platform, "videos", creator, clip_id, ".mp4",
                        str(row.get("created_at") or "") or None) or Path()
    folder = target.parent if target.is_file() else paths.dir(platform)
    args = ["explorer", f"/select,{target}"] if target.is_file() else ["explorer", str(folder)]
    try:
        subprocess.Popen(args, close_fds=True)      # explorer never exits cleanly; don't wait
    except OSError as exc:
        log.warning("dashboard: explorer failed: %s", exc)
        return {"ok": False, "error": f"cannot open Explorer: {exc}",
                "path": str(target if target.is_file() else folder)}
    return {"ok": True, "path": str(target), "exists": target.is_file()}


def run_qa(clip_id: str) -> dict[str, Any]:
    """Run cg.qa on the rendered file and remember the verdict."""
    if not CLIP_ID_RE.match(clip_id):
        return {"ok": False, "error": "bad clip_id"}
    row = db.get_clip(clip_id) or {}
    creator = _creator_of(row, [c.slug for c in permissions.load_creators()])
    created = str(row.get("created_at") or "") or None
    target = _clip_path("youtube", "videos", creator, clip_id, ".mp4", created) or Path()
    if not target.is_file():
        target = _clip_path("insta", "videos", creator, clip_id, ".mp4", created) or Path()
    if not target.is_file():
        return {"ok": False, "error": f"no rendered video for {clip_id}", "result": "MISSING"}
    key = _stamp(target)
    with _qa_lock:
        started = time.time()
        try:
            report = qa.analyse(target)
            verdict = report.get("verdict") or {}
            entry = {"result": verdict.get("result"), "failed": verdict.get("failed") or [],
                     "at": datetime.now().isoformat(timespec="seconds"), "key": key,
                     "file": target.name, "seconds": round(time.time() - started, 1)}
        except (SystemExit, Exception) as exc:                       # noqa: BLE001
            entry = {"result": "ERROR", "failed": [str(exc)[:200]],
                     "at": datetime.now().isoformat(timespec="seconds"), "key": key,
                     "file": target.name, "seconds": round(time.time() - started, 1)}
        cache = _qa_cache()
        cache[clip_id] = entry
        _write_json(QA_CACHE, cache)
        _state_cache.clear()
        return {"ok": True, **entry}


# --------------------------------------------------------------------------- #
# HTTP                                                                         #
# --------------------------------------------------------------------------- #
class Handler(BaseHTTPRequestHandler):
    server_version = "clippergod-dashboard/2"

    def log_message(self, fmt: str, *args: Any) -> None:              # noqa: A003
        log.debug("http: " + fmt, *args)

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, payload: Any) -> None:
        self._send(code, json.dumps(payload, default=str).encode("utf-8"),
                   "application/json; charset=utf-8")

    def _body(self) -> dict[str, Any]:
        n = int(self.headers.get("Content-Length") or 0)
        if not n:
            return {}
        try:
            return json.loads(self.rfile.read(n).decode("utf-8") or "{}")
        except ValueError:
            return {}

    def do_GET(self) -> None:                                         # noqa: N802
        route = urllib.parse.urlparse(self.path).path
        if route in ("/", "/index.html"):
            try:
                self._send(200, UI_PATH.read_bytes(), "text/html; charset=utf-8")
            except OSError:
                self._send(500, b"dashboard/ui.html missing", "text/plain")
            return
        if route == "/api/state":
            try:
                self._json(200, cached_state())
            except Exception as exc:                                  # noqa: BLE001
                log.exception("dashboard state failed: %s", exc)
                self._json(500, {"error": str(exc)})
            return
        if route.startswith("/media/thumb/"):
            cid = route.rsplit("/", 1)[-1]
            if not CLIP_ID_RE.match(cid):
                self._json(400, {"error": "bad clip_id"})
                return
            for platform in paths.PLATFORMS:
                hits = sorted((paths.dir(platform)).glob(f"*/*/*/thumbnails/{cid}.jpg"))
                if hits:
                    self._send(200, hits[-1].read_bytes(), "image/jpeg")
                    return
            self._json(404, {"error": "no thumbnail"})
            return
        self._json(404, {"error": "not found"})

    def do_POST(self) -> None:                                        # noqa: N802
        route = urllib.parse.urlparse(self.path).path
        body = self._body()
        cid = str(body.get("clip_id") or "").strip()
        try:
            if route == "/api/reveal":
                platform = "insta" if str(body.get("platform")) == "insta" else "youtube"
                result = reveal(cid, platform)
            elif route == "/api/qa":
                result = run_qa(cid)
            else:
                result = {"ok": False, "error": f"unknown action {route}"}
        except Exception as exc:                                      # noqa: BLE001
            log.exception("dashboard action %s failed: %s", route, exc)
            result = {"ok": False, "error": str(exc)}
        self._json(200, result)


def serve(port: int = 8765, open_browser: bool = False) -> None:
    paths.ensure()
    db.init_db()
    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}/"
    log.info("dashboard on %s", url)
    print(f"clippergod dashboard: {url}  (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        log.info("dashboard stopped")
    finally:
        httpd.server_close()


def _selftest() -> None:                                              # pragma: no cover
    import os
    import tempfile
    import urllib.request

    old = os.environ.get("CLIPPER_ROOT")
    with tempfile.TemporaryDirectory() as td:
        os.environ["CLIPPER_ROOT"] = td
        try:
            paths.ensure()
            db.init_db()
            db.upsert_creator("demo", name="Demo", platform="youtube", status="approved")
            db.add_clip("demo_x_001", source_id=None, start_s=1.0, end_s=20.0,
                        category="funny", topic_slug="x", duration_s=19.0)
            (paths.export_dir("youtube", "demo", "metadata", "2026-10-24T12:00:00+05:30")
             / "demo_x_001.txt").write_text(
                "CLIP INFORMATION\n\nYOUTUBE SHORTS\n- Title: A demo title\n- Hashtags: #x\n"
                "\nINSTAGRAM REELS\n- Caption: hi\n", encoding="utf-8")
            state = build_state()
            assert state["version"] == 2
            assert state["today"]["target"] >= 1
            assert state["clips"][0]["title"] == "A demo title", state["clips"][0]["title"]
            assert state["clips"][0]["duration_label"] == "0:19"
            assert state["clips"][0]["yt_exists"] is False
            assert "demo" not in [r["slug"] for r in state["creators"]]   # watchlist is YAML-only
            assert state["rights"]["mode"] == "owner_attested"
            srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            port = srv.server_address[1]
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                base = f"http://127.0.0.1:{port}"
                with urllib.request.urlopen(base + "/", timeout=5) as r:
                    assert r.status == 200 and b"<html" in r.read().lower()
                with urllib.request.urlopen(base + "/api/state", timeout=5) as r:
                    assert json.loads(r.read())["version"] == 2
                req = urllib.request.Request(base + "/api/qa", data=b'{"clip_id":"demo_x_001"}',
                                             method="POST")
                with urllib.request.urlopen(req, timeout=30) as r:
                    got = json.loads(r.read())
                assert got["result"] == "MISSING", got        # no rendered file in a temp root
                req = urllib.request.Request(base + "/api/reveal",
                                             data=b'{"clip_id":"demo_x_001"}', method="POST")
                with urllib.request.urlopen(req, timeout=10) as r:
                    assert json.loads(r.read())["exists"] is False
            finally:
                srv.shutdown()
                srv.server_close()
        finally:
            if old is None:
                os.environ.pop("CLIPPER_ROOT", None)
            else:
                os.environ["CLIPPER_ROOT"] = old
    print("dashboard selftest OK")


if __name__ == "__main__":                                            # pragma: no cover
    ap = argparse.ArgumentParser(description="clippergod owner dashboard")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--open", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
    else:
        serve(a.port, a.open)
