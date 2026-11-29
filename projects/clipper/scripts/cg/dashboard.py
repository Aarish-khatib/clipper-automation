"""Read-only local dashboard: stdlib ``http.server`` + the poster API the UI expects.

    python -m cg.dashboard --open        # http://127.0.0.1:8765

Binds to 127.0.0.1 only (never exposed to the network). The POST endpoints map
straight onto existing modules: pause/resume → :mod:`cg.pipeline`, run-now →
:mod:`cg.scheduler`, retry-job → ``db.retry_job``, archive-clip →
``export.archive_clip``, set-target → ``settings.set_values``.
"""
from __future__ import annotations

import json
import mimetypes
import threading
import time
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

from . import db, export, logs, paths, pipeline, scheduler, settings

log = logs.get_logger("dashboard")

__all__ = ["build_state", "serve", "UI_PATH"]

UI_PATH = Path(__file__).resolve().parent.parent / "dashboard" / "ui.html"
CACHE_TTL_S = 3.0
_cache: dict[str, tuple[float, Any]] = {}
_run_lock = threading.Lock()


def _cached(key: str, fn: Callable[[], Any], ttl: float = CACHE_TTL_S) -> Any:
    hit = _cache.get(key)
    now = time.time()
    if hit and now - hit[0] < ttl:
        return hit[1]
    value = fn()
    _cache[key] = (now, value)
    return value


def _clip_rows(limit: int = 30) -> list[dict[str, Any]]:
    out = []
    for c in db.list_clips(limit=limit):
        files = {(f["platform"], f["kind"]) for f in db.list_files(c["clip_id"])}
        out.append({
            "clip_id": c["clip_id"], "category": c.get("category"),
            "duration_s": c.get("duration_s"), "status": c.get("status"),
            "created_at": c.get("created_at"), "start_s": c.get("start_s"),
            "end_s": c.get("end_s"), "permission_status": c.get("permission_status"),
            "youtube_ready": ("youtube", "video") in files,
            "insta_ready": ("insta", "video") in files,
        })
    return out


def build_state() -> dict[str, Any]:
    """Everything the dashboard renders, in one payload."""
    cfg = settings.load()
    stats = db.stats()
    clips = _clip_rows()
    today = pipeline.clips_today()
    jobs = db.list_jobs(limit=25)
    from . import permissions

    try:
        creators = [{"slug": c.slug, "name": c.name, "platform": c.platform,
                     "status": c.status, "evidence_url": c.evidence_url,
                     "credit_text": c.credit_text, "expiry": c.expiry}
                    for c in permissions.load_creators()]
    except Exception:                                              # noqa: BLE001
        creators = []
    review_files = sorted((paths.dir(".keep/queue")).glob("review-*.json"))
    review_rows: list[dict[str, Any]] = []
    for f in review_files[-3:]:
        try:
            review_rows.extend(json.loads(f.read_text(encoding="utf-8")))
        except ValueError:
            continue
    from . import report

    return {
        "generated_at": time.time(),
        "paused": pipeline.is_paused(),
        "paused_reason": db.get_kv("paused_reason", ""),
        "target": cfg.daily_target,
        "today": today,
        "progress_pct": min(100, round(100 * today / max(1, cfg.daily_target))),
        "dry_run": cfg.dry_run,
        "scheduler": scheduler.status(),
        "stats": stats,
        "clips": clips,
        "jobs": jobs,
        "creators": creators,
        "review_queue": review_rows[:50],
        "disk": report.disk_snapshot(),
        "last_run": _read_json(paths.dir(".keep/queue") / "last-run.json"),
        "logs_tail": logs.tail(40),
        "settings": {"look": cfg.render.look, "daily_target": cfg.daily_target,
                     "timezone": cfg.timezone, "run_times": cfg.schedule.run_times,
                     "max_source_minutes": cfg.limits.max_source_minutes},
    }


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# --------------------------------------------------------------------------- #
# HTTP                                                                         #
# --------------------------------------------------------------------------- #
class Handler(BaseHTTPRequestHandler):
    server_version = "clippergod/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:            # noqa: A003
        log.debug("http: " + fmt, *args)

    # ---- helpers ----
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
        length = int(self.headers.get("Content-Length") or 0)
        if not length:
            return {}
        try:
            return json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        except ValueError:
            return {}

    # ---- routes ----
    def do_GET(self) -> None:                                       # noqa: N802
        path = urllib.parse.urlparse(self.path).path
        if path in ("/", "/index.html"):
            try:
                body = UI_PATH.read_bytes()
            except OSError:
                self._send(500, b"dashboard/ui.html missing", "text/plain")
                return
            self._send(200, body, "text/html; charset=utf-8")
            return
        if path == "/api/state":
            try:
                self._json(200, build_state())
            except Exception as exc:                               # noqa: BLE001
                log.exception("dashboard state failed: %s", exc)
                self._json(500, {"error": str(exc)})
            return
        if path == "/api/report":
            try:
                p = report_path = paths.dir("reports")
                files = sorted(p.glob("daily-*.md"))
                latest = files[-1] if files else None
                self._json(200, {"report": latest.name if latest else None,
                                 "text": latest.read_text(encoding="utf-8") if latest else ""})
            except Exception as exc:                               # noqa: BLE001
                self._json(500, {"error": str(exc)})
            return
        # static assets next to ui.html (kept for future css/js splits)
        candidate = (UI_PATH.parent / path.lstrip("/")).resolve()
        if candidate.is_file() and UI_PATH.parent in candidate.parents:
            self._send(200, candidate.read_bytes(),
                       mimetypes.guess_type(str(candidate))[0] or "application/octet-stream")
            return
        self._json(404, {"error": "not found"})

    def do_POST(self) -> None:                                      # noqa: N802
        path = urllib.parse.urlparse(self.path).path
        body = self._body()
        try:
            result = self._dispatch(path, body)
        except Exception as exc:                                   # noqa: BLE001
            log.exception("dashboard action %s failed: %s", path, exc)
            self._json(500, {"ok": False, "error": str(exc)})
            return
        _cache.clear()
        self._json(200, result if isinstance(result, dict) else {"ok": True, "result": result})

    def _dispatch(self, path: str, body: dict[str, Any]) -> Any:
        if path == "/api/pause":
            pipeline.pause("dashboard")
            return {"ok": True, "paused": True}
        if path == "/api/resume":
            pipeline.resume()
            return {"ok": True, "paused": False}
        if path == "/api/run":
            if pipeline.is_paused():
                return {"ok": False, "error": "automation is paused — resume first"}
            if not _run_lock.acquire(blocking=False):
                return {"ok": False, "error": "a run is already in progress"}
            try:
                return {"ok": True, "summary": scheduler.run_once()}
            finally:
                _run_lock.release()
        if path == "/api/set-target":
            value = int(body.get("target") or 0)
            if not 1 <= value <= 30:
                return {"ok": False, "error": "target must be between 1 and 30"}
            settings.set_values({"daily_target": value})
            return {"ok": True, "target": value}
        if path == "/api/disable-source":
            slug = str(body.get("creator") or "").strip()
            if not slug:
                return {"ok": False, "error": "creator slug required"}
            from . import permissions as perms

            cfg_path = paths.data() / "config" / "creators.yaml"
            text = cfg_path.read_text(encoding="utf-8")
            marker = f"slug: {slug}"
            if marker not in text:
                return {"ok": False, "error": f"creator {slug} not in creators.yaml"}
            # flip status: approved -> paused (manual, evidence kept)
            lines = text.splitlines()
            inside = False
            out_lines = []
            for line in lines:
                if line.strip().startswith("- ") or line.strip().startswith("slug:"):
                    inside = marker in line
                if inside and line.strip().startswith("status:"):
                    line = line[: len(line) - len(line.lstrip())] + "status: disabled"
                out_lines.append(line)
            cfg_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
            perms.load_creators(force=True)
            return {"ok": True, "creator": slug, "status": "disabled"}
        if path == "/api/archive-clip":
            clip_id = str(body.get("clip_id") or "").strip()
            if not clip_id:
                return {"ok": False, "error": "clip_id required"}
            dest = export.archive_clip(clip_id)
            return {"ok": True, "archived_to": str(dest)}
        if path == "/api/retry-job":
            job_id = int(body.get("job_id") or 0)
            if db.retry_job(job_id):
                return {"ok": True, "job": job_id}
            return {"ok": False, "error": f"job {job_id} cannot be retried"}
        return {"ok": False, "error": f"unknown action {path}"}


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


def _selftest() -> None:  # pragma: no cover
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
                        category="funny", topic_slug="x")
            state = build_state()
            assert state["target"] >= 1 and state["today"] == 1
            assert state["clips"][0]["clip_id"] == "demo_x_001"
            assert "scheduler" in state and "disk" in state
            srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            port = srv.server_address[1]
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                base = f"http://127.0.0.1:{port}"
                with urllib.request.urlopen(base + "/", timeout=5) as r:
                    assert r.status == 200 and b"<html" in r.read().lower()
                with urllib.request.urlopen(base + "/api/state", timeout=5) as r:
                    payload = json.loads(r.read())
                    assert payload["today"] == 1
                req = urllib.request.Request(base + "/api/pause", data=b"{}", method="POST")
                with urllib.request.urlopen(req, timeout=5) as r:
                    assert json.loads(r.read())["paused"] is True
                assert pipeline.is_paused()
                req = urllib.request.Request(base + "/api/resume", data=b"{}", method="POST")
                with urllib.request.urlopen(req, timeout=5) as r:
                    assert json.loads(r.read())["paused"] is False
                assert not pipeline.is_paused()
                req = urllib.request.Request(base + "/api/set-target", data=b'{"target": 7}',
                                             method="POST")
                with urllib.request.urlopen(req, timeout=5) as r:
                    assert json.loads(r.read())["target"] == 7
                assert settings.load().daily_target == 7
            finally:
                srv.shutdown()
                srv.server_close()
        finally:
            if old is None:
                os.environ.pop("CLIPPER_ROOT", None)
            else:
                os.environ["CLIPPER_ROOT"] = old
    print("dashboard selftest OK")


if __name__ == "__main__":  # pragma: no cover
    import argparse

    ap = argparse.ArgumentParser(description="clippergod dashboard")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--open", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
    else:
        logs.setup_console()
        serve(a.port, a.open)
