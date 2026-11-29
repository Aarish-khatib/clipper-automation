"""SQLite persistence + durable job queue for the clipper pipeline.

One file: ``projects/clipper/database/clipper.db`` (WAL mode, foreign keys on).
Schema is documented in ``PROJECT-SPEC.md`` §5.  Every state change is a small
transaction; jobs are claimed with ``BEGIN IMMEDIATE`` so two processes (the
scheduler and a manual CLI run) can never work on the same job.

Typical use::

    from cg import db
    db.init_db()
    sid = db.add_source(platform="youtube", video_id="abc", creator_slug="mrbeast", ...)
    jid = db.add_job("download", source_id=sid)
    job = db.claim_job("worker-1")      # None when no work
    ...
    db.finish_job(job["id"])
"""
from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

from . import logs, paths

log = logs.get_logger("db")

__all__ = [
    "connect", "init_db", "now_iso", "utc_today",
    # creators
    "upsert_creator", "get_creator", "list_creators",
    # sources
    "find_source", "add_source", "update_source", "get_source", "list_sources", "count_sources",
    # moments
    "add_moment", "list_moments", "mark_moment_used",
    # clips
    "next_clip_id", "add_clip", "update_clip", "get_clip", "list_clips", "clip_exists",
    # files
    "add_file", "list_files", "files_for_clip",
    # jobs
    "add_job", "claim_job", "finish_job", "fail_job", "retry_job",
    "recover_stale_jobs", "list_jobs", "job_counts",
    # misc
    "get_kv", "set_kv", "bump_quota", "run_log_add", "stats",
    "succeeded_since",
]

SCHEMA = """
CREATE TABLE IF NOT EXISTS creators (
    slug TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    platform TEXT NOT NULL,
    channel TEXT,
    status TEXT NOT NULL DEFAULT 'pending_review',
    evidence_url TEXT,
    terms TEXT,
    credit_text TEXT,
    credit_link_required INTEGER NOT NULL DEFAULT 1,
    expiry TEXT,
    categories_json TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sources (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    platform TEXT NOT NULL,
    video_id TEXT NOT NULL,
    creator_slug TEXT NOT NULL REFERENCES creators(slug),
    title TEXT,
    url TEXT,
    published_at TEXT,
    duration_s REAL,
    view_count INTEGER,
    like_count INTEGER,
    comment_count INTEGER,
    score REAL,
    score_json TEXT,
    permission_state TEXT NOT NULL DEFAULT 'pending_review',
    permission_reason TEXT,
    status TEXT NOT NULL DEFAULT 'new',
    local_dir TEXT,
    is_live INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    discovered_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (platform, video_id)
);
CREATE INDEX IF NOT EXISTS idx_sources_status ON sources(status);
CREATE INDEX IF NOT EXISTS idx_sources_creator ON sources(creator_slug);

CREATE TABLE IF NOT EXISTS moments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id INTEGER NOT NULL REFERENCES sources(id),
    start_s REAL NOT NULL,
    end_s REAL NOT NULL,
    score REAL,
    score_json TEXT,
    hook_json TEXT,
    transcript_text TEXT,
    status TEXT NOT NULL DEFAULT 'candidate',
    used_clip_id TEXT,
    created_at TEXT NOT NULL,
    UNIQUE (source_id, start_s, end_s)
);
CREATE INDEX IF NOT EXISTS idx_moments_source ON moments(source_id);

CREATE TABLE IF NOT EXISTS clips (
    clip_id TEXT PRIMARY KEY,
    source_id INTEGER REFERENCES sources(id),
    start_s REAL,
    end_s REAL,
    category TEXT,
    topic_slug TEXT,
    description TEXT,
    why_interesting TEXT,
    yt_title TEXT,
    yt_description TEXT,
    yt_hashtags TEXT,
    insta_caption TEXT,
    insta_hashtags TEXT,
    phash TEXT,
    transcript_phash TEXT,
    duration_s REAL,
    status TEXT NOT NULL DEFAULT 'rendered',
    video_kind TEXT,
    permission_status TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_clips_status ON clips(status);
CREATE INDEX IF NOT EXISTS idx_clips_created ON clips(created_at);

CREATE TABLE IF NOT EXISTS files (
    clip_id TEXT NOT NULL REFERENCES clips(clip_id),
    platform TEXT NOT NULL,
    kind TEXT NOT NULL,
    path TEXT NOT NULL,
    bytes INTEGER,
    sha256 TEXT,
    PRIMARY KEY (clip_id, platform, kind)
);

CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    source_id INTEGER,
    clip_id TEXT,
    status TEXT NOT NULL DEFAULT 'queued',
    attempts INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL DEFAULT 3,
    last_error TEXT,
    heartbeat_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (kind, source_id, clip_id)
);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);

CREATE TABLE IF NOT EXISTS run_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_date TEXT NOT NULL,
    stage TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    ok INTEGER,
    detail TEXT
);

CREATE TABLE IF NOT EXISTS kv (
    key TEXT PRIMARY KEY,
    value TEXT
);

CREATE TABLE IF NOT EXISTS quota_usage (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    day TEXT NOT NULL,
    name TEXT NOT NULL,
    count INTEGER NOT NULL DEFAULT 0,
    UNIQUE (day, name)
);
"""


# --------------------------------------------------------------------------- #
# connection helpers                                                           #
# --------------------------------------------------------------------------- #
def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def utc_today() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def _connect_raw(p: Path | None = None) -> sqlite3.Connection:
    p = p or paths.db_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p), timeout=30, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=30000")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


@contextmanager
def connect(path: Path | None = None) -> Iterator[sqlite3.Connection]:
    """Context-managed connection (auto-commit on success, rollback on error)."""
    conn = _connect_raw(path)
    try:
        conn.execute("BEGIN")
        yield conn
        conn.execute("COMMIT")
    except BaseException:
        try:
            conn.execute("ROLLBACK")
        except sqlite3.Error:
            pass
        raise
    finally:
        conn.close()


def init_db(path: Path | None = None) -> Path:
    p = path or paths.db_path()
    conn = _connect_raw(p)
    try:
        conn.executescript(SCHEMA)
    finally:
        conn.close()
    return p


def _row(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return dict(row) if row is not None else None


def _j(value: Any) -> Any:
    """Decode JSON columns defensively."""
    if value is None or not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except (ValueError, TypeError):
        return value


# --------------------------------------------------------------------------- #
# creators                                                                     #
# --------------------------------------------------------------------------- #
def upsert_creator(slug: str, **fields: Any) -> None:
    cols = {k: v for k, v in fields.items() if v is not None}
    cols["updated_at"] = now_iso()
    if "categories" in cols:
        cols["categories_json"] = json.dumps(cols.pop("categories"))
    with connect() as c:
        exists = c.execute("SELECT 1 FROM creators WHERE slug=?", (slug,)).fetchone()
        if exists:
            sets = ", ".join(f"{k}=?" for k in cols)
            c.execute(f"UPDATE creators SET {sets} WHERE slug=?", (*cols.values(), slug))
        else:
            cols["slug"] = slug
            cols.setdefault("name", slug)
            cols.setdefault("platform", "youtube")
            keys = ", ".join(cols)
            qs = ", ".join("?" for _ in cols)
            c.execute(f"INSERT INTO creators ({keys}) VALUES ({qs})", tuple(cols.values()))


def get_creator(slug: str) -> dict[str, Any] | None:
    with connect() as c:
        return _row(c.execute("SELECT * FROM creators WHERE slug=?", (slug,)).fetchone())


def list_creators() -> list[dict[str, Any]]:
    with connect() as c:
        return [dict(r) for r in c.execute("SELECT * FROM creators ORDER BY slug")]


# --------------------------------------------------------------------------- #
# sources                                                                      #
# --------------------------------------------------------------------------- #
def find_source(platform: str, video_id: str) -> dict[str, Any] | None:
    with connect() as c:
        r = c.execute("SELECT * FROM sources WHERE platform=? AND video_id=?",
                      (platform, video_id)).fetchone()
    return _decode_source(_row(r))


def _decode_source(d: dict[str, Any] | None) -> dict[str, Any] | None:
    if d:
        d["score_json"] = _j(d.get("score_json"))
    return d


def get_source(source_id: int | str) -> dict[str, Any] | None:
    with connect() as c:
        r = c.execute("SELECT * FROM sources WHERE id=?", (source_id,)).fetchone()
    return _decode_source(_row(r))


def add_source(
    *,
    platform: str,
    video_id: str,
    creator_slug: str,
    title: str | None = None,
    url: str | None = None,
    published_at: str | None = None,
    duration_s: float | None = None,
    view_count: int | None = None,
    like_count: int | None = None,
    comment_count: int | None = None,
    score: float | None = None,
    score_components: dict[str, Any] | None = None,
    permission_state: str = "pending_review",
    permission_reason: str | None = None,
    status: str = "new",
    is_live: bool = False,
) -> int:
    """Insert a discovered source; returns its id (existing id if already known)."""
    ts = now_iso()
    with connect() as c:
        cur = c.execute(
            """INSERT INTO sources (platform, video_id, creator_slug, title, url, published_at,
                duration_s, view_count, like_count, comment_count, score, score_json,
                permission_state, permission_reason, status, is_live, discovered_at, updated_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(platform, video_id) DO NOTHING""",
            (platform, video_id, creator_slug, title, url, published_at, duration_s,
             view_count, like_count, comment_count, score,
             json.dumps(score_components) if score_components is not None else None,
             permission_state, permission_reason, status, 1 if is_live else 0, ts, ts),
        )
        if cur.lastrowid:
            return int(cur.lastrowid)
        r = c.execute("SELECT id FROM sources WHERE platform=? AND video_id=?",
                      (platform, video_id)).fetchone()
        return int(r["id"])


def update_source(source_id: int | str, **fields: Any) -> None:
    if "score_components" in fields:
        fields["score_json"] = json.dumps(fields.pop("score_components"))
    if not fields:
        return
    fields["updated_at"] = now_iso()
    sets = ", ".join(f"{k}=?" for k in fields)
    with connect() as c:
        c.execute(f"UPDATE sources SET {sets} WHERE id=?", (*fields.values(), source_id))


def list_sources(status: str | Sequence[str] | None = None,
                 limit: int | None = None) -> list[dict[str, Any]]:
    q = "SELECT * FROM sources"
    args: list[Any] = []
    if status:
        if isinstance(status, str):
            q += " WHERE status=?"
            args.append(status)
        else:
            q += f" WHERE status IN ({','.join('?' for _ in status)})"
            args.extend(status)
    q += " ORDER BY COALESCE(score, 0) DESC, id ASC"
    if limit:
        q += " LIMIT ?"
        args.append(limit)
    with connect() as c:
        return [_decode_source(dict(r)) for r in c.execute(q, args)]


def count_sources(status: str) -> int:
    with connect() as c:
        return int(c.execute("SELECT COUNT(*) FROM sources WHERE status=?", (status,)).fetchone()[0])


# --------------------------------------------------------------------------- #
# moments                                                                      #
# --------------------------------------------------------------------------- #
def add_moment(source_id: int, start_s: float, end_s: float, *, score: float | None = None,
               score_components: dict[str, Any] | None = None,
               hook: dict[str, Any] | None = None, transcript_text: str | None = None,
               status: str = "candidate") -> int:
    with connect() as c:
        cur = c.execute(
            """INSERT INTO moments (source_id, start_s, end_s, score, score_json, hook_json,
                   transcript_text, status, created_at)
               VALUES (?,?,?,?,?,?,?,?,?)
               ON CONFLICT(source_id, start_s, end_s) DO UPDATE SET
                   score=excluded.score, score_json=excluded.score_json""",
            (source_id, round(float(start_s), 3), round(float(end_s), 3), score,
             json.dumps(score_components) if score_components else None,
             json.dumps(hook) if hook else None, transcript_text, status, now_iso()),
        )
        if cur.lastrowid:
            return int(cur.lastrowid)
        r = c.execute("SELECT id FROM moments WHERE source_id=? AND start_s=? AND end_s=?",
                      (source_id, round(float(start_s), 3), round(float(end_s), 3))).fetchone()
        return int(r["id"])


def list_moments(source_id: int, status: str | None = None) -> list[dict[str, Any]]:
    q = "SELECT * FROM moments WHERE source_id=?"
    args: list[Any] = [source_id]
    if status:
        q += " AND status=?"
        args.append(status)
    q += " ORDER BY COALESCE(score, 0) DESC, start_s"
    with connect() as c:
        out = [dict(r) for r in c.execute(q, args)]
    for m in out:
        m["score_json"] = _j(m.get("score_json"))
        m["hook_json"] = _j(m.get("hook_json"))
    return out


def mark_moment_used(moment_id: int, clip_id: str) -> None:
    with connect() as c:
        c.execute("UPDATE moments SET status='used', used_clip_id=? WHERE id=?", (clip_id, moment_id))


# --------------------------------------------------------------------------- #
# clips                                                                        #
# --------------------------------------------------------------------------- #
def clip_exists(clip_id: str) -> bool:
    with connect() as c:
        return c.execute("SELECT 1 FROM clips WHERE clip_id=?", (clip_id,)).fetchone() is not None


def next_clip_id(creator_slug: str, topic_slug: str) -> str:
    """Next free ``<creator>_<topic>_<NNN>`` id (max existing suffix + 1)."""
    prefix = f"{creator_slug}_{topic_slug}_"
    with connect() as c:
        rows = c.execute("SELECT clip_id FROM clips WHERE clip_id LIKE ?", (prefix + "%",)).fetchall()
        n = 0
        for r in rows:
            tail = r["clip_id"][len(prefix):]
            if tail.isdigit():
                n = max(n, int(tail))
    return f"{prefix}{n + 1:03d}"


def add_clip(clip_id: str, **fields: Any) -> None:
    ts = now_iso()
    cols = {k: v for k, v in fields.items() if v is not None}
    cols["clip_id"] = clip_id
    cols.setdefault("created_at", ts)
    cols["updated_at"] = ts
    keys = ", ".join(cols)
    qs = ", ".join("?" for _ in cols)
    with connect() as c:
        c.execute(f"INSERT INTO clips ({keys}) VALUES ({qs})", tuple(cols.values()))


def update_clip(clip_id: str, **fields: Any) -> None:
    if not fields:
        return
    fields["updated_at"] = now_iso()
    sets = ", ".join(f"{k}=?" for k in fields)
    with connect() as c:
        c.execute(f"UPDATE clips SET {sets} WHERE clip_id=?", (*fields.values(), clip_id))


def get_clip(clip_id: str) -> dict[str, Any] | None:
    with connect() as c:
        return _row(c.execute("SELECT * FROM clips WHERE clip_id=?", (clip_id,)).fetchone())


def list_clips(status: str | None = None, since: str | None = None,
               limit: int | None = None) -> list[dict[str, Any]]:
    q = "SELECT * FROM clips WHERE 1=1"
    args: list[Any] = []
    if status:
        q += " AND status=?"
        args.append(status)
    if since:
        # ``created_at`` is written from a tz-aware ISO string (…+05:30 for IST)
        # while ``since`` may be local midnight in the same tz. Comparing the raw
        # strings is a naive lexical compare that silently shifts the day boundary
        # (IST 00:00 == 18:30Z the previous day), so compare parsed instants.
        q += " AND julianday(created_at) >= julianday(?)"
        args.append(since)
    q += " ORDER BY created_at DESC"
    if limit:
        q += " LIMIT ?"
        args.append(limit)
    with connect() as c:
        return [dict(r) for r in c.execute(q, args)]


# --------------------------------------------------------------------------- #
# files                                                                        #
# --------------------------------------------------------------------------- #
def add_file(clip_id: str, platform: str, kind: str, path: str, nbytes: int | None = None,
             sha256: str | None = None) -> None:
    with connect() as c:
        c.execute(
            """INSERT INTO files (clip_id, platform, kind, path, bytes, sha256)
               VALUES (?,?,?,?,?,?)
               ON CONFLICT(clip_id, platform, kind) DO UPDATE SET
                   path=excluded.path, bytes=excluded.bytes, sha256=excluded.sha256""",
            (clip_id, platform, kind, path, nbytes, sha256),
        )


def list_files(clip_id: str) -> list[dict[str, Any]]:
    with connect() as c:
        return [dict(r) for r in c.execute("SELECT * FROM files WHERE clip_id=?", (clip_id,))]


files_for_clip = list_files


# --------------------------------------------------------------------------- #
# jobs                                                                         #
# --------------------------------------------------------------------------- #
def add_job(kind: str, source_id: int | None = None, clip_id: str | None = None,
            max_attempts: int | None = None) -> int:
    """Idempotent: returns the existing job id when (kind, source, clip) is known."""
    ts = now_iso()
    with connect() as c:
        r = c.execute(
            """SELECT id FROM jobs WHERE kind=? AND COALESCE(source_id,-1)=COALESCE(?,-1)
                   AND COALESCE(clip_id,'')=COALESCE(?,'')""",
            (kind, source_id, clip_id),
        ).fetchone()
        if r is not None:
            return int(r["id"])
        cur = c.execute(
            """INSERT INTO jobs (kind, source_id, clip_id, status, attempts, max_attempts,
                   created_at, updated_at)
               VALUES (?,?,?, 'queued', 0, ?, ?, ?)""",
            (kind, source_id, clip_id, max_attempts or 3, ts, ts),
        )
        return int(cur.lastrowid)


def claim_job(worker: str = "worker", kinds: Sequence[str] | None = None) -> dict[str, Any] | None:
    """Atomically claim the oldest queued job; returns the job row or None."""
    ts = now_iso()
    conn = _connect_raw()
    try:
        conn.execute("BEGIN IMMEDIATE")
        q = "SELECT id FROM jobs WHERE status='queued'"
        args: list[Any] = []
        if kinds:
            q += f" AND kind IN ({','.join('?' for _ in kinds)})"
            args.extend(kinds)
        q += " ORDER BY id LIMIT 1"
        r = conn.execute(q, args).fetchone()
        if r is None:
            conn.execute("COMMIT")
            return None
        conn.execute(
            "UPDATE jobs SET status='running', attempts=attempts+1, heartbeat_at=?, "
            "updated_at=?, last_error=NULL WHERE id=?",
            (ts, ts, r["id"]),
        )
        conn.execute("COMMIT")
        job = conn.execute("SELECT * FROM jobs WHERE id=?", (r["id"],)).fetchone()
        log.info("worker %s claimed job %s (%s)", worker, job["id"], job["kind"])
        return dict(job)
    except BaseException:
        try:
            conn.execute("ROLLBACK")
        except sqlite3.Error:
            pass
        raise
    finally:
        conn.close()


def finish_job(job_id: int) -> None:
    with connect() as c:
        c.execute("UPDATE jobs SET status='done', updated_at=?, heartbeat_at=NULL WHERE id=?",
                  (now_iso(), job_id))


def fail_job(job_id: int, error: str, retry: bool = True) -> str:
    """Mark failed; re-queue when attempts remain. Returns the resulting status."""
    err = (error or "")[-2000:]
    with connect() as c:
        r = c.execute("SELECT attempts, max_attempts, status FROM jobs WHERE id=?", (job_id,)).fetchone()
        if r is None:
            return "missing"
        can_retry = retry and r["attempts"] < r["max_attempts"] and r["status"] != "cancelled"
        status = "queued" if can_retry else "failed"
        c.execute("UPDATE jobs SET status=?, last_error=?, updated_at=?, heartbeat_at=NULL WHERE id=?",
                  (status, err, now_iso(), job_id))
    return status


def retry_job(job_id: int) -> None:
    with connect() as c:
        c.execute("UPDATE jobs SET status='queued', attempts=0, last_error=NULL, updated_at=? "
                  "WHERE id=?", (now_iso(), job_id))


def recover_stale_jobs(stale_minutes: int = 90) -> int:
    """Re-queue jobs whose worker died (running & heartbeat older than N minutes)."""
    cutoff = (datetime.now(timezone.utc) - timedelta(minutes=stale_minutes)).replace(
        microsecond=0).isoformat()
    n = 0
    with connect() as c:
        rows = c.execute(
            "SELECT id, attempts, max_attempts FROM jobs WHERE status='running' AND "
            "COALESCE(heartbeat_at, updated_at) < ?", (cutoff,)).fetchall()
        for r in rows:
            status = "queued" if r["attempts"] < r["max_attempts"] else "failed"
            c.execute("UPDATE jobs SET status=?, last_error=COALESCE(last_error,'recovered after "
                      "stale heartbeat'), updated_at=? WHERE id=?", (status, now_iso(), r["id"]))
            n += 1
    if n:
        log.warning("recovered %d stale job(s)", n)
    return n


def list_jobs(status: str | Sequence[str] | None = None, limit: int = 100) -> list[dict[str, Any]]:
    q = "SELECT * FROM jobs"
    args: list[Any] = []
    if status:
        if isinstance(status, str):
            q += " WHERE status=?"
            args.append(status)
        else:
            q += f" WHERE status IN ({','.join('?' for _ in status)})"
            args.extend(status)
    q += " ORDER BY id DESC LIMIT ?"
    args.append(limit)
    with connect() as c:
        return [dict(r) for r in c.execute(q, args)]


def job_counts() -> dict[str, int]:
    with connect() as c:
        rows = c.execute("SELECT status, COUNT(*) n FROM jobs GROUP BY status").fetchall()
    return {r["status"]: int(r["n"]) for r in rows}


# --------------------------------------------------------------------------- #
# kv / quota / run log / stats                                                 #
# --------------------------------------------------------------------------- #
def get_kv(key: str, default: str | None = None) -> str | None:
    with connect() as c:
        r = c.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
    return r["value"] if r else default


def set_kv(key: str, value: str | int | bool | None) -> None:
    val = None if value is None else (str(int(value)) if isinstance(value, bool) else str(value))
    with connect() as c:
        c.execute("INSERT INTO kv (key, value) VALUES (?,?) "
                  "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, val))


def bump_quota(day: str, name: str, inc: int = 1) -> int:
    with connect() as c:
        c.execute("INSERT INTO quota_usage (day, name, count) VALUES (?,?,?) "
                  "ON CONFLICT(day, name) DO UPDATE SET count=count+excluded.count",
                  (day, name, inc))
        r = c.execute("SELECT count FROM quota_usage WHERE day=? AND name=?", (day, name)).fetchone()
        return int(r["count"])


def run_log_add(stage: str, *, started_at: str | None = None, finished_at: str | None = None,
                ok: bool | None = None, detail: str | None = None,
                run_date: str | None = None) -> int:
    with connect() as c:
        cur = c.execute(
            "INSERT INTO run_log (run_date, stage, started_at, finished_at, ok, detail) "
            "VALUES (?,?,?,?,?,?)",
            (run_date or utc_today(), stage, started_at or now_iso(), finished_at,
             None if ok is None else int(ok), detail))
        return int(cur.lastrowid)


def succeeded_since(iso_ts: str, kind: str | None = None) -> int:
    q = "SELECT COUNT(*) FROM jobs WHERE status='done' AND updated_at >= ?"
    args: list[Any] = [iso_ts]
    if kind:
        q += " AND kind=?"
        args.append(kind)
    with connect() as c:
        return int(c.execute(q, args).fetchone()[0])


def _count_today() -> int:
    """Clips created since local midnight in the configured timezone."""
    from . import settings  # local import: settings imports db-free helpers only

    midnight = datetime.now(settings.tzinfo()).replace(
        hour=0, minute=0, second=0, microsecond=0)
    with connect() as c:
        return int(c.execute(
            "SELECT COUNT(*) FROM clips WHERE julianday(created_at) >= julianday(?)",
            (midnight.isoformat(),)).fetchone()[0])


def stats() -> dict[str, Any]:
    with connect() as c:
        one = lambda sql, *a: int(c.execute(sql, a).fetchone()[0])  # noqa: E731
        out = {
            "creators_total": one("SELECT COUNT(*) FROM creators"),
            "sources_total": one("SELECT COUNT(*) FROM sources"),
            "sources_pending_review": one(
                "SELECT COUNT(*) FROM sources WHERE permission_state!='approved'"),
            "sources_new": one("SELECT COUNT(*) FROM sources WHERE status='new'"),
            "sources_downloaded": one("SELECT COUNT(*) FROM sources WHERE status='downloaded'"),
            "sources_analyzed": one("SELECT COUNT(*) FROM sources WHERE status='analyzed'"),
            "sources_failed": one("SELECT COUNT(*) FROM sources WHERE status='failed'"),
            "moments": one("SELECT COUNT(*) FROM moments"),
            "moments_used": one("SELECT COUNT(*) FROM moments WHERE status='used'"),
            "clips_total": one("SELECT COUNT(*) FROM clips"),
            # date('now') is UTC; the owner's day boundary is the configured tz, so
            # this call site must go through list_clips' instant comparison instead.
            "clips_today": _count_today(),
            # julianday() parses the tz offset; a bare string compare against
            # datetime('now','-7 days') ignores it and misplaces the boundary.
            "clips_week": one(
                "SELECT COUNT(*) FROM clips WHERE julianday(created_at) "
                ">= julianday('now','-7 days')"),
            "jobs_queued": one("SELECT COUNT(*) FROM jobs WHERE status='queued'"),
            "jobs_running": one("SELECT COUNT(*) FROM jobs WHERE status='running'"),
            "jobs_failed": one("SELECT COUNT(*) FROM jobs WHERE status='failed'"),
            "jobs_done": one("SELECT COUNT(*) FROM jobs WHERE status='done'"),
        }
        rows = c.execute("SELECT status, COUNT(*) n FROM sources GROUP BY status").fetchall()
        out["sources_by_status"] = {r["status"]: int(r["n"]) for r in rows}
    return out


# --------------------------------------------------------------------------- #
# self check                                                                   #
# --------------------------------------------------------------------------- #
def _selftest() -> None:  # pragma: no cover
    import os
    import tempfile

    old = os.environ.get("CLIPPER_ROOT")
    with tempfile.TemporaryDirectory() as td:
        os.environ["CLIPPER_ROOT"] = td
        try:
            paths.ensure()
            init_db()
            upsert_creator("demo", name="Demo", platform="youtube", status="approved",
                           evidence_url="https://example.org/terms")
            assert get_creator("demo")["status"] == "approved"
            sid = add_source(platform="youtube", video_id="v1", creator_slug="demo", title="T")
            assert add_source(platform="youtube", video_id="v1", creator_slug="demo") == sid, \
                "duplicate source inserted"
            assert find_source("youtube", "v1")["id"] == sid
            update_source(sid, status="downloaded")
            assert get_source(sid)["status"] == "downloaded"

            j = add_job("download", source_id=sid)
            assert add_job("download", source_id=sid) == j, "add_job not idempotent"
            claimed = claim_job("t")
            assert claimed and claimed["id"] == j and claimed["attempts"] == 1
            assert claim_job("t") is None, "double claim"
            # stale recovery: force heartbeat into the past
            with connect() as c:
                c.execute("UPDATE jobs SET heartbeat_at='2000-01-01T00:00:00+00:00' WHERE id=?", (j,))
            assert recover_stale_jobs(1) == 1
            with connect() as c:
                assert c.execute("SELECT status FROM jobs WHERE id=?", (j,)).fetchone()[0] == "queued"
            claimed = claim_job("t")
            assert claimed and claimed["id"] == j and claimed["attempts"] == 2
            finish_job(j)
            assert job_counts().get("done") == 1

            cid1 = next_clip_id("demo", "funny_moment")
            assert cid1 == "demo_funny_moment_001"
            add_clip(cid1, source_id=sid, start_s=1.0, end_s=30.0, category="funny")
            assert next_clip_id("demo", "funny_moment") == "demo_funny_moment_002"
            add_file(cid1, "youtube", "video", "x.mp4", 10, "abc")
            add_file(cid1, "youtube", "video", "x.mp4", 11, "abd")
            assert list_files(cid1)[0]["bytes"] == 11, "file upsert failed"
            mid = add_moment(sid, 1.0, 30.0, score=0.5)
            assert add_moment(sid, 1.0, 30.0, score=0.7) == mid
            mark_moment_used(mid, cid1)
            assert list_moments(sid, "used")[0]["score"] == 0.7

            set_kv("automation_paused", True)
            assert get_kv("automation_paused") == "1"
            assert bump_quota("2026-10-24", "discovery") == 1
            assert bump_quota("2026-10-24", "discovery") == 2
            s = stats()
            assert s["sources_total"] == 1 and s["clips_total"] == 1, s
            assert fail_job(add_job("render", clip_id=cid1), "boom") == "queued"
            assert fail_job(add_job("verify", clip_id=cid1), "boom", retry=False) == "failed"
        finally:
            if old is None:
                os.environ.pop("CLIPPER_ROOT", None)
            else:
                os.environ["CLIPPER_ROOT"] = old
    print("db selftest OK")


if __name__ == "__main__":  # pragma: no cover
    import sys

    if "--selftest" in sys.argv:
        _selftest()
    elif "--init" in sys.argv:
        print(init_db())
    else:
        print(json.dumps(stats(), indent=2))
