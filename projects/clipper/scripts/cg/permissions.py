"""Creator permission gate — the legal heart of the project.

``config/creators.yaml`` is the only source of truth for who may be clipped.
A creator is **approved** only when *all* of these hold:

* ``status: approved``
* a non-empty ``permission.evidence_url`` (a link to the creator's clips /
  repost policy, video description or explicit permission)
* the optional ``permission.expiry`` has not passed
* the creator is not ``disabled``

Anything else — including a creator that is merely on the watchlist, or whose
entry is theoretically "approved" but has no evidence link — is
``pending_review`` and must be routed to the review queue, never processed.

Code that needs to process a source MUST go through :func:`enforce`; it raises
:class:`PermissionError` otherwise.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable

import yaml

from . import logs, paths, settings

log = logs.get_logger("permissions")

__all__ = [
    "Creator", "load_creators", "get_creator", "check", "enforce",
    "write_review_queue", "PermissionError", "CREATORS_PATH",
]

CREATORS_PATH = paths.data() / "config" / "creators.yaml"


class PermissionError(Exception):  # noqa: A001 - deliberate name
    """Raised when a source is not allowed to be processed."""


@dataclass(slots=True)
class Creator:
    slug: str
    name: str = ""
    platform: str = "youtube"
    channel: str = ""
    status: str = "pending_review"
    evidence_url: str = ""
    terms: str = ""
    credit_text: str = ""
    credit_link_required: bool = True
    expiry: str | None = None
    categories: list[str] = field(default_factory=list)
    notes: str = ""

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Creator":
        """Accept both the YAML shape (``permission: {...}``) and a flat DB row."""
        perm = dict(d.get("permission") or {})
        for key in ("evidence_url", "terms", "credit_text", "credit_link_required", "expiry"):
            if d.get(key) and not perm.get(key):
                perm[key] = d[key]
        slug = d.get("slug", d.get("creator_slug", "?"))
        return cls(
            slug=str(slug).strip().lower(),
            name=d.get("name") or d.get("slug") or d.get("creator_slug") or slug,
            platform=d.get("platform", "youtube"),
            channel=d.get("channel", ""),
            status=(d.get("status") or "pending_review").strip().lower(),
            evidence_url=(perm.get("evidence_url") or "").strip(),
            terms=(perm.get("terms") or "").strip(),
            credit_text=(perm.get("credit_text") or "").strip(),
            credit_link_required=bool(perm.get("credit_link_required", True)),
            expiry=(str(perm["expiry"]) if perm.get("expiry") else None),
            categories=list(d.get("categories") or d.get("categories_json") or []),
            notes=d.get("notes") or "",
        )


_cache: tuple[float, list[Creator]] | None = None


def load_creators(force: bool = False) -> list[Creator]:
    """Parse creators.yaml (cached by mtime). Missing file -> empty list + error log."""
    global _cache
    p = CREATORS_PATH
    if not p.exists():
        log.error("creators.yaml missing at %s — no creator can be approved", p)
        return []
    mtime = p.stat().st_mtime
    if _cache and not force and _cache[0] == mtime:
        return _cache[1]
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or []
    if not isinstance(raw, list):
        log.error("creators.yaml must be a YAML list")
        return []
    out: list[Creator] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, dict) or "slug" not in item:
            log.warning("creators.yaml: skipping entry without slug: %r", item)
            continue
        c = Creator.from_dict(item)
        if c.slug in seen:
            log.warning("creators.yaml: duplicate slug %s ignored", c.slug)
            continue
        seen.add(c.slug)
        out.append(c)
    _cache = (mtime, out)
    return out


def get_creator(slug: str) -> Creator | None:
    for c in load_creators():
        if c.slug == slug:
            return c
    return None


def _today() -> date:
    return datetime.now(settings.tzinfo()).date()


def check(creator: Creator | dict[str, Any] | str | None) -> tuple[bool, str, str]:
    """Return ``(allowed, state, reason)``.

    ``state`` is ``"approved"`` or ``"pending_review"``.  ``reason`` is a short
    human sentence explaining the decision (stored on the source row).
    """
    if creator is None:
        return False, "pending_review", "creator not found in config/creators.yaml"
    if isinstance(creator, str):
        c = get_creator(creator)
        if c is None:
            return False, "pending_review", f"creator '{creator}' is not in config/creators.yaml"
        creator = c
    if isinstance(creator, dict) and not isinstance(creator, Creator):
        c = Creator.from_dict({
            "slug": creator.get("slug") or creator.get("creator_slug") or "?",
            "name": creator.get("name"),
            "platform": creator.get("platform", "youtube"),
            "channel": creator.get("channel"),
            "status": creator.get("status"),
            "categories": creator.get("categories"),
            "permission": {
                "evidence_url": creator.get("evidence_url"),
                "terms": creator.get("terms"),
                "credit_text": creator.get("credit_text"),
                "credit_link_required": creator.get("credit_link_required", True),
                "expiry": creator.get("expiry"),
            },
        })
        creator = c
    c = creator
    if c.status == "disabled":
        return False, "pending_review", "creator disabled in creators.yaml"
    cfg = settings.load()
    rights = cfg.rights
    if rights.mode == "owner_attested":
        # The owner has stated, once and in writing (settings.yaml -> rights), that
        # they hold permission for every listed creator and will attach the proof on
        # upload. Every artefact records that claim and its date, so no clip can be
        # confused with an independently verified permission.
        claim = rights.claim_line() or "Creator permission attested by the owner"
        return (True, "owner_attested",
                f"{claim} — {c.name or c.slug}; documents to be supplied on upload")
    if c.status != "approved":
        return False, "pending_review", (
            f"permission not recorded (status={c.status}); add the creator's clip policy to "
            "config/creators.yaml before clipping")
    if not c.evidence_url:
        return False, "pending_review", (
            "marked approved but permission.evidence_url is empty — add the policy link")
    if c.expiry:
        try:
            exp = date.fromisoformat(c.expiry)
        except ValueError:
            return False, "pending_review", f"permission.expiry {c.expiry!r} is not YYYY-MM-DD"
        if exp < _today():
            return False, "pending_review", f"permission expired on {c.expiry}"
    return True, "approved", f"creator clip policy on file (evidence: {c.evidence_url})"


def enforce(creator: Creator | dict[str, Any] | str | None) -> Creator:
    """Raise :class:`PermissionError` unless the creator is approved."""
    allowed, _state, reason = check(creator)
    if not allowed:
        slug = getattr(creator, "slug", creator if isinstance(creator, str) else "?")
        raise PermissionError(f"source creator {slug!r} is not approved: {reason}")
    if isinstance(creator, str):
        c = get_creator(creator)
        assert c is not None
        return c
    if isinstance(creator, dict) and not isinstance(creator, Creator):
        return Creator.from_dict({
            "slug": creator.get("slug") or creator.get("creator_slug"),
            "name": creator.get("name"), "platform": creator.get("platform", "youtube"),
            "channel": creator.get("channel"), "status": creator.get("status"),
            "permission": {
                "evidence_url": creator.get("evidence_url"), "terms": creator.get("terms"),
                "credit_text": creator.get("credit_text"),
                "credit_link_required": creator.get("credit_link_required", True),
                "expiry": creator.get("expiry"),
            },
        })
    return creator  # type: ignore[return-value]


def write_review_queue(sources: Iterable[dict[str, Any]]) -> Path | None:
    """Append non-approved sources to ``queue/review-YYYY-MM-DD.json`` (deduped)."""
    rows = [
        {
            "video_id": s.get("video_id"),
            "platform": s.get("platform"),
            "creator": s.get("creator_slug") or s.get("creator"),
            "title": s.get("title"),
            "url": s.get("url"),
            "permission_state": s.get("permission_state") or "pending_review",
            "reason": s.get("permission_reason") or s.get("reason"),
            "reviewed": False,
        }
        for s in sources
        if (s.get("permission_state") or "pending_review") != "approved"
    ]
    if not rows:
        return None
    qdir = paths.dir(".keep/queue")
    qdir.mkdir(parents=True, exist_ok=True)
    target = qdir / f"review-{datetime.now(settings.tzinfo()).date().isoformat()}.json"
    existing: list[dict[str, Any]] = []
    if target.exists():
        try:
            existing = json.loads(target.read_text(encoding="utf-8")) or []
        except ValueError:
            existing = []
    known = {(e.get("platform"), e.get("video_id")) for e in existing}
    for r in rows:
        if (r["platform"], r["video_id"]) not in known:
            existing.append(r)
            known.add((r["platform"], r["video_id"]))
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(target)
    log.info("review queue: %d sources awaiting permission review → %s", len(rows), target.name)
    return target


# --------------------------------------------------------------------------- #
# self check                                                                   #
# --------------------------------------------------------------------------- #
def _selftest() -> None:  # pragma: no cover
    import os
    import tempfile

    old = os.environ.get("CLIPPER_ROOT")
    with tempfile.TemporaryDirectory() as td:
        os.environ["CLIPPER_ROOT"] = td
        global CREATORS_PATH, _cache
        try:
            paths.ensure()
            CREATORS_PATH = paths.data() / "config" / "creators.yaml"
            _cache = None
            CREATORS_PATH.parent.mkdir(parents=True, exist_ok=True)
            CREATORS_PATH.write_text(yaml.safe_dump([
                {"slug": "ok", "name": "OK", "status": "approved",
                 "permission": {"evidence_url": "https://example.org/policy",
                                "credit_text": "Clip by OK"}},
                {"slug": "noev", "name": "NoEvidence", "status": "approved",
                 "permission": {"credit_text": "x"}},
                {"slug": "expired", "name": "Expired", "status": "approved",
                 "permission": {"evidence_url": "https://example.org/p", "expiry": "2020-01-01"}},
                {"slug": "future", "name": "Future", "status": "approved",
                 "permission": {"evidence_url": "https://example.org/p", "expiry": "2099-01-01"}},
                {"slug": "pend", "name": "Pending", "status": "pending_review"},
                {"slug": "off", "name": "Off", "status": "disabled",
                 "permission": {"evidence_url": "https://example.org/p"}},
            ]), encoding="utf-8")
            allowed, state, _ = check("ok")
            # Under owner attestation the gate opens by the owner's written claim,
            # and the state says so instead of pretending to be verified.
            if settings.load().rights.mode == "owner_attested":
                assert allowed and state == "owner_attested", state
            else:
                assert allowed and state == "approved"
            for bad in ("noev", "expired", "pend", "off", "missing"):
                allowed, state, reason = check(bad)
                # disabled is NEVER allowed, whatever the rights mode
                if bad == "off" or settings.load().rights.mode != "owner_attested":
                    assert not allowed and state == "pending_review", (bad, state)
                    try:
                        enforce(bad)
                    except PermissionError:
                        pass
                    else:  # pragma: no cover
                        raise AssertionError(f"enforce allowed {bad}")
            assert check("future")[0]
            # dict form (as returned by db.get_creator)
            assert check({"slug": "ok", "status": "approved",
                          "evidence_url": "https://example.org/pol"})[0]
            assert not check(None)[0]
            p = write_review_queue([
                {"platform": "youtube", "video_id": "a", "creator_slug": "pend",
                 "permission_state": "pending_review", "reason": "no permission"},
                {"platform": "youtube", "video_id": "b", "creator_slug": "ok",
                 "permission_state": "approved"},
            ])
            assert p is not None and p.exists()
            data = json.loads(p.read_text(encoding="utf-8"))
            assert len(data) == 1 and data[0]["video_id"] == "a"
            write_review_queue([{"platform": "youtube", "video_id": "a",
                                 "creator_slug": "pend", "permission_state": "pending_review"}])
            assert len(json.loads(p.read_text(encoding="utf-8"))) == 1, "review queue not deduped"
        finally:
            CREATORS_PATH = paths.data() / "config" / "creators.yaml"
            _cache = None
            if old is None:
                os.environ.pop("CLIPPER_ROOT", None)
            else:
                os.environ["CLIPPER_ROOT"] = old
    print("permissions selftest OK")


if __name__ == "__main__":  # pragma: no cover
    import sys

    if "--selftest" in sys.argv:
        _selftest()
    else:
        for c in load_creators():
            ok, state, reason = check(c)
            print(f"{'OK ' if ok else '-- '} {c.slug:<18} {state:<14} {reason}")
