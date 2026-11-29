"""Creator permission gate: who may be clipped, and by which mechanism."""
from __future__ import annotations

import pytest
import yaml

from cg import paths, permissions, settings


def write_creators(items: list[dict]) -> None:
    """Write synthetic entries to the temp root's creators.yaml (no real creators)."""
    p = paths.dir("config") / "creators.yaml"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(items, sort_keys=False), encoding="utf-8")
    permissions._cache = None


def _creator(**kw) -> dict:
    base = {"slug": "demo", "name": "Demo", "platform": "youtube", "status": "approved",
            "permission": {"evidence_url": "https://example.org/policy",
                           "terms": "repost with credit",
                           "credit_text": "Video by Demo"}}
    base.update(kw)
    return base


@pytest.fixture
def rights_mode(tmp_root):
    """Set ``rights.mode`` (and rewrite settings.yaml) for one test."""
    def _set(mode: str):
        settings.load()
        # write to the fixture's config, never the owner's real settings.yaml
        settings.set_values({"rights.mode": mode},
                            path=paths.dir("config") / "settings.yaml")
        settings.reload()
    _set("evidence_none")
    return _set


# --------------------------------------------------------------------------- #
# evidence_none: a public policy URL is mandatory
# --------------------------------------------------------------------------- #
def test_approved_with_evidence_url(rights_mode, tmp_root):
    write_creators([_creator()])
    allowed, state, reason = permissions.check(permissions.get_creator("demo"))
    assert allowed is True
    assert state == "approved"
    assert "example.org/policy" in reason


def test_pending_review_status_is_blocked(rights_mode, tmp_root):
    write_creators([_creator(status="pending_review")])
    allowed, state, _ = permissions.check("demo")
    assert allowed is False and state == "pending_review"


def test_approved_but_missing_evidence_is_blocked(rights_mode, tmp_root):
    write_creators([_creator(permission={"terms": "ok", "credit_text": "x"})])
    allowed, state, reason = permissions.check("demo")
    assert allowed is False and state == "pending_review"
    assert "evidence_url" in reason


def test_expired_permission_is_blocked(rights_mode, tmp_root):
    write_creators([_creator(permission={"evidence_url": "https://example.org/p",
                                         "expiry": "2020-01-01"})])
    allowed, state, reason = permissions.check("demo")
    assert allowed is False and state == "pending_review"
    assert "expired" in reason


def test_future_expiry_still_allowed(rights_mode, tmp_root):
    write_creators([_creator(permission={"evidence_url": "https://example.org/p",
                                         "expiry": "2099-01-01"})])
    assert permissions.check("demo")[0] is True


def test_invalid_expiry_is_blocked_not_crashed(rights_mode, tmp_root):
    write_creators([_creator(permission={"evidence_url": "https://example.org/p",
                                         "expiry": "next tuesday"})])
    allowed, state, reason = permissions.check("demo")
    assert allowed is False and "YYYY-MM-DD" in reason


def test_disabled_creator_is_blocked_even_with_evidence(rights_mode, tmp_root):
    write_creators([_creator(status="disabled")])
    allowed, state, reason = permissions.check("demo")
    assert allowed is False and state == "pending_review"
    assert "disabled" in reason


def test_unknown_creator_is_blocked(rights_mode, tmp_root):
    write_creators([_creator()])
    allowed, state, _ = permissions.check("not_in_the_file")
    assert allowed is False and state == "pending_review"
    assert permissions.check(None)[0] is False


def test_enforce_raises_for_blocked_creators(rights_mode, tmp_root):
    write_creators([_creator(status="disabled"), _creator(slug="pend", status="pending_review")])
    for slug in ("demo", "pend", "ghost"):
        with pytest.raises(permissions.PermissionError):
            permissions.enforce(slug)
    write_creators([_creator()])
    assert permissions.enforce("demo").slug == "demo"


# --------------------------------------------------------------------------- #
# owner_attested: the owner's written claim replaces the public URL
# --------------------------------------------------------------------------- #
def test_owner_attested_allows_approved_without_any_url(rights_mode, tmp_root):
    rights_mode("owner_attested")
    assert settings.load().rights.mode == "owner_attested"
    write_creators([_creator(permission={"terms": "NDA on file", "credit_text": "by Demo"})])
    creator = permissions.get_creator("demo")
    assert creator.evidence_url == ""           # genuinely no public URL
    allowed, state, reason = permissions.check(creator)
    assert allowed is True
    assert state == "owner_attested"            # the state names the mechanism
    assert "attested by" in reason


def test_owner_attested_still_blocks_disabled(rights_mode, tmp_root):
    rights_mode("owner_attested")
    write_creators([_creator(status="disabled")])
    allowed, state, reason = permissions.check(permissions.get_creator("demo"))
    assert allowed is False and state == "pending_review"
    assert "disabled" in reason


def test_owner_attested_also_admits_non_approved_statuses(rights_mode, tmp_root):
    """Pins a surprising real behaviour rather than blessing it.

    permissions.check() returns early under owner_attested, so ``pending_review``
    is admitted too; only ``disabled`` is a hard stop. The checklist labels these
    ``owner_attested_implicit`` so they stay visible instead of silently shipping.
    """
    rights_mode("owner_attested")
    write_creators([_creator(status="pending_review")])
    allowed, state, _ = permissions.check(permissions.get_creator("demo"))
    # Every status except "disabled" is allowed while the owner attests; the
    # checklist reports these separately (owner_attested_implicit) for that reason.
    assert allowed is True and state == "owner_attested"


# --------------------------------------------------------------------------- #
# Creator.from_dict accepts the flat, db-row shape
# --------------------------------------------------------------------------- #
def test_from_dict_keeps_flat_db_row_fields():
    row = {                                   # exactly the shape db.get_creator returns
        "slug": "Streamer",
        "name": "Streamer",
        "platform": "youtube",
        "status": "approved",
        "terms": "clipping allowed with credit",
        "evidence_url": "https://example.org/policy",
        "credit_text": "Video by Streamer",
        "credit_link_required": 1,
        "expiry": None,
        "categories_json": '["gaming"]',
        "updated_at": "2026-10-24T00:00:00+00:00",
    }
    c = permissions.Creator.from_dict(row)
    assert c.terms == "clipping allowed with credit"
    assert c.evidence_url == "https://example.org/policy"
    assert c.credit_text == "Video by Streamer"
    assert c.slug == "streamer"               # normalised to lowercase
    assert c.status == "approved"


def test_from_dict_keeps_nested_yaml_permission_fields():
    c = permissions.Creator.from_dict(
        _creator(slug="nested", permission={"evidence_url": "https://e.org/p",
                                            "terms": "nested terms",
                                            "credit_text": "video by nested"}))
    assert (c.terms, c.evidence_url, c.credit_text) == (
        "nested terms", "https://e.org/p", "video by nested")


def test_from_dict_flat_dict_is_enforceable(rights_mode, tmp_root):
    """A flat dict goes through check()/enforce() without losing its evidence URL."""
    rights_mode("evidence_none")
    row = {"slug": "flat", "status": "approved",
           "evidence_url": "https://example.org/policy", "terms": "t", "credit_text": "c"}
    allowed, state, _ = permissions.check(row)
    assert allowed is True and state == "approved"
    assert permissions.enforce(row).evidence_url == "https://example.org/policy"
