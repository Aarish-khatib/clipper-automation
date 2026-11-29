"""SQLite persistence and the durable job queue."""
from __future__ import annotations

import pytest

from cg import db


@pytest.fixture(autouse=True)
def _root(tmp_root):
    """Every test in this module runs against the temp project root."""
    return tmp_root


@pytest.fixture
def source_id(_root):
    db.upsert_creator("demo", name="Demo", platform="youtube", status="approved",
                      evidence_url="https://example.org/policy")
    return db.add_source(platform="youtube", video_id="vid1", creator_slug="demo", title="T")


def test_creators_crud():
    db.upsert_creator("demo", name="Demo", platform="youtube", status="pending_review")
    assert db.get_creator("demo")["status"] == "pending_review"
    db.upsert_creator("demo", status="approved", evidence_url="https://example.org/ok")
    row = db.get_creator("demo")
    assert row["status"] == "approved"
    assert row["evidence_url"] == "https://example.org/ok"
    assert [c["slug"] for c in db.list_creators()] == ["demo"]


def test_sources_crud_and_upsert(source_id):
    assert db.add_source(platform="youtube", video_id="vid1", creator_slug="demo") == source_id
    row = db.find_source("youtube", "vid1")
    assert row["id"] == source_id and row["title"] == "T"
    db.update_source(source_id, status="downloaded")
    assert db.get_source(source_id)["status"] == "downloaded"
    assert db.count_sources("downloaded") == 1
    assert db.list_sources("new") == []


def test_moments_crud(source_id):
    mid = db.add_moment(source_id, 1.0, 30.0, score=0.5, hook={"category": "gaming"})
    assert db.add_moment(source_id, 1.0, 30.0, score=0.8) == mid  # upsert by window
    assert db.list_moments(source_id)[0]["hook_json"] == {"category": "gaming"}
    db.mark_moment_used(mid, "demo_x_001")
    used = db.list_moments(source_id, status="used")
    assert used[0]["used_clip_id"] == "demo_x_001"


def test_clips_crud_and_files(source_id):
    db.add_clip("demo_funny_moment_001", source_id=source_id, start_s=1.0, end_s=30.0,
                category="funny")
    assert db.clip_exists("demo_funny_moment_001")
    db.update_clip("demo_funny_moment_001", status="exported")
    assert db.get_clip("demo_funny_moment_001")["status"] == "exported"
    assert len(db.list_clips("exported")) == 1
    db.add_file("demo_funny_moment_001", "youtube", "video", "a.mp4", 10, "aa")
    db.add_file("demo_funny_moment_001", "youtube", "video", "a.mp4", 11, "bb")
    files = db.list_files("demo_funny_moment_001")
    assert len(files) == 1 and files[0]["bytes"] == 11


def test_next_clip_id_increments():
    assert db.next_clip_id("demo", "funny_moment") == "demo_funny_moment_001"
    db.add_clip("demo_funny_moment_001")
    assert db.next_clip_id("demo", "funny_moment") == "demo_funny_moment_002"
    db.add_clip("demo_funny_moment_002")
    assert db.next_clip_id("demo", "funny_moment") == "demo_funny_moment_003"
    # a different topic has its own counter
    assert db.next_clip_id("demo", "other_topic") == "demo_other_topic_001"


def test_add_job_is_idempotent(source_id):
    j1 = db.add_job("download", source_id=source_id)
    assert db.add_job("download", source_id=source_id) == j1
    j2 = db.add_job("render", clip_id="demo_x_001")
    assert db.add_job("render", clip_id="demo_x_001") == j2
    assert j2 != j1
    assert len(db.list_jobs()) == 2


def test_claim_job_hands_out_each_job_once(source_id):
    jid = db.add_job("download", source_id=source_id)
    claimed = db.claim_job("worker-a")
    assert claimed is not None and claimed["id"] == jid
    assert claimed["status"] == "running" and claimed["attempts"] == 1
    assert db.claim_job("worker-b") is None
    db.add_job("render", clip_id="demo_x_001")
    assert db.claim_job("worker-b")["kind"] == "render"
    assert db.claim_job("worker-b", kinds=["download"]) is None


def test_finish_and_fail_job_transitions(source_id):
    jid = db.add_job("download", source_id=source_id)
    db.claim_job("w")
    db.finish_job(jid)
    assert db.job_counts()["done"] == 1

    # attempts left -> re-queued, out of attempts -> failed
    retry = db.add_job("render", clip_id="demo_a_001", max_attempts=2)
    db.claim_job("w")
    assert db.fail_job(retry, "boom") == "queued"
    db.claim_job("w")
    assert db.fail_job(retry, "boom again") == "failed"
    assert db.list_jobs("failed")[0]["last_error"] == "boom again"
    assert db.fail_job(9999, "missing") == "missing"


def test_recover_stale_jobs_requeues_running_job(source_id):
    jid = db.add_job("download", source_id=source_id)
    db.claim_job("dead-worker")
    with db.connect() as c:
        c.execute("UPDATE jobs SET heartbeat_at='2000-01-01T00:00:00+00:00' WHERE id=?", (jid,))
    assert db.recover_stale_jobs(90) == 1
    assert db.get_kv("nope") is None  # sanity: kv untouched
    row = db.list_jobs("queued")[0]
    assert row["id"] == jid and row["status"] == "queued"
    # a fresh heartbeat is not "stale"
    db.claim_job("w")
    assert db.recover_stale_jobs(90) == 0


def test_stats_keys_exist():
    stats = db.stats()
    for key in ("creators_total", "sources_total", "sources_pending_review", "sources_new",
                "sources_downloaded", "sources_analyzed", "sources_failed", "moments",
                "moments_used", "clips_total", "clips_today", "clips_week", "jobs_queued",
                "jobs_running", "jobs_failed", "jobs_done", "sources_by_status"):
        assert key in stats, key
    assert stats["sources_total"] == 0 and stats["clips_total"] == 0
