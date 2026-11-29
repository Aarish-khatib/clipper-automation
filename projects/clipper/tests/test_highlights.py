"""Highlight detection: ranking, dedup, and empty-input handling."""
from __future__ import annotations

import pytest

from cg import highlights, settings

# A flat, low-energy stretch followed by an obvious punchy reaction.
FLAT = (
    "So today we are going to look at the map again. "
    "I have been practising this route for about six hours straight now. "
    "The first part is easy, you just walk forward and jump. "
    "Okay that worked, nice, no problem at all. "
    "Now comes the part everyone dies on honestly. "
    "There is a tiny window where the platform moves. "
    "You have to jump exactly when it starts moving. "
    "Most players give up here honestly."
)
PUNCHY = (
    "Oh no way, no way, I actually made it! "
    "That was insane, I cannot believe that worked. "
    "Chat, did you see that? That was insane! "
    "I am literally screaming right now, what an unbelievable clutch!"
)


def _words(text: str, start: float = 0.0, per_word: float = 0.30) -> list[dict]:
    out, t = [], start
    for tok in text.split():
        out.append({"start": round(t, 3), "end": round(t + per_word, 3), "word": tok,
                    "prob": 0.95})
        t += per_word + 0.05
    return out


def _transcript(*parts: str) -> dict:
    words: list[dict] = []
    t = 0.0
    for text in parts:
        ws = _words(text, t)
        words.extend(ws)
        t = ws[-1]["end"] + 0.4
    return {"language": "en", "words": words,
            "segments": [{"start": words[0]["start"], "end": words[-1]["end"], "text": " ".join(
                w["word"] for w in words)}]}


def test_punchy_reaction_moment_ranks_first(tmp_root):
    cands = highlights.find_moments({"video_id": "punchy"}, _transcript(FLAT, PUNCHY))
    assert cands, "no moment detected in a clearly clippable transcript"
    top = cands[0]
    text = top.transcript_text.lower()
    assert "insane" in text or "no way" in text, f"flat passage ranked first: {text[:90]}"
    # the top pick must actually be the high-energy window, not merely contain a keyword
    flat_hits = sum(w in text for w in ("walk forward", "tiny window", "practising"))
    assert flat_hits <= 1, f"top moment is mostly the flat passage: {text[:90]}"


def test_candidates_respect_configured_duration_bounds(tmp_root):
    cfg = settings.load().highlights
    cands = highlights.find_moments({"video_id": "bounds"}, _transcript(FLAT, PUNCHY))
    assert cands
    for c in cands:
        assert cfg.min_duration_s - 0.01 <= c.duration <= cfg.max_duration_s + 0.01, c.duration
        assert c.start < c.end


def test_overlapping_windows_are_deduped(tmp_root):
    cands = highlights.find_moments({"video_id": "dedupe"}, _transcript(FLAT, PUNCHY, FLAT))
    assert len(cands) >= 2
    starts = [round(c.start, 1) for c in cands]
    assert len(set(starts)) == len(starts), f"duplicate windows kept: {starts}"


def test_already_used_moment_is_not_reproposed(tmp_root):
    tr = _transcript(FLAT, PUNCHY)
    first = highlights.find_moments({"video_id": "used"}, tr)
    used = [{"start_s": first[0].start, "end_s": first[0].end}]
    again = highlights.find_moments({"video_id": "used"}, tr, existing=used)
    for c in again:
        overlap = max(0.0, min(c.end, used[0]["end_s"]) - max(c.start, used[0]["start_s"]))
        union = max(c.end, used[0]["end_s"]) - min(c.start, used[0]["start_s"])
        assert overlap / union <= 0.5, "a moment already used was proposed again"


def test_every_candidate_is_self_describing(tmp_root):
    cands = highlights.find_moments({"video_id": "shape"}, _transcript(FLAT, PUNCHY))
    assert cands
    for c in cands:
        assert c.components.keys() == highlights.WEIGHTS.keys()
        assert 0 <= c.score <= 100
        assert c.hook_text and c.reason and c.category
        assert c.transcript_text.strip()


@pytest.mark.parametrize("transcript", [
    {"words": [], "segments": []},
    {"words": [], "segments": [{"start": 0, "end": 0, "text": ""}]},
    {},
])
def test_empty_transcript_yields_no_moments(tmp_root, transcript):
    assert highlights.find_moments({"video_id": "empty"}, transcript) == []


def test_transcript_with_too_little_speech_yields_nothing(tmp_root):
    """Two short sentences cannot fill highlights.min_duration_s, so nothing is returned."""
    tr = _transcript("Okay. Nice.")
    assert highlights.find_moments({"video_id": "short"}, tr) == []


def test_storing_moments_writes_rows(tmp_root):
    from cg import db

    db.init_db()
    db.upsert_creator("demo", name="Demo", status="approved")
    sid = db.add_source(platform="youtube", video_id="v1", creator_slug="demo")
    cands = highlights.find_moments({"video_id": "v1"}, _transcript(FLAT, PUNCHY))
    assert highlights.store_moments(sid, cands) == len(cands)
    rows = db.list_moments(sid)
    assert len(rows) == len(cands)
    assert rows[0]["score_json"]                     # components persisted for explainability
