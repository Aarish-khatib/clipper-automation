"""What actually happened in a clip — the per-clip factual description.

The brief demands a plain-language explanation of **every** clip, separate from
the YouTube description and the Instagram caption: what happens, who is involved,
context, the key moment, the ending, verified dialogue, tone, source + timestamps.

There is no LLM here (zero-cost, offline), so the description is **extractive and
strictly grounded**:

1. The transcript windows is split into sentences.
2. Each sentence is scored for (a) whether it is a self-contained statement,
   (b) how informative it is (named subjects, verbs, numbers), (c) whether it
   carries a reaction/beat.
3. The most informative opening sentence (setup), the beat near the payoff and a
   clean closing sentence are selected — verbatim, lightly cleaned of ASR noise.
4. The frame is written as language the template can honestly support
   ("The clip opens with …", "the speaker says: '…'", "The clip ends with …").

Anything the transcript cannot support is marked ``unknown`` — never invented.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Sequence

_REACTIONS = {
    "no way", "what", "insane", "crazy", "unbelievable", "impossible", "oh my god", "omg",
    "holy", "wait", "stop", "actually", "literally", "never", "whoa", "woah", "dude",
    "bro", "lol", "haha", "crying", "laughing",
}
_FILLERS = re.compile(r"\b(uh+|um+|erm+|hmm+|y'?know|i mean|like,)\b", re.I)
_ASR_NOISE = re.compile(r"\b(\w+)(\s+\1\b)+", re.I)   # "no no no", "the the"
_TERMINAL = re.compile(r"[.!?][\"')\]]?$")
_NAMED = re.compile(r"\b([A-Z][a-z]{2,})\b")
_NUMBER = re.compile(r"\b\d[\d,]*\b|\b(one|two|three|four|five|ten|twenty|hundred|thousand|million|billion)\b", re.I)
_HOOK = re.compile(r"\b(no way|what|insane|crazy|never|wait|how|why|can't|cannot|don't|stop)\b", re.I)


@dataclass(slots=True)
class Sentence:
    text: str
    words: list[dict[str, Any]] = field(default_factory=list)

    @property
    def start(self) -> float:
        return float(self.words[0]["start"]) if self.words else 0.0

    @property
    def end(self) -> float:
        return float(self.words[-1]["end"]) if self.words else 0.0

    @property
    def tokens(self) -> list[str]:
        return [w["word"] for w in self.words]


def clean_text(text: str) -> str:
    """Remove ASR stutter/noise without changing meaning."""
    t = _FILLERS.sub("", text)
    t = _ASR_NOISE.sub(r"\1", t)
    t = re.sub(r"\s+([,.!?])", r"\1", t)
    t = re.sub(r"\s{2,}", " ", t).strip(" ,")
    if t and t[0].islower():
        t = t[0].upper() + t[1:]
    return t


def split_sentences(words: Sequence[dict[str, Any]], max_gap_s: float = 1.0,
                    max_len_s: float = 20.0) -> list[Sentence]:
    out: list[Sentence] = []
    cur: list[dict[str, Any]] = []
    for i, w in enumerate(words):
        cur.append(w)
        gap_next = (float(words[i + 1]["start"]) - float(w["end"])) if i + 1 < len(words) else 99.0
        long = float(w["end"]) - float(cur[0]["start"]) >= max_len_s
        if _TERMINAL.search(str(w["word"]).strip()) or gap_next >= max_gap_s or long:
            out.append(Sentence(clean_text(" ".join(str(x["word"]) for x in cur)), cur))
            cur = []
    if cur:
        out.append(Sentence(clean_text(" ".join(str(x["word"]) for x in cur)), cur))
    return [s for s in out if s.text]


def _informativeness(s: Sentence) -> float:
    toks = s.tokens
    if not toks:
        return 0.0
    named = bool(_NAMED.search(s.text))
    number = bool(_NUMBER.search(s.text))
    verbs = sum(1 for t in toks if t.lower() in {
        "is", "are", "was", "were", "did", "does", "tried", "try", "made", "make", "got",
        "get", "went", "said", "told", "asked", "played", "won", "lost", "found", "want",
        "need", "think", "know", "look", "watch", "built", "using", "means"})
    length_ok = 5 <= len(toks) <= 28
    return (0.35 * named + 0.2 * number + 0.25 * min(1.0, verbs / 2) + 0.2 * length_ok)


def _has_reaction(s: Sentence) -> bool:
    low = s.text.lower()
    return any(r in low for r in _REACTIONS) or s.text.endswith("!") or "?" in s.text


def _standalone(s: Sentence) -> bool:
    toks = s.tokens
    if not toks:
        return False
    first = toks[0].lower().strip(".,!?")
    return first not in {"and", "but", "so", "because", "then", "which", "that", "it", "this",
                         "they", "he", "she"}


@dataclass(slots=True)
class ClipNarrative:
    description: str
    key_moment: str
    context: str
    ending: str
    notable_quote: str            # verbatim or "none verified"
    tone: str
    people: list[str]
    unknowns: list[str]


TONE_MAP = {
    "funny": "comedic", "gaming": "gaming", "dramatic": "dramatic", "challenge": "challenge",
    "interview": "interview", "reaction": "reactive", "educational": "educational",
    "entertainment": "entertaining",
}


def summarize(words: Sequence[dict[str, Any]], *, creator_name: str,
              category: str, source_title: str | None = None) -> ClipNarrative:
    """Build the grounded narrative for one clip window."""
    sents = split_sentences(words)
    if not sents:
        return ClipNarrative(
            description="No reliable speech was detected in this clip window, so the spoken "
                        "content is unknown.",
            key_moment="unknown", context="unknown", ending="unknown",
            notable_quote="none verified", tone=TONE_MAP.get(category, "unknown"),
            people=[creator_name], unknowns=["spoken content"])

    ranked = sorted(enumerate(sents), key=lambda p: (
        _standalone(p[1]) * 0.4 + _informativeness(p[1]) * 0.6 - 0.1 * p[0]), reverse=True)
    opening = sents[0]
    setup = ranked[0][1] if _informativeness(ranked[0][1]) > _informativeness(opening) else opening
    payoff_idx = max(1, int(round(len(sents) * 0.75)) - 1)
    payoff = sents[payoff_idx] if len(sents) > 2 else sents[-1]
    reactions = [s for s in sents if _has_reaction(s)]
    if reactions:
        # prefer a reaction that happens after the midpoint
        mid = len(sents) // 2
        late = [s for s in reactions if sents.index(s) >= mid]
        payoff = (late or reactions)[0] if _has_reaction(payoff) is False else payoff
    closing = sents[-1]

    people = [creator_name]
    named = []
    for s in sents:
        for m in _NAMED.findall(s.text):
            if m not in named and m != creator_name.split()[0]:
                named.append(m)
    people.extend(named[:3])

    quote = ""
    for cand in [payoff, setup, closing]:
        if 3 <= len(cand.tokens) <= 18 and cand.text not in quote:
            quote = cand.text
            break

    bits = []
    bits.append(f"{creator_name} delivers a {TONE_MAP.get(category, 'short')} moment from "
                f'"{source_title}".' if source_title else
                f"{creator_name} delivers a {TONE_MAP.get(category, 'short')} moment.")
    bits.append(f"The clip opens with: \u201c{opening.text}\u201d")
    if setup is not opening:
        bits.append(f"The setup is: \u201c{setup.text}\u201d")
    bits.append(f"The key moment lands around {payoff.start - sents[0].start:.0f}s in: "
                f"\u201c{payoff.text}\u201d")
    if closing is not payoff:
        bits.append(f"It ends with: \u201c{closing.text}\u201d")
    unknowns = []
    if not named:
        unknowns.append("named people beyond the creator")
    if len(sents) < 3:
        unknowns.append("surrounding context")
    description = " ".join(bits)
    return ClipNarrative(description=description, key_moment=payoff.text,
                         context=setup.text if setup is not opening else opening.text,
                         ending=closing.text, notable_quote=quote,
                         tone=TONE_MAP.get(category, "unknown"), people=people,
                         unknowns=unknowns)


def _selftest() -> None:  # pragma: no cover
    words: list[dict[str, Any]] = []
    script = ("So today we are trying the hardest level. The streamer tries to jump onto the "
              "moving platform but misses it at the last second. Oh no way, I actually died "
              "again! Chat is laughing at him in the comments.").split()
    t = 0.0
    for i, tok in enumerate(script):
        words.append({"i": i, "start": t, "end": t + 0.3, "word": tok, "prob": 0.9})
        t += 0.35
    n = summarize(words, creator_name="Demo Streamer", category="gaming",
                  source_title="Hardest level attempt")
    assert "Demo Streamer" in n.description
    assert any(q in n.description for q in ("Oh no way", "moving platform", "hardest level"))
    assert n.notable_quote and len(n.notable_quote.split()) <= 18
    assert n.tone == "gaming"
    assert "unknown" not in n.description.lower()
    empty = summarize([], creator_name="X", category="funny")
    assert "unknown" in empty.description
    assert clean_text("uh  so  no no no  what the") != ""
    assert split_sentences(words)
    print("clipvideos selftest OK")


if __name__ == "__main__":  # pragma: no cover
    _selftest()
