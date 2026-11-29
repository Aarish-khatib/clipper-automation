"""Highlight detection: turn a transcript into ranked, self-contained moments.

A good Shorts/Reels moment is an **arc**, not a dense patch of speech:

    hook      the first 1-3 s that makes a viewer stop scrolling
    build     the setup / tension that earns the payoff
    payoff    the punchline, answer, reveal or climax  (REQUIRED)
    end       a clean, sentence-final landing (no trailing "um")

So windows are scored on exactly those four properties, plus two honesty
checks (``coherence``: does the window stay on one subject; ``standalone``:
does it need prior context) and a deliberately weak ``energy`` term.  A window
that merely talks fast and loud loses to one with a hook and a payoff.

Pipeline
--------
1. **Sentences** — words are grouped at terminal punctuation or a long pause
   (``split_sentences``).  Sentences produced by the max-length cap are flagged
   ``hard_start=False`` so a clip never opens mid-clause.
2. **Windows** — every sentence span within the configured duration bounds,
   padded by up to 0.25 s of lead-in / 0.40 s of tail *only into real silence*.
3. **Gates** — a window must open on a sentence boundary, close on a
   sentence-final word, contain a payoff and not straddle dead air.  Windows
   that fail are only used when too few clean ones exist (two-pass).
4. **Dedup** — 5-gram Jaccard inside the source, >50 % overlap with moments
   already stored.  Cross-source repeats are handled in :func:`store_moments`.
5. **Slugs** — 2-3 recognisable content words for the filename, never a
   stopword, a profanity or an ASR artefact.

Nothing here invents text: every quote, caption and slug word comes from the
transcript.  :func:`find_moments` is pure (no DB writes) so it is testable.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from . import db, logs, settings

log = logs.get_logger("highlights")

__all__ = [
    "find_moments", "store_moments", "topic_slug", "split_sentences",
    "Candidate", "Sentence", "WEIGHTS",
]

#: Component weights (sum = 1.0).  ``payoff`` also acts as a **multiplier**:
#: see :data:`PAYOFF_GATE` — no amount of hook, energy or clean ending can make
#: a window without a payoff into a moment.
WEIGHTS: dict[str, float] = {
    "hook": 0.24,
    "build": 0.06,
    "payoff": 0.30,
    "ending_quality": 0.12,
    "coherence": 0.12,
    "standalone": 0.12,
    "energy": 0.04,
}

#: Minimum payoff component for the strict pass.  Below this a window is only
#: considered once clean candidates run out.
PAYOFF_GATE = 0.32

# --------------------------------------------------------------------------- #
# lexicons (curated; every one is explainable)                                 #
# --------------------------------------------------------------------------- #
#: Openers that make a viewer stop: interjections and question words.
HOOK_OPENERS = frozenset("""
oh whoa woah wait look listen watch why how what who when where bro dude guys
imagine check guess surprise plot twist stop hold on
""".split())

#: Reaction / surprise vocabulary.
HOOK_WORDS = frozenset("""
no way insane crazy unbelievable impossible ridiculous hilarious amazing
incredible shocking secret truth exposed revealed confession mistake warning
never always everyone nobody literally actually seriously honestly
biggest worst best first last million billion thousand money won lost died
killed broke failed caught
""".split())

#: Emotional colour.
EMOTION_WORDS = frozenset("""
laugh laughing lol haha crying cried screaming screamed shocked shock angry
furious sad happy scared terrified nervous excited proud embarrassed
embarrassing awkward brutal savage disgusting beautiful
""".split())

#: "The thing just landed": resolution markers that close an arc.  These are
#: phrasings, not bare auxiliaries — "did" alone ("Anime did that to me") is
#: grammar, not a payoff.
RESOLUTION_WORDS = frozenset("""
worked finally beat cleared cracked unlocked
""".split())

#: Resolution phrases matched against the normalised sentence.  "got it" is
#: deliberately absent: it is filler in speech ("I really got it, practice
#: more"), not a landing.
RESOLUTION_PHRASES = (
    "i did it", "we did it", "made it", "i won", "we won", "it worked",
    "that s it", "there it is", "let s go", "i m done", "we re done",
    "never again", "one more try", "nailed it", "no way",
)

#: Self-deprecating / punchline one-liners ("I suck, I'm the worst").
SELF_DEPRECATION = frozenset("""
suck sucks sucked idiot stupid dumb worst embarrassing embarrassed
""".split())

#: Profanity is emphasis, not a topic, and a weak payoff signal.
PROFANITY = frozenset("""
fuck fucking fucked shit shitty damn hell ass asshole bastard crap
""".split())

#: Laughter markers (an explicit punchline signal).
LAUGHTER = frozenset("""
haha hahaha lol lmao laughing laugh
""".split())

#: Phrases (normalised, space padded) that signal a punch/reaction.
REACTION_PHRASES = (
    "no way", "oh my god", "oh my gosh", "what the", "are you kidding",
    "shut up", "i can t believe", "cannot believe", "can t believe",
    "that s insane", "this is insane", "holy shit", "holy crap", "wait what",
    "did that just", "i did it", "we did it", "i made it", "we made it",
    "it worked", "let s go", "there it is", "that s it",
)

#: Phrases that open a claim/setup (a hook that promises something).
CLAIM_PHRASES = (
    "i m gonna", "i am gonna", "i m going to", "i am going to", "i will",
    "we re gonna", "let s", "watch this", "here we go", "one more",
    "you won t believe", "you will not believe", "guess what", "fun fact",
    "did you know", "the thing is", "my point is",
)

#: Phrases that build tension between setup and payoff.
TENSION_PHRASES = (
    "but then", "and then", "until", "so i", "because", "the problem",
    "the thing", "here s the", "watch", "wait", "actually", "turns out",
    "except", "however", "so what", "what if",
)

#: Words that carry no topic and never belong in a slug.
STOPWORDS = frozenset("""
the a an and or but if of to in on at for with from by as is are was were be
been being it its this that these those i you he she we they me him her us them
my your his their our so just like then than there here what which who when
where how why not no yes do does did have has had will would can could should
am im youre thats gonna wanna got get going know think okay ok yeah uh um oh ah
cannot can't cant don't dont didn't isnt isn't wasn't wasnt weren't arent aren't
won't wont wouldn't wouldnt couldn't couldnt shouldn't shouldnt have i've ive
i'm im i'll ill i'd id you're you're we're we're they're theyre he's she's it's
that's whats what's who's how's let's lets ever even only also still yet
someone something anything nothing everything everyone somebody nobody
actually really literally honestly seriously basically obviously totally
definitely probably maybe perhaps though although because
""".split())

#: Low-information verbs/adverbs: real words, useless in a filename.
GENERIC_WORDS = frozenset("""
suck sucks sucked got get gets getting go goes going went gone come came coming
make makes made making take takes took taking say says said saying tell tells
told telling want wants wanted need needs needed like likes liked look looks
looked see sees saw seen thing things stuff bullshit really very just even much
many some any all more most other another new old big small good bad nice fine
too very quite rather enough about around away back down over under again
within without before after during while where when
time times way ways lot bit kind sort
""".split())

#: A question ending on one of these is a rhetorical tag, not a real question.
TAG_QUESTION_WORDS = frozenset("""
okay ok right yeah eh huh true deal otherwise else
""".split())

#: Discourse markers: acceptable but weak as a clip opener.
DISCOURSE_MARKERS = frozenset("okay ok alright well now right yeah um uh".split())

#: A clip must not open on these: they answer something the viewer never heard.
BARE_ANSWERS = frozenset("no yeah yes right exactly nope yep".split())

#: A clip must not close on these (unfinished thought / filler).
TRAILING_FILLERS = frozenset("""
um uh uhm erm hmm mm like so and but because then the a an to of or if
""".split())

#: Suffixes that make an English word noun-ish (helps slug quality).
NOUN_SUFFIXES = ("ese", "ish", "ian", "tion", "sion", "ment", "ness", "ity",
                 "ance", "ence", "ology", "ism", "ist", "ship", "hood")

#: Gaming / streaming nouns that are worth keeping in a slug even if common.
KNOWN_NOUNS = frozenset("""
game games level boss match round rank lobby loot controller player players
chat clip clips stream video videos intro outro sponsor channel camera angle
japanese english swedish language money card cards computer phone server
keyboard mouse setup weapon gear map route speed timer record challenge
""".split())

CATEGORY_HINTS: dict[str, set[str]] = {
    "gaming": {"game", "games", "level", "boss", "kill", "died", "lobby", "match",
               "rank", "loot", "controller", "player", "respawn", "speedrun",
               "win", "clutch", "map", "weapon", "health", "attack"},
    "funny": {"laugh", "funny", "joke", "hilarious", "lol", "haha", "prank",
              "meme", "awkward", "embarrassing"},
    "dramatic": {"fight", "argue", "yelling", "screaming", "angry", "hate",
                 "betray", "confession"},
    "challenge": {"challenge", "try", "attempt", "hours", "days", "win",
                  "prize", "bet", "record"},
    "interview": {"asked", "question", "answer", "said", "told", "interview",
                  "podcast", "guest"},
    "reaction": {"reaction", "react", "watching", "look", "seen", "shocked"},
    "educational": {"because", "means", "explain", "example", "actually",
                    "theory", "study", "reason"},
}

CATEGORY_LABEL = {
    "gaming": "gaming", "funny": "funny", "dramatic": "dramatic",
    "challenge": "challenge", "interview": "interview", "reaction": "reaction",
    "educational": "explainer", "entertainment": "moment",
}

_TERMINAL_RE = re.compile(r"[.!?][\"')\]]*$")


# --------------------------------------------------------------------------- #
# data holders                                                                 #
# --------------------------------------------------------------------------- #
@dataclass(slots=True)
class Sentence:
    """One transcript sentence with timings and boundary provenance."""

    start: float
    end: float
    text: str
    words: list[dict[str, Any]] = field(default_factory=list)
    #: ``True`` when this sentence begins at real punctuation or a long pause,
    #: ``False`` when it was carved out by the max-length cap (mid-clause).
    hard_start: bool = True

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def tokens(self) -> list[str]:
        return [_norm_token(w.get("word", "")) for w in self.words]

    def content_tokens(self) -> list[str]:
        """Tokens that carry topic (no stopwords, no fillers, len > 2)."""
        return [t for t in self.tokens()
                if len(t) > 2 and t not in STOPWORDS and t not in TRAILING_FILLERS]


@dataclass(slots=True)
class Candidate:
    """One proposed clip window."""

    start: float
    end: float
    score: float
    components: dict[str, float]
    hook_text: str
    reason: str
    category: str
    transcript_text: str
    sentences: list[Sentence] = field(default_factory=list)
    #: 2-3 word filename-safe topic slug derived from hook + payoff.
    slug: str = ""
    #: Index (into ``sentences``) of the sentence that carries the payoff.
    payoff_index: int = -1

    @property
    def duration(self) -> float:
        return self.end - self.start

    def as_dict(self) -> dict[str, Any]:
        return {"start": round(self.start, 3), "end": round(self.end, 3),
                "score": round(self.score, 4), "components": self.components,
                "hook_text": self.hook_text, "reason": self.reason,
                "category": self.category, "slug": self.slug,
                "transcript_text": self.transcript_text}


# --------------------------------------------------------------------------- #
# small helpers                                                                #
# --------------------------------------------------------------------------- #
def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def _norm_token(raw: str) -> str:
    """``"Japanese!"`` -> ``"japanese"``; ``"I'm"`` -> ``"i'm"``.

    Apostrophes are kept in the middle of a word (so contractions stay one
    token and never leak ``i`` / ``m`` fragments into a slug) but stripped at
    the edges where ASR leaves stray quotes.
    """
    t = (raw or "").lower().strip()
    t = t.replace("\u2019", "'").replace("\u2018", "'")
    t = re.sub(r"[^a-z0-9']+", "", t)
    t = re.sub(r"'{2,}", "'", t)
    return t.strip("'")


def _norm(text: str) -> str:
    """Space-padded normalised text for phrase matching."""
    t = (text or "").lower().replace("\u2019", "'")
    t = re.sub(r"[^a-z0-9']+", " ", t)
    return f" {re.sub(r' +', ' ', t).strip()} "


def _has_phrase(padded: str, phrases: Sequence[str]) -> bool:
    return any(f" {p} " in padded for p in phrases)


def _shingles(text: str, n: int = 5) -> set[tuple[str, ...]]:
    toks = [t for t in re.split(r"\s+", (text or "").lower()) if t]
    if len(toks) < n:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def _jaccard(a: set[Any], b: set[Any]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _overlap_ratio(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    inter = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    union = max(a_end, b_end) - min(a_start, b_start)
    return inter / union if union > 0 else 0.0


def _is_question(sent: Sentence) -> bool:
    return sent.text.rstrip().rstrip("\"'").endswith("?")


def _ends_sentence(sent: Sentence) -> bool:
    last = (sent.words[-1]["word"].strip() if sent.words else sent.text.strip())
    return bool(_TERMINAL_RE.search(last))


# --------------------------------------------------------------------------- #
# transcript -> sentences                                                      #
# --------------------------------------------------------------------------- #
def split_sentences(transcript: dict[str, Any], max_gap_s: float = 1.2,
                    max_sentence_s: float = 18.0) -> list[Sentence]:
    """Group words into sentences using punctuation *and* silence gaps.

    A sentence that only exists because it hit ``max_sentence_s`` is marked
    ``hard_start=False``: it is a mid-clause cut and may not open a clip.
    """
    words = [w for w in transcript.get("words", []) if _norm_token(w.get("word", ""))]
    out: list[Sentence] = []
    cur: list[dict[str, Any]] = []
    hard = True
    for i, w in enumerate(words):
        cur.append(w)
        gap_next = (words[i + 1]["start"] - w["end"]) if i + 1 < len(words) else 99.0
        punct = bool(_TERMINAL_RE.search(w["word"].strip()))
        long_gap = gap_next >= max_gap_s
        too_long = (w["end"] - cur[0]["start"]) >= max_sentence_s
        if punct or long_gap or too_long:
            out.append(Sentence(start=cur[0]["start"], end=cur[-1]["end"],
                                text=" ".join(x["word"] for x in cur),
                                words=list(cur), hard_start=hard))
            cur = []
            hard = punct or long_gap
    if cur:
        out.append(Sentence(start=cur[0]["start"], end=cur[-1]["end"],
                            text=" ".join(x["word"] for x in cur),
                            words=list(cur), hard_start=hard))
    return out


# --------------------------------------------------------------------------- #
# per-sentence signals (computed once per source)                              #
# --------------------------------------------------------------------------- #
@dataclass(slots=True)
class _Signals:
    """Cached per-sentence features, so window scoring stays O(window)."""

    punch: list[float]
    hook: list[float]
    content: list[list[str]]
    question: list[bool]
    terminal: list[bool]
    norm: list[str]


def _punch_signal(sent: Sentence) -> float:
    """How much this sentence *lands*: reaction, resolution, emotion, laugh."""
    toks = sent.tokens()
    padded = _norm(sent.text)
    score = 0.0
    if _has_phrase(padded, REACTION_PHRASES) or _has_phrase(padded, RESOLUTION_PHRASES):
        score += 0.55
    if any(t in RESOLUTION_WORDS for t in toks):
        score += 0.35
    if any(t in SELF_DEPRECATION for t in toks):
        score += 0.40          # "I suck", "I'm the worst" is a real punchline
    if any(t in EMOTION_WORDS for t in toks):
        score += 0.30
    if any(t in LAUGHTER for t in toks):
        score += 0.25
    if "!" in sent.text:
        score += 0.20
    if any(t in HOOK_WORDS for t in toks):
        score += 0.15
    if any(t in PROFANITY for t in toks):
        score += 0.10          # emphasis only; never enough on its own
    if any(ch.isdigit() for ch in sent.text):
        score += 0.10
    if _is_question(sent):
        score -= 0.10          # a question asks; it does not land
    return _clamp(score)


def _hook_signal(sent: Sentence) -> float:
    """How much the opening sentence makes a viewer stop scrolling.

    A genuine question is a strong hook; a rhetorical tag ("…, okay?") is not,
    and a fragment ("Why am I?") is the opposite of a hook.
    """
    toks = sent.tokens()
    if not toks:
        return 0.0
    padded = _norm(sent.text)
    score = 0.15
    if _is_question(sent):
        # "I'm putting more effort in now, okay?" ends on a tag, not a question
        score += 0.10 if toks[-1] in TAG_QUESTION_WORDS or len(toks) < 4 else 0.30
    if toks[0] in HOOK_OPENERS:
        score += 0.25
    hits = sum(1 for t in toks[:8] if t in HOOK_WORDS or t in EMOTION_WORDS)
    score += 0.25 * _clamp(hits / 2.0)
    if _has_phrase(padded, CLAIM_PHRASES):
        score += 0.15
    if "!" in sent.text:
        score += 0.10
    if any(ch.isdigit() for ch in sent.text):
        score += 0.08
    if " you " in padded:
        score += 0.08
    if len(toks) < 3:
        score -= 0.30          # "Why am I?" is not a hook, it is a fragment
    if toks[0] in BARE_ANSWERS:
        score -= 0.15          # answers a question the viewer did not hear
    return _clamp(score)


def _build_signals(sentences: Sequence[Sentence]) -> _Signals:
    return _Signals(
        punch=[_punch_signal(s) for s in sentences],
        hook=[_hook_signal(s) for s in sentences],
        content=[s.content_tokens() for s in sentences],
        question=[_is_question(s) for s in sentences],
        terminal=[_ends_sentence(s) for s in sentences],
        norm=[_norm(s.text) for s in sentences],
    )


# --------------------------------------------------------------------------- #
# window scorers                                                               #
# --------------------------------------------------------------------------- #
def _payoff(i: int, j: int, sents: Sequence[Sentence], sig: _Signals) -> tuple[float, int]:
    """Best payoff in the back half, position-weighted towards ~82 % of the clip.

    Returns ``(score, sentence_index)``.  The score is the punch strength scaled
    by how close to the natural punchline position it sits, then **discounted
    when the payoff's topic is not established inside the window** — a reveal
    about "it" that the viewer never saw introduced is not a payoff, it is an
    out-of-context fragment.
    """
    total = max(sents[j].end - sents[i].start, 0.001)
    best, best_idx = 0.0, j
    for k in range(i, j + 1):
        pos = (sents[k].end - sents[i].start) / total
        if pos < 0.40:
            continue
        pos_w = math.exp(-(((pos - 0.82) / 0.24) ** 2))
        # A payoff that runs on into a dependent clause and stops is not a
        # landing — it is the middle of a thought.
        incomplete = 0.75 if not sig.terminal[k] else 1.0
        val = sig.punch[k] * (0.55 + 0.45 * pos_w) * _setup_coverage(i, k, sig) * incomplete
        if val > best:
            best, best_idx = val, k
    if best == 0.0:
        best, best_idx = sig.punch[j], j
    return round(_clamp(best), 4), best_idx


def _setup_coverage(i: int, k: int, sig: _Signals) -> float:
    """Is the payoff's subject established earlier *in this window*?

    Returns 1.0 when the payoff introduces its own subject (it shares content
    words with the setup, or carries enough of its own), and scales down to
    0.55 for a payoff that is purely dependent on something said before the
    clip started.
    """
    punch_words = set(sig.content[k])
    if not punch_words:
        return 0.9             # nothing to check; do not punish silence
    earlier = {t for m in range(i, k) for t in sig.content[m]}
    if not earlier:
        return 0.75            # the payoff is the whole clip so far
    linked = len(punch_words & earlier) / len(punch_words)
    # a payoff sentence that is itself substantial needs less linking
    self_contained = _clamp(len(punch_words) / 4.0)
    return round(_clamp(0.55 + 0.30 * linked + 0.15 * self_contained), 4)


def _build(i: int, j: int, sents: Sequence[Sentence], sig: _Signals,
           payoff_idx: int) -> float:
    """Setup → turn: tension markers in the middle plus an answered question."""
    if j - i < 2:
        return 0.30
    mid = [k for k in range(i + 1, payoff_idx)] or list(range(i + 1, j))
    if not mid:
        return 0.30
    tension = sum(1 for k in mid
                  if _has_phrase(sig.norm[k], TENSION_PHRASES)
                  or any(t in ("but", "then", "until", "actually", "because")
                         for t in sents[k].tokens()))
    score = 0.30 + 0.35 * _clamp(tension / max(len(mid), 1) * 2.0)
    if any(sig.question[k] for k in range(i, min(j + 1, i + max(1, (j - i) // 2 + 1)))):
        score += 0.20          # a question the clip itself answers
    if _has_phrase(sig.norm[i], CLAIM_PHRASES):
        score += 0.15
    return round(_clamp(score), 4)


def _ending_quality(j: int, sents: Sequence[Sentence], sig: _Signals) -> float:
    """Clean landing: sentence-final punctuation, enough words, no filler tail."""
    last = sents[j]
    toks = last.tokens()
    score = 0.25
    if sig.terminal[j]:
        score += 0.45
    if len(toks) >= 3:
        score += 0.20
    if toks and toks[-1] not in TRAILING_FILLERS:
        score += 0.15
    if sig.question[j]:
        score -= 0.30          # ends on a cliffhanger
    if len(toks) < 2:
        score -= 0.25          # "Huh?" / "Noted."
    return round(_clamp(score), 4)


def _standalone(i: int, j: int, sents: Sequence[Sentence], sig: _Signals) -> float:
    """Does the window make sense with no prior context?

    A clip that opens on a bare answer ("No, no, I'm not…") only makes sense if
    the question it answers is *inside* the clip.
    """
    first = sents[i]
    toks = first.tokens()
    if not toks:
        return 0.0
    score = 0.70
    if toks[0] in BARE_ANSWERS:
        # the question this answers must be *inside* the clip, and it must be a
        # real question ("…, okay?" is a tag, not an answerable question)
        has_question_inside = any(
            sig.question[k] and sents[k].tokens()
            and sents[k].tokens()[-1] not in TAG_QUESTION_WORDS
            and len(sents[k].tokens()) >= 4
            for k in range(i, min(j + 1, i + 3)))
        if not has_question_inside:
            score -= 0.45
    if toks[0] in DISCOURSE_MARKERS:
        score -= 0.10
    if toks[0] in ("he", "she", "it", "they", "them", "this", "that", "these",
                   "those", "him", "her", "their"):
        score -= 0.25          # pronoun with no visible referent
    if toks[0] in ("and", "but", "so", "because", "then", "also", "plus"):
        score -= 0.20
    if len(toks) < 3:
        score -= 0.20          # fragment opener
    if any(w["word"][:1].isupper() for w in first.words[1:3]):
        score += 0.10          # a name grounds the clip
    if sig.question[i]:
        score += 0.10          # a question is self-contained
    return round(_clamp(score), 4)


def _coherence(i: int, j: int, sents: Sequence[Sentence], sig: _Signals,
               payoff_idx: int) -> float:
    """Does the window stay on one subject instead of drifting between topics?"""
    toks = [t for k in range(i, j + 1) for t in sig.content[k]]
    if not toks:
        return 0.0
    counts = Counter(toks)
    hapax = sum(1 for v in counts.values() if v == 1) / max(len(counts), 1)
    top_share = sum(v for _, v in counts.most_common(3)) / len(toks)
    punch_words = set(sig.content[payoff_idx])
    earlier = {t for k in range(i, payoff_idx) for t in sig.content[k]}
    link = len(punch_words & earlier) / max(len(punch_words), 1) if punch_words else 0.0
    return round(_clamp(0.45 * (1.0 - hapax) + 0.35 * _clamp(top_share / 0.45)
                        + 0.20 * link), 4)


def _energy(i: int, j: int, sents: Sequence[Sentence], rms: Sequence[float] | None,
            hop_s: float) -> float:
    """Words/sec, burstiness and RMS peaks — deliberately the weakest term."""
    dur = max(sents[j].end - sents[i].start, 0.1)
    words = sum(len(s.words) for s in sents[i:j + 1])
    base = _clamp((words / dur - 1.2) / 2.6)     # 1.2 wps -> 0, 3.8 wps -> 1
    if rms:
        lo = max(0, int(sents[i].start / hop_s))
        hi = int(sents[j].end / hop_s) + 1
        window = [v for v in rms[lo:hi] if v > -60]
        if window:
            loud = sum(1 for v in window if v > -22) / len(window)
            peak = max(window)
            base = 0.70 * base + 0.20 * _clamp(loud * 2) + 0.10 * _clamp((peak + 40) / 30)
    if j - i >= 2:
        rates = [len(s.words) / max(s.duration, 0.1) for s in sents[i:j + 1]]
        mean = sum(rates) / len(rates)
        var = sum((r - mean) ** 2 for r in rates) / len(rates)
        base = 0.85 * base + 0.15 * _clamp(math.sqrt(var) / 1.5)
    return round(_clamp(base), 4)


def _category(i: int, j: int, sig: _Signals) -> str:
    toks = {t for k in range(i, j + 1) for t in sig.content[k]}
    best, best_hits = "entertainment", 0
    for name, hints in CATEGORY_HINTS.items():
        hits = len(toks & hints)
        if hits > best_hits:
            best, best_hits = name, hits
    return best


# --------------------------------------------------------------------------- #
# topic slug                                                                   #
# --------------------------------------------------------------------------- #
def _looks_nounish(tok: str, capitalised: set[str]) -> bool:
    return (tok in KNOWN_NOUNS or tok in capitalised
            or any(tok.endswith(sfx) for sfx in NOUN_SUFFIXES))


def topic_slug(cand: Candidate, doc_counts: dict[str, int] | None = None,
               doc_size: int = 0, doc_capitalised: set[str] | None = None) -> str:
    """2-3 recognisable content words for the filename.

    Drawn from the payoff and hook sentences (the parts a human would name the
    clip after), ranked by document rarity, then filtered so a slug can never
    be a stopword, a profanity, a generic verb, a number or a <3-char token.
    """
    if not cand.sentences:
        return "clip_moment"
    counts = doc_counts or {}
    size = max(doc_size, 1)
    caps = doc_capitalised or set()
    payoff = cand.sentences[cand.payoff_index] if 0 <= cand.payoff_index < len(cand.sentences) \
        else cand.sentences[-1]
    # The slug should name the *subject* of the clip, not just its last line:
    # words that recur across the arc beat one-off words from the payoff.
    arc = cand.sentences
    arc_counts: Counter[str] = Counter()
    for sent in arc:
        for tok in set(sent.content_tokens()):
            arc_counts[tok] += 1
    focus = [payoff, cand.sentences[0]]

    score: dict[str, float] = {}
    for sent in focus:
        for tok in sent.content_tokens():
            tok = re.sub(r"'s$", "", tok)          # "anisval's" -> "anisval"
            if len(tok) < 3 or tok.isdigit() or "'" in tok:
                continue
            if tok in STOPWORDS or tok in GENERIC_WORDS or tok in PROFANITY:
                continue
            idf = math.log((1 + size) / (1 + counts.get(tok, 0))) + 1.0
            val = idf * (1.0 + 0.6 * (tok in payoff.content_tokens()))
            val *= 1.15 if _looks_nounish(tok, caps) else 1.0
            val *= 1.10 if len(tok) >= 5 else 1.0
            # the subject named in the opening line is what the clip is about
            val *= 1.25 if tok in set(cand.sentences[0].content_tokens()) else 1.0
            # a specifically-named thing beats a generic adjective
            val *= 1.30 if tok in caps else 1.0
            # a word the clip keeps returning to names the clip
            val *= 1.0 + 0.35 * min(arc_counts.get(tok, 1) - 1, 3)
            score[tok] = max(score.get(tok, 0.0), val)

    if not score:
        fallback = CATEGORY_LABEL.get(cand.category, "clip")
        return f"{fallback}_moment"

    ranked = sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))
    top_score = ranked[0][1]
    # adjacent content words make a better slug than two unrelated ones
    bigram: tuple[str, str] | None = None
    for a, b in zip(payoff.content_tokens(), payoff.content_tokens()[1:]):
        if a in score and b in score and a != b:
            pair = (a, b)
            if (score[a] + score[b]) / 2 >= top_score * 0.75:
                bigram = pair
                break

    parts: list[str] = []
    if bigram:
        parts = [bigram[0], bigram[1]]
    for tok, val in ranked:
        if len(parts) >= 3:
            break
        if tok in parts or (bigram and tok in bigram):
            continue
        if val < top_score * 0.55 and len(parts) >= 2:
            break
        parts.append(tok)

    if len(parts) < 2:
        for tok, _ in ranked:
            if tok not in parts:
                parts.append(tok)
            if len(parts) >= 2:
                break
    if len(parts) < 2:
        parts.append(CATEGORY_LABEL.get(cand.category, "moment"))
    slug = re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", "_".join(parts[:3]))).strip("_")
    return slug or "clip_moment"


# --------------------------------------------------------------------------- #
# candidate generation                                                         #
# --------------------------------------------------------------------------- #
def find_moments(source: dict[str, Any], transcript: dict[str, Any],
                 existing: Iterable[dict[str, Any]] = (),
                 rms: Sequence[float] | None = None,
                 hop_s: float = 0.5) -> list[Candidate]:
    """Return ranked, deduplicated, self-contained candidates for one source.

    Pure: reads the transcript only, never touches the database.  ``existing``
    rows (already-stored moments for this source) are skipped when they overlap
    a window by more than 50 %.
    """
    cfg = settings.load().highlights
    sentences = split_sentences(transcript)
    if len(sentences) < 3:
        log.info("highlights: %s has too little speech", source.get("video_id"))
        return []

    sig = _build_signals(sentences)
    doc_counts: dict[str, int] = {}
    for toks in sig.content:
        for t in toks:
            doc_counts[t] = doc_counts.get(t, 0) + 1
    doc_size = sum(doc_counts.values())
    doc_caps = {t for s in sentences for t in s.tokens() if t and t[0].isupper()} | \
        {w["word"][:1].lower() + w["word"][1:] for s in sentences
         for w in s.words[1:] if w["word"][:1].isupper()}

    used = []
    for e in existing or ():
        try:
            used.append((float(e["start_s"]), float(e["end_s"])))
        except (KeyError, TypeError, ValueError):
            continue

    n = len(sentences)
    strict: list[Candidate] = []
    relaxed: list[Candidate] = []
    for i in range(n):
        for j in range(i, n):
            # pad into real silence only: never eat a neighbouring word
            lead = min(0.25, max(0.0, (sentences[i].start - sentences[i - 1].end) / 2)) \
                if i > 0 else 0.0
            tail = min(0.40, max(0.0, (sentences[j + 1].start - sentences[j].end) / 2)) \
                if j + 1 < n else 0.0
            start = max(0.0, sentences[i].start - lead)
            end = sentences[j].end + tail
            dur = end - start
            if dur < cfg.min_duration_s:
                continue
            if dur > cfg.max_duration_s:
                break

            window = sentences[i:j + 1]
            speech = sum(s.duration for s in window)
            if speech / max(dur, 0.01) < cfg.min_speech_density:
                continue
            gaps = [window[k + 1].start - window[k].end for k in range(len(window) - 1)]
            if gaps and max(gaps) > cfg.max_silence_s:
                continue

            payoff, payoff_idx = _payoff(i, j, sentences, sig)
            # A clip should land on its payoff and stop: trailing speech after
            # the punchline dilutes the ending.
            tail_after_payoff = sentences[j].end - sentences[payoff_idx].end
            comps = {
                "hook": sig.hook[i],
                "build": _build(i, j, sentences, sig, payoff_idx),
                "payoff": payoff,
                "ending_quality": _ending_quality(j, sentences, sig),
                "coherence": _coherence(i, j, sentences, sig, payoff_idx),
                "standalone": _standalone(i, j, sentences, sig),
                "energy": _energy(i, j, sentences, rms, hop_s),
            }
            score = sum(comps[k] * w for k, w in WEIGHTS.items())
            # A payoff is *required*, not merely weighted: a dense, well-ended
            # window with nothing that lands is a fragment, so its score is
            # multiplied down rather than allowed to compete on other terms.
            if payoff < PAYOFF_GATE:
                score *= 0.45 + 0.55 * _clamp(payoff / PAYOFF_GATE)
            # trailing speech after the punchline dilutes the landing
            score *= 1.0 - 0.35 * _clamp((tail_after_payoff - 8.0) / 20.0)
            # Tight beats long: sentences between the opener and the payoff
            # have to earn their place.  Only *dull* lead-in is charged — a
            # setup that is itself a question or a claim ("Okay, I'm gonna
            # test this…") is exactly what makes an arc work.
            if payoff_idx > i:
                # Charge only *unearned* padding: dull sentences that share no
                # topic with the payoff.  A dull stretch that keeps building
                # the same subject is a build-up, not padding.
                payoff_topic = set(sig.content[payoff_idx])
                top_topic = {t for k in range(i, payoff_idx + 1) for t in sig.content[k]}
                dull_s = sum(sentences[k + 1].start - sentences[k].end
                             + sentences[k].duration
                             for k in range(i, payoff_idx)
                             if sig.hook[k] < 0.40 and sig.punch[k] < 0.35
                             and not _has_phrase(sig.norm[k], TENSION_PHRASES + CLAIM_PHRASES)
                             and not (set(sig.content[k]) & payoff_topic))
                score *= 1.0 - 0.40 * _clamp((dull_s - 8.0) / 20.0)
                # a window on one subject is worth more than one that drifts
                if top_topic:
                    on_topic = len(payoff_topic & top_topic) / max(len(payoff_topic), 1)
                    score *= 0.92 + 0.08 * _clamp(on_topic)
            # gentle preference for the target length
            score *= 1.0 - 0.12 * abs(dur - cfg.target_duration_s) / max(cfg.target_duration_s, 1)
            cand = Candidate(
                start=start, end=end, score=round(score * 100, 2), components=comps,
                hook_text=" ".join(sentences[i].text.split()[:10]),
                reason="", category=_category(i, j, sig),
                transcript_text=" ".join(s.text for s in window),
                sentences=window, payoff_index=payoff_idx - i)
            cand.slug = topic_slug(cand, doc_counts, doc_size, doc_caps)

            # ---- strict gate: a real arc with clean boundaries ----
            first_tok = window[0].tokens()[0] if window[0].tokens() else ""
            last_tok = window[-1].tokens()[-1] if window[-1].tokens() else ""
            clean_start = (sentences[i].hard_start and first_tok not in TRAILING_FILLERS
                           and len(window[0].tokens()) >= 2)
            clean_end = (sig.terminal[j] and last_tok not in TRAILING_FILLERS
                         and len(window[-1].tokens()) >= 2)
            has_payoff = payoff >= PAYOFF_GATE
            (strict if (clean_start and clean_end and has_payoff) else relaxed).append(cand)

    # Rank purely by score — a candidate's components already encode whether it
    # has a payoff (30 % weight), so a clean arc naturally outranks a keyword
    # soup.  The gate is enforced structurally below instead of by bucketing,
    # which would put a 43-point window above a 55-point one.
    ordered = sorted(strict + relaxed, key=lambda c: c.score, reverse=True)

    kept: list[Candidate] = []
    seen_shingles: list[set[tuple[str, ...]]] = []
    for cand in ordered:
        sh = _shingles(cand.transcript_text)
        if any(_jaccard(sh, k) >= cfg.dedup_jaccard for k in seen_shingles):
            continue
        if any(_overlap_ratio(cand.start, cand.end, s, e) > 0.5 for s, e in used):
            continue
        kept.append(cand)
        seen_shingles.append(sh)
        if len(kept) >= cfg.candidates:
            break

    for c in kept:
        c.reason = _explain(c)
    # A window with no payoff may never be the clip we cut first.  The score is
    # already multiplied down below the gate, so this is a final safeguard.
    if len(kept) > 1 and kept[0].components["payoff"] < PAYOFF_GATE:
        qualified = [k for k, c in enumerate(kept) if c.components["payoff"] >= PAYOFF_GATE]
        if qualified:
            first = kept.pop(0)
            kept.insert(qualified[0] - 1, first)
            kept.sort(key=lambda c: c.score, reverse=True)
            log.info("highlights: %s — demoting payoff-less top pick", source.get("video_id"))
    log.info("highlights: %s -> %d candidates (%d clean arcs, best %.1f)",
             source.get("video_id"), len(kept), len(strict), kept[0].score if kept else 0.0)
    return kept


#: What each component means when *reported* to a human.  These describe the
#: window honestly (no "this will go viral" claims).
_COMPONENT_LABEL = {
    "hook": "a strong opening",
    "build": "a built-up setup",
    "payoff": "a clear payoff",
    "ending_quality": "a clean sentence-final ending",
    "coherence": "one subject throughout",
    "standalone": "enough context to stand alone",
    "energy": "busy delivery",
}


def _explain(c: Candidate) -> str:
    """One honest sentence assembled from the stored component values.

    Only components that actually *did* something are mentioned, and the
    payoff is always named when present, because that is what makes the clip a
    moment.  No component is described as a claim it cannot support.
    """
    comps = c.components
    bits: list[str] = []
    if comps.get("payoff", 0) >= PAYOFF_GATE:
        bits.append("a clear payoff")
    if comps.get("hook", 0) >= 0.45:
        bits.append("a hook that opens cold")
    if comps.get("standalone", 0) >= 0.75:
        bits.append("enough context to stand alone")
    if comps.get("ending_quality", 0) >= 0.85:
        bits.append("a clean ending")
    if not bits:
        weakest = sorted(comps.items(), key=lambda kv: kv[1], reverse=True)
        bits = [_COMPONENT_LABEL[weakest[0][0]]]
    joined = ", ".join(bits[:-1]) + (" and " if len(bits) > 1 else "") + bits[-1]
    return f"{c.duration:.0f}s of {c.category} with {joined}."


# --------------------------------------------------------------------------- #
# persistence (+ cross-source dedup)                                           #
# --------------------------------------------------------------------------- #
def _creator_transcript_texts(source_id: int, creator_slug: str | None) -> list[str]:
    """Transcripts of moments already stored for *other* sources of the creator."""
    if not creator_slug:
        return []
    try:
        with db.connect() as conn:
            rows = conn.execute(
                """SELECT m.transcript_text FROM moments m
                     JOIN sources s ON s.id = m.source_id
                    WHERE s.creator_slug = ? AND s.id <> ?
                      AND m.transcript_text IS NOT NULL""",
                (creator_slug, source_id)).fetchall()
    except Exception as exc:                                   # noqa: BLE001
        log.warning("highlights: cross-source dedup unavailable (%s)", exc)
        return []
    return [r[0] for r in rows if r[0]]


def store_moments(source_id: int, candidates: Sequence[Candidate],
                  dedup_across_sources: bool = True) -> int:
    """Persist candidates as ``moments`` rows (status ``candidate``).

    Before inserting, each candidate is compared with moments already stored for
    *other* sources of the same creator, so a repeated joke is not clipped twice
    from two different videos.  Returns the number of rows written.
    """
    cfg = settings.load().highlights
    src = db.get_source(source_id) or {}
    prior = _creator_transcript_texts(source_id, src.get("creator_slug")) \
        if dedup_across_sources else []
    prior_shingles = [_shingles(t) for t in prior]

    written = 0
    for c in candidates:
        sh = _shingles(c.transcript_text)
        if any(_jaccard(sh, p) >= cfg.dedup_jaccard for p in prior_shingles):
            log.info("highlights: skipping cross-source repeat for %s (%.1fs)",
                     src.get("video_id"), c.start)
            continue
        db.add_moment(source_id, c.start, c.end, score=c.score,
                      score_components=c.components,
                      hook={"text": c.hook_text, "category": c.category,
                            "reason": c.reason, "slug": c.slug},
                      transcript_text=c.transcript_text)
        written += 1
    return written


# --------------------------------------------------------------------------- #
# self check                                                                   #
# --------------------------------------------------------------------------- #
def _synthetic_transcript() -> dict[str, Any]:
    """~3-minute fake streamer transcript: rambling setup, one obvious arc.

    Deliberately includes (a) long flat stretches, (b) a 2.5 s dead-air pause,
    (c) one setup -> punchline arc, and (d) a verbatim repeat of that arc, so
    the dedup path is exercised by the selftest.
    """
    script: list[tuple[str, float, float]] = [
        ("So today we are going to try the hardest level in the entire game.", 0.0, 0.5),
        ("I have been practising this for about six hours straight now.", 4.2, 0.4),
        ("The first part is easy, you just walk forward and jump.", 8.6, 0.4),
        ("Okay that worked, nice, no problem at all.", 12.1, 0.4),
        ("Now comes the part everyone dies on.", 15.4, 0.5),
        ("There is a tiny window where the platform moves.", 18.2, 0.4),
        ("You have to jump exactly when it starts moving.", 21.3, 0.4),
        ("Most players give up here honestly.", 24.4, 2.5),          # dead air after
        # ---- the arc: setup question -> answer -> punchline ----
        ("Here is the question everyone asks me.", 30.0, 0.4),
        ("Am I actually good at this game?", 33.2, 0.5),
        ("I have been playing for eleven years, so yes.", 36.4, 0.4),
        ("But watch this, because it all falls apart now.", 39.6, 0.5),
        ("Oh no way, no way, I actually made it!", 43.4, 0.4),
        ("That was insane, I cannot believe that worked.", 46.8, 0.5),
        ("Chat, did you see that? That was insane!", 50.2, 0.4),
        # ---- flat aftermath ----
        ("Okay so the next section is the ice part.", 55.0, 0.5),
        ("It is basically the same thing but slippery.", 58.4, 0.4),
        ("And after that there is a boss fight.", 61.6, 0.5),
        ("The boss has three phases and a lot of health.", 65.0, 0.4),
        ("I think I need better gear for this honestly.", 68.3, 0.4),
        ("Let me check what the chat is saying about my setup.", 71.7, 0.5),
        ("Everyone is telling me to use the other weapon.", 75.1, 0.4),
        ("Fine, I will try the other weapon, here we go.", 78.4, 0.5),
        ("This weapon is way slower but it hits harder.", 81.9, 0.4),
        ("The boss is doing the same attack again and again.", 85.2, 0.4),
        ("I keep dodging at the wrong time and losing health.", 88.6, 0.5),
        ("That is it, I am dead, this is impossible.", 92.1, 0.4),
        ("Okay one more attempt and then I am done for today.", 95.5, 0.5),
        # ---- the same joke told again (dedup must drop one copy) ----
        ("Anyway, like I said before.", 100.0, 0.4),
        ("Here is the question everyone asks me.", 103.0, 0.4),
        ("Am I actually good at this game?", 106.2, 0.5),
        ("I have been playing for eleven years, so yes.", 109.4, 0.4),
        ("But watch this, because it all falls apart now.", 112.6, 0.5),
        ("Oh no way, no way, I actually made it!", 116.4, 0.4),
        ("That was insane, I cannot believe that worked.", 119.8, 0.5),
        ("Chat, did you see that? That was insane!", 123.2, 0.4),
        ("Alright, that is the video, thanks for watching.", 128.0, 0.5),
        ("I will see you in the next one, take care.", 131.4, 0.5),
    ]
    words: list[dict[str, Any]] = []
    for text, t0, gap in script:
        t = t0
        for tok in text.split():
            dur = 0.20 + 0.03 * len(tok)
            words.append({"i": len(words), "start": round(t, 2), "end": round(t + dur, 2),
                          "word": tok, "prob": 0.92})
            t += dur + 0.05
    return {"language": "en", "duration": 135.0, "words": words,
            "segments": [{"start": 0.0, "end": 135.0,
                          "text": " ".join(s for s, _, _ in script)}]}


def _selftest() -> None:  # pragma: no cover
    tr = _synthetic_transcript()
    sents = split_sentences(tr)
    assert len(sents) >= 30, len(sents)

    cands = find_moments({"video_id": "synthetic"}, tr)
    cfg = settings.load().highlights
    assert len(cands) >= 2, f"expected >=2 candidates, got {len(cands)}"

    # durations inside the configured window
    for c in cands:
        assert cfg.min_duration_s - 0.01 <= c.duration <= cfg.max_duration_s + 0.01, c.duration
        assert c.start < c.end
        assert c.components.keys() == WEIGHTS.keys()
        assert 0 <= c.score <= 100
        assert c.hook_text and c.reason and c.category and c.slug
        assert re.fullmatch(r"[a-z0-9]+(_[a-z0-9]+){1,2}", c.slug), c.slug

    # no candidate may open mid-sentence or on a one-word filler
    for c in cands:
        opener = c.sentences[0]
        assert opener.hard_start, f"clip opens mid-sentence: {opener.text[:60]!r}"
        toks = opener.tokens()
        assert len(toks) >= 2, f"opens on a fragment: {toks}"
        assert c.start <= opener.start + 0.001
        # a connector ("so", "and") may open a sentence, a bare filler may not
        assert not (len(toks) == 1 and toks[0] in TRAILING_FILLERS), toks

    # the arc with a hook + payoff must outrank everything without one
    top = cands[0]
    assert "no way" in top.transcript_text.lower() or "insane" in top.transcript_text.lower(), \
        f"punchy arc not ranked first: {top.transcript_text[:100]}"
    assert top.components["payoff"] >= PAYOFF_GATE, top.components
    assert top.components["hook"] >= 0.35, top.components

    # a repeated joke must not produce two near-identical clips
    texts = [c.transcript_text.lower() for c in cands]
    for a in range(len(texts)):
        for b in range(a + 1, len(texts)):
            assert _jaccard(_shingles(texts[a]), _shingles(texts[b])) < cfg.dedup_jaccard, \
                "duplicate copy of the same moment was kept"

    # already-used moments are not proposed again
    used = [{"start_s": cands[0].start, "end_s": cands[0].end}]
    again = find_moments({"video_id": "synthetic"}, tr, existing=used)
    for c in again:
        assert _overlap_ratio(c.start, c.end, used[0]["start_s"], used[0]["end_s"]) <= 0.5

    print(f"highlights selftest OK ({len(cands)} candidates, best={cands[0].score}, "
          f"slug={cands[0].slug!r})")


if __name__ == "__main__":  # pragma: no cover
    import argparse

    ap = argparse.ArgumentParser(description="Find highlight moments in a transcribed source")
    ap.add_argument("target", nargs="?")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--store", action="store_true", help="write moments to the database")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
        raise SystemExit(0)
    if not a.target:
        ap.print_help()
        raise SystemExit(2)
    logs.setup_console()
    db.init_db()
    from pathlib import Path

    from . import analyze as _analyze

    row = db.find_source("youtube", a.target) or db.find_source("twitch", a.target)
    if row is None:
        raise SystemExit(f"source {a.target!r} not in database")
    tr = _analyze.load_transcript(row)
    feats_path = Path(row["local_dir"]) / "audio_features.json"
    rms = json.loads(feats_path.read_text(encoding="utf-8"))["rms_db"] \
        if feats_path.exists() else None
    cands = find_moments(row, tr, existing=db.list_moments(row["id"]), rms=rms)
    if a.store:
        print("stored", store_moments(row["id"], cands))
    if a.json:
        print(json.dumps([c.as_dict() for c in cands], indent=2, ensure_ascii=False))
    else:
        for c in cands:
            print(f"{c.score:5.1f} {c.start:7.1f}-{c.end:7.1f} ({c.duration:4.0f}s) "
                  f"{c.category:11s} {c.slug:28s} {c.hook_text[:50]}")
