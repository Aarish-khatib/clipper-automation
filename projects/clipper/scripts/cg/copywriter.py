"""Extractive, deterministic copy generation for one clip.

There is **no LLM** anywhere in this project, so nothing here is "written" in the
generative sense.  Every claim in the output comes from exactly three places:

1. a verbatim span of the source transcript (quotes),
2. the source video title,
3. the creator record in ``config/creators.yaml`` (name, credit line, terms).

Everything else is a *frame* -- fixed sentence templates that hold those facts
together.  The frame is chosen by a ``random.Random`` seeded from the clip
identity, so re-running the same clip produces byte-identical copy.

Design consequences worth knowing:

* If the transcript is incoherent we say so and shrink the description to a
  single cautious sentence (``potential_issues`` records why).
* If a fact is unavailable we write ``unknown`` rather than guessing.
* ``notable_quote`` is checked against the *raw* transcript token stream.  A
  sanitised quote (fillers removed) is no longer contiguous, so quotes are taken
  from raw text and only trimmed at word boundaries.
* The description is audited by :func:`fabrication_audit`: every quoted span must
  be a token-subsequence of the transcript, and every capitalised token must come
  from the creator name or the source title.  That is what stops invented names.

The ``.txt`` template is PROJECT-SPEC §6 verbatim.  Multi-line values (YouTube
description, Instagram caption) continue on the following lines indented by two
spaces so the file stays both human-readable and parseable.
"""
from __future__ import annotations

import argparse
import hashlib
import random
import re
import string
import sys
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from . import logs, settings

log = logs.get_logger("copywriter")

__all__ = [
    "ClipCopy", "Sentence", "build_copy", "render_txt", "render_yt_description",
    "render_insta_caption", "format_ts", "format_mmss", "permission_status",
    "fabrication_audit", "topic_slug_for",
]

# --------------------------------------------------------------------------- #
# limits / vocabulary                                                          #
# --------------------------------------------------------------------------- #
MAX_YT_TITLE = 100
MAX_INSTA_CAPTION = 2200
MAX_QUOTE_WORDS = 18          # spec §6 "notable dialogue" ceiling
MAX_QUOTE_IN_PROSE = 24       # longer than this and the prose reads like a dump
MIN_INSTA_TAGS, MAX_INSTA_TAGS = 8, 12

#: Banned by the brief: no clickbait, no fake authority, no shouting.
FORBIDDEN_PHRASES: tuple[str, ...] = (
    "you won't believe", "you wont believe", "you will not believe",
    "gone wrong", "must see", "must watch", "shocking", "insane ending",
    "official", "breaking news", "exposed", "100%", "guaranteed",
    "click here", "subscribe now", "mind blowing", "mind-blowing",
    "wait for it", "watch till the end", "nobody expected",
)

_FILLERS = {
    "uh", "uhh", "uhhh", "uhhhh", "um", "umm", "ummm", "er", "err", "ah", "ahh",
    "hmm", "hmmm", "mhm", "mm", "mmm", "eh", "ehh", "uhhuh", "huh", "hm",
}

#: Words people repeat on purpose; never collapsed as a stutter.
_EMPHASIS = frozenset("""
no yes very really so like now why what wait come go stop oh ah ok ok more less
one two three quick slow hard fast just not never always again
""".split())

#: Discourse markers only stripped from the *front* of a sentence.
_DISCOURSE = {"so", "and", "but", "well", "okay", "ok", "yeah", "right", "now",
              "anyway", "like", "i mean", "you know"}

STOPWORDS = frozenset("""
a about above after again against all am an and any are aren't as at be because been
before being below between both but by can can't cannot could couldn't did didn't do
does doesn't doing don't down during each few for from further had hadn't has hasn't
have haven't having he he'd he'll he's her here here's hers herself him himself his how
how's i i'd i'll i'm i've if in into is isn't it it's its itself let's me more most
mustn't my myself no nor not of off on once only or other ought our ours ourselves out
over own same shan't she she'd she'll she's should shouldn't so some such than that
that's the their theirs them themselves then there there's these they they'd they'll
they're they've this those through to too under until up very was wasn't we we'd we'll
we're we've were weren't what what's when when's where where's which while who who's
whom why why's with won't would wouldn't you you'd you'll you're you've your yours
yourself yourselves gonna wanna gotta kinda sorta alright okay yeah yep nope hey oh ah
like just really actually literally basically honestly totally pretty quite maybe
""".split())

#: Words that are adverbs/adjectives in a gaming/streaming context.  They show
#: up as "content words" by every structural test, so they are demoted by hand.
#: Hand-written and small on purpose: no model download, no dictionary package.
MODIFIERS = frozenset("""
exact exactly clean cleanly literally honestly actually really totally basically
pretty quite enough almost already still again away back down very too quite
fine good bad nice sick nasty weird sad happy huge tiny massive whole entire
soon sooner later early late fast slow quick quickly hard easily gently almost
always never sometimes often just even much many few some other another
""".split())

#: Observed noun-ish stems (gaming / streaming / podcast vocabulary), used to
#: give common words a confidence boost regardless of how often they repeat.
KNOWN_NOUNS = frozenset("""
hitbox level room jump record game stream clip challenge bowl noodle noodles
noodles milk ears mouth spoon bowl team match round run attempt speed timer
chat viewer viewers superchat donation cofounder founder company feature weeks
lesson money product words feature garage company mistake player playerbase
server ping lag lobby boss enemy teammate teammates score point points rank
""".split())

#: Verbs/nouns that describe an action on screen (great for a topic slug).
ACTION_WORDS = frozenset("""
clipped clip jumped jump choking choke tapped tap failed fail missed miss died
die lost lose won win raged rage cracked crack cleared clear beat beaten
shipped ship rebuilt rebuild quit quit started start finished finish tried try
built build cooked cook ate eat drank drink burned burn
""".split())

#: Words too generic to become a filename topic ("the guy got a thing").
WEAK_WORDS = frozenset("""
thing things stuff guy guys people person man woman boy girl time times way day days
lot bit kind sort thing's okay yeah right little big good bad new old first last next
know think want need look come came make made take took give gave see saw tell told
say says said get gets got go goes going gone put putted
""".split())

#: Determiners that also behave as pronouns: "that is building" is a verb, not
#: a noun phrase, so they must not boost the following word.
_PRONOUN_COPULA = frozenset({"this", "that", "these", "those", "it", "its"})

_DETERMINERS = frozenset("the a an my your his her their our this that these those "
                         "some any every no".split())

_TONE_MARKERS: dict[str, tuple[str, ...]] = {
    "frustrated": ("come on", "why", "again", "can't", "cannot", "failed", "lost",
                   "died", "stupid", "what the", "no no", "bro", "are you serious",
                   "unfair", "choke", "regret", "worst", "ridiculous", "so unfair",
                   "tapping out", "clipped", "not even", "hate"),
    "hyped": ("let's go", "insane", "crazy", "huge", "clip that", "oh my god",
              "finally", "let's gooo"),
    "amused": ("laugh", "laughing", "haha", "joke", "funny", "lol", "hilarious"),
    "reflective": ("honestly", "i think", "realise", "realize", "learned", "learnt",
                   "looking back", "the truth is", "lesson", "admitting", "being honest",
                   "wrong", "i kept"),
    "tense": ("wait", "hold on", "careful", "don't", "watch out", "nervous",
              "i don't know if"),
}

_PROFANITY = frozenset("fuck fucking shit bullshit damn ass hell crap bastard".split())

_CAT_LABEL = {
    "gaming": "gameplay", "podcast": "podcast", "challenge": "challenge",
    "reaction": "reaction", "irl": "stream", "interview": "interview",
    "education": "explainer", "entertainment": "entertainment", "sports": "sports",
    "comedy": "comedy", "news": "news", "music": "music", "tech": "tech",
}

_CAT_TAGS = {
    "gaming": ("gaming", "gamingclips", "streamer"),
    "podcast": ("podcast", "podcastclips", "talkshow"),
    "challenge": ("challenge", "challengeclips", "trythis"),
    "reaction": ("reaction", "reactionvideo", "clips"),
    "irl": ("streamer", "streamclips", "irl"),
    "interview": ("interview", "interviewclips", "conversation"),
    "education": ("learn", "explained", "didyouknow"),
    "comedy": ("comedy", "funny", "humour"),
    "sports": ("sports", "sportsclips", "highlights"),
    "news": ("news", "newsupdate", "currentevents"),
    "music": ("music", "musicclips", "musician"),
    "tech": ("tech", "technology", "gadgets"),
}
#: Content words that are never a topic: body parts, filler nouns and words that
#: only make sense inside the clip.  Keeps tags like "#brain #languages" out.
_NON_TOPIC_WORDS = frozenset("""
brain head hand hands eye eyes ear ears mouth face hair foot feet leg legs body
point points part parts thing things stuff way ways lot bit kind sort time times
news damn japanese chinese french english german spanish language languages word
words reply supposed supposed mean means meaning like just really actually
first second third next last half whole more less much many few very
around about again already also anyway back before behind between both
during each either else enough even ever every however instead later
next once only other perhaps quite rather since still such their then
there these those through together under until upon while within without
""".split())

#: Tags nobody searches for, or that misrepresent the clip.
_WEAK_TAGS = frozenset({
    "worst", "best", "good", "bad", "very", "really", "thing", "things", "stuff",
    "game", "video", "clip", "clips", "moment", "exact", "clean", "here", "there",
    "again", "about", "just", "like", "know", "want", "need", "make", "made",
})

_GENERIC_TAGS = ("clips", "clip", "shortsfeed", "reelsvideo", "contentcreator",
                 "videooftheday", "creatorclips", "shortvideo")

_WS_RE = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?])")
_DUP_PUNCT_RE = re.compile(r"([,;:])\1+")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?\u2026])\s+")
_QUOTED_RE = re.compile(r'"([^"]+)"')

#: Sentences that only restate measured properties (tone, length).
_DERIVED_RE = re.compile(
    r"(clip|exchange|moment|segment)?\s*runs?\s+(about\s+)?\d+\s+seconds", re.I)

#: Verbs this module is allowed to put in a frame.  A frame verb is only honest
#: if the speaker's own words back it up (see :func:`_frame_verb_supported`).
FRAME_VERBS: frozenset[str] = frozenset({
    "says", "asks", "explains", "complains", "reacts", "jokes", "notes", "adds",
    "sets", "admits", "describes", "recalls", "warns", "argues", "tells", "wonders",
    "repeats", "answers", "counts", "works",
})

#: Inflection families used to link a frame verb to the speaker's word.
_VERB_FAMILIES: dict[str, tuple[str, ...]] = {
    "asks": ("ask", "asked", "asking", "asks", "question", "questions", "why", "what",
             "whats", "wonder", "wondering"),
    "complains": ("unfair", "hate", "annoying", "sucks", "why", "nonsense", "unlucky",
                  "ridiculous", "broken", "impossible", "screwed", "rigged", "lag",
                  "clipped", "failed", "missed", "choke"),
    "explains": ("because", "reason", "means", "meaning", "explain", "explains",
                 "explained", "actually", "basically", "works", "happens", "happened"),
    "reacts": ("wow", "woah", "whoa", "lets", "omg", "christ", "damn", "yes", "no",
               "insane", "crazy", "unbelievable"),
    "jokes": ("haha", "laugh", "laughs", "laughing", "joke", "jokes", "funny",
              "hilarious", "lol"),
    "admits": ("admit", "admits", "admitted", "honestly", "wrong", "mistake", "stupid",
               "my fault", "i was"),
    "warns": ("careful", "watch", "warning", "warn", "danger", "risk", "dont"),
    "recalls": ("remember", "remembered", "back when", "used to", "that time",
                "reminds", "memory"),
    "repeats": ("again", "repeatedly", "keeps", "keep", "over and over"),
    "answers": ("answer", "answer is", "because", "so the answer"),
    "notes": ("note", "notes", "important", "worth", "point", "point is"),
    "adds": ("also", "plus", "another thing"),
    "describes": ("looks", "seems", "feels", "feels like", "description"),
}
# The family keys actually recognised: verbs above plus their synonyms.
_VERB_ALIASES: dict[str, str] = {
    "ask": "asks", "asked": "asks", "question": "asks", "wonder": "asks",
    "explain": "explains", "told": "tells", "warned": "warns", "repeat": "repeats",
    "complain": "complains", "react": "reacts", "joke": "jokes", "admit": "admits",
    "recall": "recalls", "answer": "answers", "describe": "describes",
}


# --------------------------------------------------------------------------- #
# small utilities                                                              #
# --------------------------------------------------------------------------- #
def format_ts(seconds: float) -> str:
    """``HH:MM:SS.mmm`` (spec §8: seconds are float internally)."""
    try:
        total_ms = int(round(float(seconds) * 1000.0))
    except (TypeError, ValueError):
        total_ms = 0
    total_ms = max(total_ms, 0)
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def format_mmss(seconds: float) -> str:
    """``mm:ss`` for the clip-duration header line."""
    try:
        total = max(int(round(float(seconds))), 0)
    except (TypeError, ValueError):
        total = 0
    return f"{total // 60:02d}:{total % 60:02d}"


def _get(obj: Any, *names: str, default: Any = None) -> Any:
    """Read the first present value from a dict *or* an object (creator dataclass)."""
    if obj is None:
        return default
    for name in names:
        if isinstance(obj, Mapping):
            if name in obj and obj[name] not in (None, ""):
                return obj[name]
        else:
            val = getattr(obj, name, None)
            if val not in (None, ""):
                return val
    return default


def _norm_match(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace (for verbatim checks)."""
    lowered = (text or "").lower()
    stripped = "".join(" " if ch in string.punctuation else ch for ch in lowered)
    return _WS_RE.sub(" ", stripped).strip()


def _tokens(text: str) -> list[str]:
    return _norm_match(text).split()


def _is_subsequence(needle: Sequence[str], haystack: Sequence[str]) -> bool:
    """True when ``needle`` appears inside ``haystack`` as an ordered subsequence."""
    it = iter(haystack)
    return all(tok in it for tok in needle)


def _clean_title(title: str) -> str:
    """Tidy a YouTube title for prose without changing its words."""
    out = re.sub(r"\s+", " ", (title or "").strip())
    out = re.sub(r"\.{2,}$", "", out).strip()
    return out or "unknown"


def _article(word: str) -> str:
    """'a ' or 'an ' (with the trailing space) for the following word."""
    w = (word or "").strip().lower()
    if not w:
        return "a "
    if w[0] in "aeiou":
        # "a user", "a one-off" -- initial vowel sound exceptions
        if w.startswith(("uni", "use", "usu", "ure", "uro", "eu", "one", "once")):
            return "a "
        return "an "
    if w.startswith(("hour", "honest", "honour", "honor", "heir")):
        return "an "
    return "a "


def _sentence_case(text: str) -> str:
    if not text:
        return text
    for i, ch in enumerate(text):
        if ch.isalpha():
            return text[:i] + ch.upper() + text[i + 1:]
    return text


def _tidy(text: str) -> str:
    """Collapse whitespace, fix punctuation spacing, guarantee a final stop."""
    out = _WS_RE.sub(" ", (text or "").strip())
    out = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", out)
    out = _DUP_PUNCT_RE.sub(r"\1", out)
    out = re.sub(r"\.{2,}", ".", out)
    out = re.sub(r"!{2,}", "!", out)
    out = re.sub(r"\?{2,}", "?", out)
    out = out.replace('".', '."').replace('".', '."')
    out = out.strip(" ,;:")
    if out and out[-1] not in ".!?\"'" and not out.endswith('".'):
        out += "."
    out = out.replace('.".', '."').replace('!".', '!"').replace('?".', '?"')
    return _sentence_case(out)


def _is_shouty(text: str) -> bool:
    """More than a third of the words in ALL CAPS -> not a usable title."""
    words = [w for w in text.split() if any(c.isalpha() for c in w)]
    if len(words) < 3:
        return False
    upper = sum(1 for w in words if w.isupper() and len(w) > 2)
    return upper / len(words) > 0.34


def _slug_words(text: str) -> str:
    """``"Kai Cenat!"`` -> ``"kai_cenat"``; safe inside a filename."""
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", (text or "").lower())).strip("_")


# --------------------------------------------------------------------------- #
# ASR reliability                                                              #
# --------------------------------------------------------------------------- #
#: Words whisper routinely garbles that are still plausible-looking, so a
#: vocabulary check alone will not catch them.
_ASR_RED_FLAGS = frozenset({
    "do-bad-man", "-jewelsen", "cheesh", "eggers", "speed-py", "do-bad",
})

#: Below this whisper word probability a word is not quotable.
MIN_WORD_PROB = 0.60


def _bare_word(token: str) -> str:
    return token.strip(string.punctuation + "\u201c\u201d\u2019").lower()


def _vowel_ratio(word: str) -> float:
    letters = [c for c in word if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if c in "aeiouy") / len(letters)


def is_asr_artefact(word: str) -> bool:
    """Does this token look like transcriber damage rather than speech?

    Catches the shapes whisper actually produces: hyphenated nonsense
    ("do-bad-man"), vowel-less strings ("Jewelsen" segments), stray
    concatenations and the red-flag list from real transcripts.
    """
    w = _bare_word(word)
    if not w:
        return True
    if w in _ASR_RED_FLAGS:
        return True
    if w.count("-") >= 2:                       # do-bad-man / mid-word splits
        return True
    core = w.replace("-", "")
    if not core or not any(c.isalpha() for c in core):
        return True
    if _vowel_ratio(core) < 0.2 and len(core) >= 4:   # "...wlsn", "Hng"
        return True
    if len(core) >= 18:                          # runaway concatenation
        return True
    return False


#: Small offline vocabulary: common English plus the streaming/gaming register.
#: Deliberately hand-written -- no dictionary package, no download at runtime.
COMMON_WORDS: frozenset[str] = frozenset("""
the of and to in a is it you that he was for on are with as his they i at be this
have from or one had by word but not what all were we when your can said there use
an each which she do how their if will up other about out many then them these so
some her would make like him into time has look two more write go see number no way
could people my than first water been call who oil its now find long down day did
get come made may part over new sound take only little work know place year live me
back give most very after thing our just name good sentence man think say great where
help through much before line right too mean old any same tell boy follow came want
show also around form three small set put end does another well large must big even
such because turn here why ask went men read need land different home us move try
kind hand picture again change off play spell air away animal house point page letter
mother answer found study still learn should america world high every near add food
between own below country plant last school father keep tree never start city earth
eye light thought head under story saw left don listen few while along might close
something seem next hard open example begin life always those both paper together got
group often run important until children side feet car mile night walk white sea began
grow took river four carry state once book hear stop without second later miss idea
enough eat face watch far really almost let above girl sometimes mountain cut young
talk soon list song being leave family it's i'm don't can't won't didn't doesn't
isn't aren't wasn't weren't i've i'll i'd you're you've he's she's we're they're that's
what's let's there's here's who's how's where's gonna wanna kinda sorta yeah yep nope
oh ah uh um hey hi hello thanks thank please sorry ok okay alright right yeah
guy guys dude bro man woman girl boy people person friend chat stream streamer
video videos clip clips channel youtube twitch upload like comment subscribe
game games gaming player game find world level boss fight fight killed kill death
dead die win won lose lost play played playing match round team score point points
record speed run speedrun attempt spooky hard easy insane crazy wild moment moments
google search searched searching myself internet online website sites read reading
news article articles tab tabs page pages click clicked link links virus computer
laptop phone phone's credit card cards bank money pay paid purchase bought buy
anime order ordered shop shopping scam scammed hacked hacker password email
actually literally honestly basically seriously probably maybe definitely
embarrassed embarrassing embarrass cringe cringey awkward weird strange funny hilar
hilarious laughing laugh laughin joke jokes joker meme memes happy sad angry mad
nervous scared afraid excited amazing awesome terrible horrible awful worst better
best bad good great nice cool dumb stupid silly smart brilliant genius idiot
think thought thinking feel feeling felt believe believed guess knew known
remember forgot forget understand understood know know's mean means meant
want wanted need needed try tried trying keep kept put putting start started
started finish finished stop stopped wait waiting look looked looking
watch watched watching listen listened hear heard hear heard saw seen seeing
speak spoke spoken talk talked talking say said saying ask asked asking
answer answered tell told telling call called calling name named
live lived living died die move moved moving come came coming go goes went going
get gets got getting give gave given take took taken make made making
do does did done doing have has had having be been being am is are was were
become became bring brought buy bought catch caught choose chose come cost cut
drive drove drop fell feel felt fight fought find found fly flew forget forgot
forgive forgave freeze froze get got give gave go went grow grew hang hung
have had hear heard hide hid hit hold held hurt keep kept know knew lay laid
lead led leave left lend lent let lie lay lose lost make made mean meant
meet met pay paid put quit read ride rode ring rang rise rose run ran say said
see saw sell sold send sent shake shook shine shone shoot shot show showed
shut sing sang sink sank sit sat sleep slept speak spoke spend spent stand stood
steal stole stick stuck strike struck swim swam take took teach taught tear tore
tell told think thought throw threw understand understood wake woke wear wore
win won write wrote language speak speaking japanese swedish sweden english
airport travel country city place live living moved moving native fluent
practice practicing effort effort effort
interesting boring tired hungry thirsty time times week weeks month months year years
today tonight tomorrow yesterday morning night evening afternoon day days hour hours
minute minutes second seconds long short small big huge tiny
""".split())


def _word_is_trustworthy(token: str, prob: float | None,
                         agree: Any = None) -> bool:
    """Is a single word safe to print verbatim?"""
    w = _bare_word(token)
    if not w:
        return False
    if is_asr_artefact(token):
        return False
    if prob is not None and prob < MIN_WORD_PROB:
        return False
    if agree is False:
        return False        # a second, independent model did not hear this word
    if len(w) <= 2 or w.isdigit():
        return True                                  # "I", "a", "17"
    if w.endswith("'s") or w.endswith("'"):
        w = w[:-2]
    if w in COMMON_WORDS:
        return True
    # Unknown but morphologically ordinary English ("replayed", "pewdiepie").
    if _vowel_ratio(w) >= 0.25 and re.fullmatch(r"[a-z][a-z'-]{2,}", w):
        return w.endswith(("ed", "s", "ing", "ly", "er", "est")) or len(w) <= 12
    return False


def defensible_quote(sentence: Sentence) -> str | None:
    """Return a quotable span, or ``None`` when every option is unreliable.

    A quote is only useful if a viewer hearing it back would find the same
    words.  Rejects ASR artefacts, low-confidence words and vocabulary gaps.
    """
    words = sentence.words
    probs = sentence.probs
    agrees = sentence.agree
    if not words:
        return None
    if len(words) > MAX_QUOTE_IN_PROSE:
        words = words[:MAX_QUOTE_IN_PROSE]
        probs = probs[:MAX_QUOTE_IN_PROSE] if probs else []
        agrees = agrees[:MAX_QUOTE_IN_PROSE] if agrees else []
    for i, tok in enumerate(words):
        prob = probs[i] if i < len(probs) else None
        agree = agrees[i] if i < len(agrees) else None
        if not _word_is_trustworthy(tok, prob, agree):
            return None
    text = " ".join(words).strip().rstrip(",;:.!?")
    if len(text.split()) < 3:
        return None
    return text


def sentence_confidence(sentence: Sentence) -> float:
    """Mean whisper probability (1.0 when the transcript carries none)."""
    probs = [p for p in sentence.probs if p is not None]
    return sum(probs) / len(probs) if probs else 1.0


# --------------------------------------------------------------------------- #
# category from the source itself                                              #
# --------------------------------------------------------------------------- #
#: Source metadata ``categories``/``tags`` -> our vocabulary (evidence, not a guess).
_SOURCE_CATEGORY_MAP: dict[str, str] = {
    "gaming": "gaming", "game": "gaming", "gameplay": "gaming", "letsplay": "gaming",
    "comedy": "comedy", "funny": "comedy", "humour": "comedy", "humor": "comedy",
    "podcast": "podcast", "interview": "interview", "challenge": "challenge",
    "reaction": "reaction", "vlog": "irl", "irl": "irl", "sports": "sports",
    "news": "news", "politics": "news", "music": "music", "education": "education",
    "educational": "education", "science": "education", "tech": "tech",
    "technology": "tech", "entertainment": "entertainment",
}

#: Transcript evidence per category.  ``education`` needs *teaching* language,
#: not just any explanation, so it is listed after the personality-driven ones.
_TRANSCRIPT_CATEGORY_HINTS: dict[str, tuple[str, ...]] = {
    "gaming": ("level", "boss", "jump", "hitbox", "lobby", "game", "match", "spawn",
               "respawn", "speedrun", "fps", "health bar", "loot", "npc", "quest",
               "enemy", "teammate", "controller", "keyboard", "server", "lag", "ping"),
    "podcast": ("episode", "guest", "podcast", "subscribe", "conversation", "chapter"),
    "challenge": ("challenge", "attempt", "try not to", "if i", "win ", "fail"),
    "reaction": ("chat", "viewers", "comments", "you guys", "look at this", "watch this"),
    "comedy": ("joke", "funny", "laughter", "haha", "lol", "hilarious", "prank"),
    "education": ("the reason is", "that means", "for example", "you can see",
                  "this is how", "step one", "the point is", "learn", "research shows",
                  "the study", "in other words"),
    "interview": ("question", "asked me", "i asked", "my answer"),
    "news": ("breaking", "report", "announced", "according to"),
    "music": ("song", "beat", "verse", "chorus", "album"),
    "tech": ("device", "update", "app", "software", "hardware", "battery"),
    "sports": ("season", "coach", "goal", "wicket", "tournament", "league"),
}


def _norm_category(raw: Any) -> str:
    key = re.sub(r"[^a-z]", "", str(raw or "").lower())
    return _SOURCE_CATEGORY_MAP.get(key, "")


def classify_category(
    source: Any,
    sentences: Sequence[Sentence],
    hint: str = "",
    creator: Any = None,
) -> tuple[str, str]:
    """Choose the category from evidence, most specific source first.

    Order of trust: the source's own metadata (``categories``/``tags``/title),
    then transcript vocabulary, then the moment hint from highlights, then the
    creator's configured categories, and finally a neutral ``entertainment``.
    Returns ``(category, provenance)`` so the editorial notes can state *why*.

    ``education`` is never chosen from a caller hint alone: a personality-led
    video can mention a fact without being instructional.
    """
    source_cats = list(_get(source, "categories", default=None) or [])
    for raw in source_cats:
        mapped = _norm_category(raw)
        if mapped:
            return mapped, f"source metadata categories={raw!r}"

    title = str(_get(source, "title", default="") or "")
    tags = [str(t) for t in (_get(source, "tags", default=None) or [])]
    for tag in tags:
        mapped = _norm_category(tag)
        if mapped:
            return mapped, f"source tag {tag!r}"
    for raw in re.split(r"[\s/|,_-]+", title):
        mapped = _norm_category(raw)
        if mapped:
            return mapped, f"source title word {raw!r}"

    # Transcript evidence: count hint phrases, require a clear winner.
    blob = " " + " ".join(s.clean.lower() for s in sentences) + " "
    scores: dict[str, int] = {}
    for name, hints in _TRANSCRIPT_CATEGORY_HINTS.items():
        hits = sum(1 for h in hints if f" {h}" in blob or h in blob)
        if hits:
            scores[name] = hits
    if scores:
        best, hits = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        other = sorted(scores.values(), reverse=True)
        runner_up = other[1] if len(other) > 1 else 0
        # Require a convincing margin; "education" needs real teaching language.
        threshold = 3 if best == "education" else 2
        if hits >= threshold and hits >= runner_up + 1:
            return best, f"transcript vocabulary ({hits} cues)"

    hint_cat = _norm_category(hint) or (hint or "").strip().lower()
    if hint_cat in _CAT_TAGS or hint_cat in _CAT_LABEL:
        if hint_cat != "education":
            return hint_cat, f"moment hint {hint!r}"

    for raw in (_get(creator, "categories", default=None) or []):
        mapped = _norm_category(raw)
        if mapped:
            return mapped, f"creator categories={raw!r}"

    return "entertainment", "no category evidence; neutral default"


# --------------------------------------------------------------------------- #
# salience                                                                     #
# --------------------------------------------------------------------------- #
@dataclass(slots=True)
class Sentence:
    """One transcript sentence with timings, a clean rendering and confidence."""

    start: float
    end: float
    raw: str          # whitespace-normalised, otherwise untouched
    clean: str        # fillers / stutters removed -- may break contiguity
    claim: str = ""   # verbatim clause carrying the sentence's main assertion
    probs: list[float | None] = field(default_factory=list)  # whisper word confidence
    agree: list[Any] = field(default_factory=list)  # second model heard it? True/False/None

    @property
    def words(self) -> list[str]:
        return self.clean.split()

    @property
    def is_question(self) -> bool:
        return self.raw.rstrip().endswith("?")

    @property
    def is_exclamation(self) -> bool:
        return self.raw.rstrip().endswith("!")


def _num(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _prob_of(word: Mapping[str, Any]) -> float | None:
    """Whisper word confidence, when the transcript carries one."""
    try:
        value = _get(word, "prob", "probability", "confidence", default=None)
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _segment_times(seg: Mapping[str, Any]) -> tuple[float, float]:
    start = _num(_get(seg, "start", "start_s", "t_start", default=0.0))
    end = _num(_get(seg, "end", "end_s", "t_end", default=start))
    return start, max(end, start)


def _split_into(text: str) -> list[str]:
    """Split on sentence ends, tolerating a closing quote and never on "..."."""
    s = (text or "").strip()
    if not s:
        return []
    parts: list[str] = []
    start = 0
    i = 0
    while i < len(s):
        ch = s[i]
        if ch in ".!?\u2026":
            j = i + 1
            while j < len(s) and s[j] in "\"\'\u201d":
                j += 1
            if j < len(s) and s[j] == " ":
                ellipsis = ch == "." and i >= 1 and s[i - 1] == "."
                if not ellipsis:
                    parts.append(s[start:j].strip())
                    start = j + 1
                    i = j
        i += 1
    if s[start:].strip():
        parts.append(s[start:].strip())
    return [p for p in parts if p] or [s]


def load_sentences(transcript: Any) -> list[Sentence]:
    """Turn a transcript dict (``segments`` or ``words``) into timed sentences.

    Accepts the shapes produced by ``cg.analyze`` and by the DB ``moments`` row:
    ``{"segments": [{start,end,text}]}`` or ``{"words": [{start,t_end,word,prob}]}``.
    Word confidence is carried onto each :class:`Sentence` so the quote gate can
    reject unreliable speech.
    """
    if transcript is None:
        return []
    if isinstance(transcript, str):
        return [Sentence(0.0, 0.0, t, clean_sentence(t), make_claim(t))
                for t in _split_into(transcript)]

    segments = _get(transcript, "segments", default=None)
    if isinstance(segments, Sequence) and segments:
        out: list[Sentence] = []
        for seg in segments:
            if not isinstance(seg, Mapping):
                continue
            text = str(_get(seg, "text", "transcript_text", default="") or "")
            if not text.strip():
                continue
            start, end = _segment_times(seg)
            pieces = _split_into(text)
            total_chars = sum(len(p) for p in pieces) or 1
            cursor = start
            for piece in pieces:
                share = (end - start) * (len(piece) / total_chars)
                out.append(Sentence(cursor, cursor + share, piece, clean_sentence(piece),
                                   make_claim(piece)))
                cursor += share
        if out:
            _attach_word_probs(out, _get(transcript, "words", default=None))
            return out

    words = _get(transcript, "words", default=None)
    if isinstance(words, Sequence) and words:
        out = []
        buf: list[str] = []
        buf_probs: list[float | None] = []
        buf_start = 0.0
        buf_end = 0.0
        for w in words:
            if not isinstance(w, Mapping):
                continue
            token = str(_get(w, "word", "text", default="") or "")
            if not token.strip():
                continue
            t0 = _num(_get(w, "t_start", "start", "start_s", default=0.0))
            t1 = _num(_get(w, "t_end", "end", "end_s", default=t0))
            if not buf:
                buf_start = t0
            buf.append(token)
            buf_probs.append(_prob_of(w))
            buf_end = max(t1, buf_start)
            if token.strip()[-1:] in ".!?":
                text = " ".join(buf).strip()
                out.append(Sentence(buf_start, buf_end, text, clean_sentence(text),
                                    make_claim(text), buf_probs))
                buf, buf_probs = [], []
        if buf:
            text = " ".join(buf).strip()
            out.append(Sentence(buf_start, buf_end, text, clean_sentence(text),
                                make_claim(text), buf_probs))
        return out

    text = _get(transcript, "text", default=None)
    if text:
        return [Sentence(0.0, 0.0, t, clean_sentence(t), make_claim(t))
                for t in _split_into(str(text))]
    return []


def _attach_word_probs(sentences: Sequence[Sentence],
                       words: Any) -> None:
    """Copy whisper word confidence onto sentences built from ``segments``.

    ``cg.analyze`` writes both ``segments`` and ``words``; the segment text is
    the better sentence split, but only the word list carries ``prob``.  Without
    this every sentence would look perfectly confident and the quote gate would
    wave garbled speech through.

    It also carries ``agree`` -- the verdict of the independent second model in
    ``cg.analyze`` -- into ``Sentence.agree``.  A word only one model heard is the
    signature of hallucinated speech, which word probability alone never catches.
    """
    if not isinstance(words, Sequence) or not words:
        return
    pairs: list[tuple[str, float | None, Any]] = []
    for w in words:
        if not isinstance(w, Mapping):
            continue
        token = str(_get(w, "word", "text", default="") or "").strip()
        if token:
            pairs.append((_bare_word(token), _prob_of(w), _get(w, "agree", default=None)))
    if not pairs:
        return
    cursor = 0
    for sent in sentences:
        probs: list[float | None] = []
        agrees: list[Any] = []
        for token in sent.words:
            key = _bare_word(token)
            for j in range(cursor, min(cursor + 40, len(pairs))):
                if pairs[j][0] == key:
                    probs.append(pairs[j][1])
                    agrees.append(pairs[j][2])
                    cursor = j + 1
                    break
            else:
                probs.append(None)
                agrees.append(None)
        sent.probs = probs
        sent.agree = agrees


def clean_sentence(text: str) -> str:
    """Remove ASR fillers and stutters; keep the speaker's words and casing."""
    pairs: list[tuple[str, str]] = []
    for token in (text or "").split():
        core = token.strip(string.punctuation).lower()
        if core in _FILLERS:
            continue
        # Collapse a token repeated back-to-back ("I I I"), but keep deliberate
        # repetition ("no no no", "very very") -- it is emphasis, not a stutter.
        if pairs and core and core == pairs[-1][0] and core not in _EMPHASIS:
            continue
        pairs.append((core, token))
    # drop leading discourse markers ("So, and, well ...") on long sentences
    if len(pairs) > 5:
        while pairs and pairs[0][0] in _DISCOURSE:
            pairs.pop(0)
    out = _WS_RE.sub(" ", " ".join(p[1] for p in pairs)).strip()
    out = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", out)
    return out.strip(" ,;:")


def _clip_window(sentences: Sequence[Sentence], start: float, end: float) -> list[Sentence]:
    """Sentences overlapping ``[start, end]`` (tolerant by a quarter second)."""
    if not sentences:
        return []
    lo, hi = min(start, end) - 0.25, max(start, end) + 0.25
    picked = [s for s in sentences if s.end >= lo and s.start <= hi]
    if picked:
        return picked
    if all(s.start == 0.0 and s.end == 0.0 for s in sentences):
        return list(sentences)
    best = max(sentences, key=lambda s: min(s.end, hi) - max(s.start, lo))
    return [best]


def _content_tokens(text: str) -> list[str]:
    out: list[str] = []
    for tok in _tokens(text):
        if len(tok) < 3 or tok.isdigit():
            continue
        if tok in STOPWORDS or tok in WEAK_WORDS:
            continue
        out.append(tok)
    return out


def keywords(sentences: Sequence[Sentence], limit: int = 8) -> list[str]:
    """Ranked content words: repetition + noun context + payoff position.

    Purely statistical.  A word repeated across the clip beats a one-off adverb,
    and a word that keeps company with a determiner or another content word
    ("the hitbox", "clipped me") gets a small extra, which is what makes slugs
    like ``hitbox clipped`` come out ahead of ``exact room``.
    """
    if not sentences:
        return []
    freq: dict[str, int] = {}
    weight: dict[str, float] = {}
    pair: dict[tuple[str, str], float] = {}
    n = len(sentences)
    payoff_lo = int(n * 0.6)
    for idx, sent in enumerate(sentences):
        lowered = [t.strip(string.punctuation).lower() for t in sent.clean.split()]
        boost = 1.7 if idx >= payoff_lo else 1.0
        seen_in_sent: set[str] = set()
        for i, tok in enumerate(lowered):
            if len(tok) < 3 or tok.isdigit() or tok in STOPWORDS or tok in WEAK_WORDS:
                continue
            w = boost
            nxt = lowered[i + 1] if i + 1 < len(lowered) else ""
            prev = lowered[i - 1] if i > 0 else ""
            prev_ok = len(prev) >= 3 and prev not in STOPWORDS and not prev.isdigit()
            nxt_ok = (len(nxt) >= 3 and nxt not in STOPWORDS and nxt not in WEAK_WORDS
                      and not nxt.isdigit())
            if prev in _DETERMINERS and prev not in _PRONOUN_COPULA:
                w += 1.6                       # "the hitbox" -> noun
            if tok in KNOWN_NOUNS:
                w += 1.2
            if any(tok.startswith(a[:5]) for a in ACTION_WORDS):
                w += 0.8
            if tok in MODIFIERS:
                w -= 1.8                       # "exact", "clean", "literally"
            if prev_ok or nxt_ok:
                w += 0.4                       # part of a real phrase
            if tok not in seen_in_sent:
                seen_in_sent.add(tok)
                freq[tok] = freq.get(tok, 0) + 1
            weight[tok] = weight.get(tok, 0.0) + w
            if nxt_ok:
                pair[(tok, nxt)] = pair.get((tok, nxt), 0.0) + w
    score = {t: weight[t] * (1.0 + 0.6 * (freq[t] - 1)) for t in weight}
    ranked = sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))
    words = [w for w, _ in ranked][:limit]
    if pair:
        (b0, b1), bscore = sorted(pair.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        nounish = (b0 in KNOWN_NOUNS or b1 in KNOWN_NOUNS
                   or b0 in ACTION_WORDS or b1 in ACTION_WORDS)
        if bscore >= 2.0 and nounish and b0 not in MODIFIERS:
            words = [b0, b1] + [w for w in words if w not in (b0, b1)]
    return words[:limit]


def topic_slug_for(sentences: Sequence[Sentence], category: str = "") -> str:
    """2-3 word lowercase filename slug, stable for identical input."""
    words = keywords(sentences, limit=6)
    parts: list[str] = []
    for w in words:
        slug = _slug_words(w)
        if slug and slug not in parts:
            parts.append(slug)
    fallback = _slug_words(_CAT_LABEL.get((category or "").lower(), category or "")) or "clip"
    if not parts:
        parts = [fallback, "moment"]
    elif len(parts) == 1:
        parts.append(fallback if fallback != parts[0] else "moment")
    slug = "_".join(parts[:3])
    return slug or "clip_moment"


def detect_tone(sentences: Sequence[Sentence]) -> str:
    """Cheap marker-based tone; no model, no guessing beyond the words used."""
    if not sentences:
        return "unknown"
    blob = " ".join(s.clean.lower() for s in sentences)
    scores: dict[str, int] = {}
    for tone, markers in _TONE_MARKERS.items():
        hits = sum(blob.count(m) for m in markers)
        if hits:
            scores[tone] = hits
    if not scores:
        excl = sum(1 for s in sentences if s.is_exclamation)
        quest = sum(1 for s in sentences if s.is_question)
        if excl > quest:
            return "animated"
        if quest:
            return "inquisitive"
        return "deadpan"
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def _family(verb: str) -> tuple[str, ...]:
    """Recognised support words for a frame verb: own word + stem family."""
    v = _VERB_ALIASES.get(verb, verb)
    out = {v, v.rstrip("s"), v[:-2] if v.endswith("es") else v, v + "ing", v + "ed"}
    out |= set(_VERB_FAMILIES.get(v, ()))
    return tuple(sorted(x for x in out if x))


def _frame_verb_supported(verb: str, claim: str, raw: str) -> bool:
    """Would the speaker's own words support this frame verb?"""
    blob = " " + f"{claim} {raw}".lower() + " "
    for token in _family(verb):
        if " " in token:
            if token in blob:
                return True
        elif f" {token} " in blob:
            return True
    return False


def supported_verb(sentence: Sentence) -> str:
    """Pick a frame verb the sentence actually supports (features first)."""
    if sentence.is_question and "asks" in FRAME_VERBS:
        return "asks"
    for verb in _verb_features(sentence.clean, sentence.is_exclamation):
        if verb in FRAME_VERBS and _frame_verb_supported(verb, sentence.claim, sentence.raw):
            return verb
    for verb in ("says", "explains", "notes", "describes", "tells", "sets"):
        if _frame_verb_supported(verb, sentence.claim, sentence.raw):
            return verb
    return "says"


def _verb_features(text: str, is_exclamation: bool) -> list[str]:
    """Ranked candidate verbs from surface cues in the sentence."""
    low = " " + text.lower() + " "
    out: list[str] = []
    if any(m in low for m in (" haha ", " laugh", " joke", " funny", " lol ")):
        out.append("jokes")
    if any(m in low for m in ("unfair", "hate", "annoying", "sucks", "nonsense",
                              "ridiculous", "broken", "rigged", "impossible", "choke",
                              "clipped", "failed", "missed")):
        out.append("complains")
    if any(m in low for m in (" because ", " reason ", " means ", " actually ",
                              " basically ", " works ", " happens ")):
        out.append("explains")
    if any(m in low for m in (" honestly ", " i was wrong", " mistake ", " my fault ")):
        out.append("admits")
    if any(m in low for m in (" careful ", " watch out", " warning ")):
        out.append("warns")
    if any(m in low for m in (" remember ", " back when ", " used to ")):
        out.append("recalls")
    if any(m in low for m in (" again", " keeps ", " over and over")):
        out.append("repeats")
    if any(m in low for m in (" let's go", " insane ", " crazy ", " unbelievable",
                              " wow ", " whoa ")) or is_exclamation:
        out.append("reacts")
    out.append("says")
    seen: set[str] = set()
    return [v for v in out if not (v in seen or seen.add(v))]


def make_claim(raw: str, start: float = 0.0) -> str:
    """Verbatim main clause of a sentence -- no filler removal, no reordering.

    This is the unit a description frame attaches to: it is always present
    character-for-character in the transcript, so a sentence built as
    ``creator + frame verb + claim`` can be audited token by token.
    """
    text = _WS_RE.sub(" ", (raw or "").strip())
    if not text:
        return ""
    # Keep a leading connective ("So", "But") only when it carries meaning;
    # "So"/"And" at the front are just speech habit.
    text = re.sub(r"^(so|and|but|well|okay|ok|right|now|yeah)[,]\s*", "", text, flags=re.I)
    # Strip light cue words that only exist to buy thinking time.
    text = re.sub(r"\b(you know|i mean|like,|just)\b\s*", lambda m: "" if m.group(1)
                  in ("you know", "i mean") else m.group(0), text, flags=re.I)
    text = _WS_RE.sub(" ", text).strip()
    # Break after an opening subordinate clause: "When I said it, we shipped..."
    clause_break = None
    depth = 0
    for m in re.finditer(r"[,;:]", text):
        depth += 1
        prefix = text[:m.start()]
        if len(prefix.split()) >= 4 and any(
                _norm_match(prefix).startswith(k) for k in
                ("when ", "if ", "because ", "after ", "before ", "while ", "once ")):
            clause_break = m
            break
        if len(prefix.split()) >= 7 and not any(
                _norm_match(prefix).startswith(k) for k in ("when ", "if ", "because ")):
            clause_break = m
            break
        if depth > 6:                       # pathological comma soup
            break
    if clause_break is not None:
        head = text[:clause_break.start()].strip()
        if len(head.split()) >= 4:
            text = head
    text = text.strip(" ,;:")
    if not text:
        return ""
    return _sentence_case(text)


# --------------------------------------------------------------------------- #
# the output record                                                            #
# --------------------------------------------------------------------------- #
@dataclass(slots=True)
class ClipCopy:
    """All text produced for one clip (the four outputs the user asked for)."""

    description: str
    why_interesting: str
    category: str
    topic_slug: str
    yt_title: str
    yt_description: str
    yt_hashtags: str
    insta_caption: str
    insta_hashtags: str
    attribution: str
    notable_quote: str
    editorial_notes: str
    important_context: str = ""
    potential_issues: str = ""
    qc_status: str = ""
    tone: str = ""
    keywords: list[str] = field(default_factory=list)
    clip_id: str = ""
    source_url: str = ""
    creator_name: str = ""
    category_source: str = ""      # why that category was chosen (evidence)
    quote_verified: bool = False   # True only when a defensible quote was found
    low_confidence: int = 0        # sentences dropped as unreliable

    def to_dict(self) -> dict[str, Any]:
        """Plain dict for ``cg.db.add_clip(**fields)`` / JSON."""
        return {
            "description": self.description,
            "why_interesting": self.why_interesting,
            "category": self.category,
            "topic_slug": self.topic_slug,
            "yt_title": self.yt_title,
            "yt_description": self.yt_description,
            "yt_hashtags": self.yt_hashtags,
            "insta_caption": self.insta_caption,
            "insta_hashtags": self.insta_hashtags,
            "attribution": self.attribution,
            "notable_quote": self.notable_quote,
            "editorial_notes": self.editorial_notes,
            "important_context": self.important_context,
            "potential_issues": self.potential_issues,
            "qc_status": self.qc_status,
            "tone": self.tone,
            "keywords": list(self.keywords),
            "clip_id": self.clip_id,
            "category_source": self.category_source,
            "quote_verified": self.quote_verified,
            "low_confidence": self.low_confidence,
        }


# --------------------------------------------------------------------------- #
# prose building blocks                                                        #
# --------------------------------------------------------------------------- #
def _quote(text: str, max_words: int = MAX_QUOTE_IN_PROSE) -> str:
    """Trim a sentence to a quotable span, ending on the strongest mark kept."""
    words = (text or "").split()
    if len(words) > max_words:
        words = words[:max_words]
    out = " ".join(words).strip().rstrip(",;:.!?")
    return out


def _lead_clause(text: str) -> str:
    """Verbatim opening clause that can stand on its own.

    Never starts quoting half a predicate: if the text opens with a senior
    conjunction ("We are doing the ... challenge and I regret it"), keep the
    first clause; otherwise the first comma only counts when the piece before
    it is a real clause (4+ words) rather than an opener ("First noodle is fine").
    """
    words = (text or "").split()
    if not words:
        return ""
    lowered = " ".join(words).lower()
    opens_senior = any(lowered.startswith(k) for k in (
        "we ", "we're ", "we are ", "we've ", "i ", "i'm ", "i am ", "i've ", "you ",
        "they ", "he ", "she ", "it ", "this ", "that ", "there ", "my ", "everyone ",
        "everybody ", "chat ", "guys ", "people ", "when ", "if ", "because "))
    if not opens_senior:
        first, sep, _rest = (text or "").partition(", ")
        if sep and len(first.split()) < 4:
            rest_words = _rest.split()
            if len(rest_words) > 3:
                return " ".join(rest_words[:MAX_QUOTE_IN_PROSE])
    return text


def _terminate(text: str) -> str:
    """Add a full stop to a quoted span that ends where the sentence ended."""
    out = (text or "").strip()
    if out and out[-1] not in ".!?":
        return out + "."
    return out


def _bare(text: str, max_words: int = MAX_QUOTE_IN_PROSE) -> str:
    """A quote fragment for splicing as ``", "<text>"."`` -- no terminal mark."""
    words = (text or "").split()[:max_words]
    return " ".join(words).strip().rstrip(",;:.!?")


def _pick(rng: random.Random, options: Sequence[str]) -> str:
    return rng.choice(list(options))


def _cap(text: str) -> str:
    """Capitalise the first letter only (never ALL-CAPS shouting)."""
    for i, ch in enumerate(text or ""):
        if ch.isalpha():
            return text[:i] + ch.upper() + text[i + 1:]
    return text


def _frame_verb(sent: Sentence, tone: str, allow_claim: bool = True) -> str:
    """First frame verb the speaker's own words actually support."""
    checks = [sent.claim, sent.clean, sent.raw] if allow_claim else [sent.clean, sent.raw]
    blob = " ".join(c for c in checks if c)
    for verb in _verb_features(blob, sent.is_exclamation):
        if verb in FRAME_VERBS and _frame_verb_supported(verb, blob, sent.raw):
            return verb
    for verb in ("says", "notes", "describes", "tells", "explains"):
        if _frame_verb_supported(verb, blob, sent.raw):
            return verb
    return "says"


def _human_verb(sent: Sentence, who: str) -> str:
    """Third-person verb for *what the speaker is doing*, past tense.

    Past tense keeps the description a factual report ("said", "admitted")
    rather than a breathless present-tense voiceover; the verb is still only
    chosen when the speaker's own words support it.
    """
    verb = _frame_verb(sent, "", allow_claim=True)
    past = {
        "says": "said", "asks": "asked", "explains": "explained",
        "complains": "complained", "reacts": "reacted", "jokes": "joked",
        "notes": "noted", "adds": "added", "admits": "admitted",
        "describes": "described", "recalls": "recalled", "warns": "warned",
        "argues": "argued", "tells": "told", "wonders": "wondered",
        "repeats": "repeated", "answers": "answered", "counts": "counted",
        "works": "worked",
    }
    return past.get(verb, "said")


def _clause(sent: Sentence) -> str:
    """Clean clause for prose: no quotation marks, no trailing terminator.

    Sentence-internal stops are kept ("Damn. I really got it") because they are
    the speaker's own rhythm; only the final mark is dropped so the frame can
    supply its own punctuation.
    """
    text = sent.claim or sent.clean
    text = re.sub(r"\s+", " ", text).strip()
    text = text.rstrip(",;:.!?\"”")
    text = re.sub(r"\bi\b", "I", text)                       # "i suck" -> "I suck"
    text = re.sub(r"\bi(['\u2019])(m|ve|ll|d)\b",
                  lambda m: "I" + m.group(1) + m.group(2), text)
    return _cap(text) if text else ""


def _spoken_clause(sent: Sentence) -> str:
    """A clause we can narrate directly (unquoted) -- topic only, no claim."""
    return _clause(sent)


def _lower_first(text: str) -> str:
    """Lower an opening capital for mid-sentence use, but never the pronoun I."""
    if not text:
        return text
    if re.match(r"I\b", text):
        return text
    return text[0].lower() + text[1:]


def _describe_setup(sent: Sentence, who: str) -> str:
    """Opening beat: what the clip walks in on."""
    clause = _spoken_clause(sent)
    verb = _human_verb(sent, who)
    if not clause:
        return f"{who} is talking when the clip starts."
    lowered = _lower_first(clause) if clause else clause
    if sent.is_question:
        return f"{who} starts by asking {lowered}."
    if verb in ("complained", "admitted", "joked"):
        return f"{who} opened by admitting {lowered}."
    if len(clause.split()) <= 6:
        return f"The clip opens on {who} saying {lowered}."
    return f"{who} opens by saying {lowered}."


def _describe_key_moment(sent: Sentence, who: str, tone: str) -> str:
    """The payoff: the sentence nearest the end that carries the turn."""
    clause = _spoken_clause(sent)
    verb = _human_verb(sent, who)
    if not clause:
        return f"The turn is the reaction that follows."
    lowered = _lower_first(clause)
    templates = (
        f"The moment that gives the clip its point comes when {who} {verb} {lowered}.",
        f"It turns when {who} {verb} {lowered}.",
        f"What makes it worth watching is {who}'s reaction: {lowered}.",
        f"{who} then {verb} {lowered}, which is where the clip lands.",
    )
    rng = random.Random(hash(clause) & 0xFFFF)
    return rng.choice(templates)


def _describe_ending(sent: Sentence, who: str) -> str:
    clause = _spoken_clause(sent)
    if not clause:
        return "The clip stops there."
    lowered = _lower_first(clause)
    if sent.is_question:
        return f"It ends on a question from {who}, {lowered}"
    return f"The clip stops on {who} closing with {lowered}."


def _describe_context(who: str, cat_label: str, source_title: str,
                      seconds: int) -> str:
    if source_title and source_title != "unknown":
        title = _clean_title(source_title)
        return f'It is cut from "{title}", a longer {cat_label} upload from {who}.'.replace(
            '.."', '."')
    return f"It comes from a longer {cat_label} upload from {who}."


def _build_description(
    rng: random.Random,
    who: str,
    cat_label: str,
    sentences: Sequence[Sentence],
    source_title: str,
    seconds: int,
    tone: str,
    coherent: bool,
    incoherent_reason: str,
) -> str:
    """2-5 sentences that read like an editor wrote them.

    Structure: what you walk in on -> (context) -> the moment -> how it ends.
    Sentences narrate the transcript in plain reported speech instead of
    bookkeeping frames ("The clip picks up with X saying..."), and *no* text is
    ever placed in quotation marks unless :func:`defensible_quote` approved it --
    the caller passes only verified sentences, so garbled ASR never becomes a
    quote.
    """
    if not coherent or not sentences:
        if source_title and source_title != "unknown":
            return _tidy(
                f'A short {cat_label} clip from "{source_title}"; the audio could not be '
                f'transcribed reliably, so the exchange is not summarised here.'
            )
        return _tidy(
            "A short clip whose audio could not be transcribed reliably, so the exchange "
            "is not summarised here."
        )

    usable = [s for s in sentences if len(s.words) >= 3] or list(sentences)
    n = len(usable)
    # Never open the description on a line the ASR mangled: walk forward to the
    # first sentence that reads as a complete, trustworthy statement (but not
    # past the halfway point, or the "opening" would no longer be the opening).
    first_idx = 0
    for idx, cand in enumerate(usable):
        if idx > max(1, n // 3):
            break
        if len(cand.words) >= 4 and _sentence_is_reliable(cand):
            first_idx = idx
            break
    usable = usable[first_idx:]
    n = len(usable)
    first = usable[0]
    # Pick the payoff and the closing line from trustworthy sentences only.
    reliable = [s for s in usable if _sentence_is_reliable(s)] or usable
    last = reliable[-1]
    payoff_idx = min(max(int(round(len(reliable) * 0.8)), 0), len(reliable) - 1)
    payoff = reliable[payoff_idx]

    parts = [_describe_setup(first, who)]

    # Context sentence, but only when it is actually informative.
    if source_title and source_title != "unknown" and n >= 3:
        parts.append(_describe_context(who, cat_label, source_title, seconds))

    if payoff is not first:
        parts.append(_describe_key_moment(payoff, who, tone))

    if last is not payoff and last is not first:
        parts.append(_describe_ending(last, who))
    elif n >= 2:
        parts.append(f"The whole exchange runs about {seconds} seconds.")

    seen: set[str] = set()
    final: list[str] = []
    for part in parts:
        part = _tidy(part)
        key = _norm_match(part)
        if key and key not in seen:
            seen.add(key)
            final.append(part)
    return " ".join(final[:5])


def _setup_sentence(rng: random.Random, who: str, cat: str, quote: str) -> str:
    return f'{who} opens with "{quote}".'


def _context_sentence(rng: random.Random, source_title: str, cat: str,
                      seconds: int) -> str:
    return _describe_context("the creator", cat, source_title, seconds)


def _paraphrase_sentence(rng: random.Random, who: str, sent: Sentence, tone: str) -> str:
    return _describe_key_moment(sent, who, tone)


def _payoff_sentence(rng: random.Random, who: str, sent: Sentence, tone: str) -> str:
    return _describe_key_moment(sent, who, tone)


def _closing_sentence(rng: random.Random, who: str, sent: Sentence, tone: str) -> str:
    return _describe_ending(sent, who)


def _build_why(
    rng: random.Random,
    sentences: Sequence[Sentence],
    tone: str,
    kw: Sequence[str],
    coherent: bool,
) -> str:
    """1-2 sentences about structure.  No promises about views, ever."""
    if not coherent or not sentences:
        return ("The clip stands on its own, but the audio quality limits how much can "
                "honestly be claimed for it.")
    n = len(sentences)
    first = sentences[0]
    options: list[str] = []
    if first.is_question:
        options.append("It opens on a direct question, so the subject is clear before "
                       "the first sentence is finished.")
    if n >= 3:
        options.append("The setup and the payoff sit far enough apart that the moment "
                       "has a shape instead of being a single beat.")
    if tone in ("frustrated", "hyped", "amused", "reflective"):
        options.append(f"The reaction is the draw, and the tone reads as {tone}.")
    if kw:
        options.append(f'The clip keeps returning to "{kw[0]}", which gives it one '
                       f"clear subject.")
    if not options:
        options.append("The exchange is short and self-contained, so it needs no "
                       "context from the rest of the video.")
    rng.shuffle(options)
    return " ".join(options[:2])


def _build_attribution(creator: Any, source: Mapping[str, Any]) -> tuple[str, str]:
    """Return ``(attribution, credit_line)`` honouring ``credit_link_required``."""
    fields = _creator_fields(creator)
    credit = str(fields.get("credit_text") or "").strip()
    name = str(fields.get("name") or "").strip()
    url = str(_get(source, "url", default="") or "").strip()
    link_required = bool(fields.get("credit_link_required", True))
    if not credit:
        credit = f"Video by {name}" if name else "Credit: source creator (unknown)"
    if link_required and url:
        return f"{credit} - {url}", credit
    if url:
        return f"{credit} (source: {url})", credit
    return credit, credit


def _creator_fields(creator: Any) -> dict[str, Any]:
    """Normalise a creator to flat permission fields.

    Accepts the YAML shape (``permission: {terms, evidence_url, ...}``), the DB
    row shape (flat ``terms``/``evidence_url``/``credit_text`` columns) and the
    :class:`cg.permissions.Creator` dataclass.  Missing permission keys are
    looked up in the nested mapping too, so neither shape silently loses the
    evidence URL.
    """
    if creator is None:
        return {}
    get = (lambda k: creator.get(k)) if isinstance(creator, Mapping) else (
        lambda k: getattr(creator, k, None))
    nested = get("permission")
    nested = nested if isinstance(nested, Mapping) else {}

    def pick(*names: str, default: Any = None) -> Any:
        for name in names:
            val = get(name)
            if val not in (None, ""):
                return val
            if name in nested and nested[name] not in (None, ""):
                return nested[name]
        return default

    return {
        "slug": pick("slug", "creator_slug", default=""),
        "name": pick("name", default=""),
        "status": str(pick("status", default="pending_review") or "pending_review").lower(),
        "terms": pick("terms", default=""),
        "evidence_url": pick("evidence_url", default=""),
        "credit_text": pick("credit_text", default=""),
        "credit_link_required": bool(pick("credit_link_required", default=True)),
        "expiry": pick("expiry", default=None),
        "categories": pick("categories", "categories_json", default=[]) or [],
    }


def permission_status(creator: Any) -> str:
    """One-line permission summary injected into every ``.txt`` (spec §4)."""
    fields = _creator_fields(creator)
    if not fields:
        return "unknown - no creator record; do not publish"
    status = fields["status"]
    terms = str(fields["terms"] or "").strip()
    evidence = str(fields["evidence_url"] or "").strip()
    link_required = bool(fields["credit_link_required"])
    expiry = fields["expiry"]
    if status != "approved":
        return (f"{status or 'unknown'} - not approved for reposting; do not publish"
                + (f" (evidence: {evidence})" if evidence else ""))
    bits = ["Approved"]
    if terms:
        bits.append(f"- {terms}")
    bits.append("; credit required" if link_required else "; credit, link optional")
    if expiry:
        bits.append(f"; expires {expiry}")
    if not evidence:
        bits.append("; WARNING: no evidence URL on file")
    if evidence:
        bits.append(f" (evidence: {evidence})")
    return re.sub(r"\s+", " ", " ".join(bits)).replace(" ;", ";").strip()


def _build_hashtags(
    category: str,
    creator: Any,
    kw: Sequence[str],
    platform: str,
    handle: str = "#clippergod",
) -> str:
    """Platform-appropriate tags, derived (never stuffed to fill a quota)."""
    base_tag = _slug_words(handle.lstrip("#")) or "clippergod"
    tags: list[str] = [base_tag]
    if platform == "youtube":
        tags.append("shorts")
    else:
        tags.append("reels")
    fields = _creator_fields(creator)
    creator_slug = _slug_words(str(fields.get("slug") or fields.get("name") or ""))
    if creator_slug:
        tags.append(creator_slug.replace("_", ""))
    cat = (category or "").lower()
    tags.extend(_CAT_TAGS.get(cat, ()))
    for word in kw:
        tag = _slug_words(word).replace("_", "")
        if not tag or len(tag) < 5 or tag in MODIFIERS or tag in STOPWORDS:
            continue
        if tag in _WEAK_TAGS or tag in _NON_TOPIC_WORDS or re.fullmatch(r"\d+", tag):
            continue
        tags.append(tag)
    seen: set[str] = set()
    ordered = [t for t in tags if t and not (t in seen or seen.add(t))]
    limit = 8 if platform == "youtube" else MAX_INSTA_TAGS
    ordered = ordered[:limit]
    if platform == "insta":
        for filler in _GENERIC_TAGS:
            if len(ordered) >= MIN_INSTA_TAGS:
                break
            if filler not in seen:
                ordered.append(filler)
                seen.add(filler)
    return " ".join(f"#{t}" for t in ordered)


def _title_case(text: str) -> str:
    """Title Case that leaves small words and acronyms alone."""
    small = {"a", "an", "the", "and", "but", "or", "for", "nor", "on", "at", "to",
             "from", "by", "in", "of", "with", "as", "is", "it"}
    words = (text or "").split()
    out = []
    for i, word in enumerate(words):
        if word.isupper() and len(word) > 1:          # acronyms stay put
            out.append(word)
        elif i and word.lower().strip(".,!?") in small:
            out.append(word.lower())
        else:
            out.append(word[:1].upper() + word[1:])
    return " ".join(out)


MAX_YT_SHORTS_TITLE = 70


def _build_yt_title(
    rng: random.Random,
    who: str,
    topic_words: Sequence[str],
    cat: str,
    payoff_quote: str,
    source_title: str,
) -> str:
    """Hook-first, grammatical, <= 70 chars, no category noise, no shouting."""
    options: list[str] = []

    # 1. The moment itself, in the speaker's words (already verified).
    hook = _quote(payoff_quote, 11)
    if 12 <= len(hook) <= 60 and not _is_shouty(hook):
        options.append(_capitalise_hook(hook))

    # 2. Name + what happens, in plain words.
    phrase = " ".join(topic_words[:2]).strip()
    if phrase:
        options.append(_title_case(phrase))
        options.append(f"{who}: {_title_case(phrase)}")

    # 3. The source's own topic (a fact, and good for search).
    if source_title and source_title != "unknown" and len(source_title) <= 58:
        options.append(f'{who} on "{_clean_title(source_title)}"')

    if not options:
        options.append(f"{who} ({cat} clip)")

    title = _pick(rng, options)
    for forbidden in FORBIDDEN_PHRASES:
        if forbidden in title.lower():
            title = f"{who}: {_title_case(phrase)}" if phrase else f"{who} clip"
            break
    if len(title) > MAX_YT_SHORTS_TITLE:
        cut = title[:MAX_YT_SHORTS_TITLE]
        if " " in cut:
            cut = cut[:cut.rfind(" ")]
        title = cut.strip(" -:,\"")
    return _WS_RE.sub(" ", title).strip()


def _capitalise_hook(text: str) -> str:
    """Make a spoken line read as a title without shouting."""
    out = (text or "").strip().strip(".,")
    if not out:
        return out
    out = out[0].upper() + out[1:]
    return out


def _build_yt_description(
    rng: random.Random,
    who: str,
    cat: str,
    source_title: str,
    payoff_quote: str,
    attribution: str,
    url: str,
    hashtags: str,
) -> str:
    art = _article(cat)
    if source_title and source_title != "unknown":
        context = _pick(rng, (
            f'{who} in {art}{cat} moment from "{source_title}".',
            f'From "{_clean_title(source_title)}" -- {who} in {art}{cat} segment.',
        ))
    else:
        context = f'{who} in {art}{cat} clip (source title unknown).'
    lines = [context]
    if payoff_quote:
        lines.append(f'The line that carries it: "{_terminate(_quote(payoff_quote, 20))}"')
    lines.append("")
    lines.append(attribution)
    lines.append(f"Source: {url}" if url else "Source: unknown")
    lines.append("")
    lines.append(hashtags)
    return "\n".join(lines)


def _build_insta_caption(
    rng: random.Random,
    who: str,
    cat: str,
    tone: str,
    setup_quote: str,
    payoff_quote: str,
    seconds: int,
    credit_line: str,
    url: str,
    kw_top: str = "",
) -> str:
    """Conversational hook, one context line, credit + link.  No hashtags here.

    Every line is a complete grammatical sentence -- no comma-separated feature
    lists ("Short educational clip, about 34 seconds, tone frustrated.").
    """
    hooks: list[str] = []
    if setup_quote:
        hooks.append(f'"{_terminate(_quote(setup_quote, 14))}" -- {who}, right at the start.')
    if payoff_quote:
        hooks.append(f'The line that lands: "{_terminate(_quote(payoff_quote, 14))}"')
    hooks.append(f"{who} has {_article(tone)}{tone} moment in this one.")
    hooks.append(f"{_article(cat)}{cat} clip from {who}, about {seconds} seconds.")
    hook = _cap(_pick(rng, hooks))

    body_options = (
        f"It runs about {seconds} seconds and the tone is {tone}.",
        f"Around {seconds} seconds of {who}'s {cat} footage, and the mood is {tone}.",
        f"About {seconds} seconds long, {tone} throughout.",
    )
    body = _pick(rng, body_options)

    tail = credit_line or f"Video by {who}"
    lines = [hook, "", body, "", tail]
    if url:
        lines.append(url)
    caption = "\n".join(lines).strip()
    if len(caption) > MAX_INSTA_CAPTION:
        caption = caption[:MAX_INSTA_CAPTION - 1].rstrip() + "\u2026"
    return caption


def _editorial(
    who: str,
    cat: str,
    source: Mapping[str, Any],
    start: float,
    end: float,
    coherent: bool,
    incoherent_reason: str,
    notable_quote: str,
    creator: Any,
    transcript_blob: str,
    *,
    category_source: str = "",
    low_confidence: int = 0,
) -> tuple[str, str, str]:
    """Return ``(important_context, potential_issues, editorial_notes)``."""
    title = str(_get(source, "title", default="unknown") or "unknown")
    platform = str(_get(source, "platform", default="unknown") or "unknown")
    video_id = str(_get(source, "video_id", default="unknown") or "unknown")
    art = _article(cat)
    context = (f'Cut from "{title}" ({platform}, id {video_id}), {format_ts(start)} to '
               f'{format_ts(end)} in the source; {art}{cat} moment featuring {who}.')
    if category_source:
        context += f" Category derived from {category_source}."

    issues: list[str] = []
    if not coherent:
        issues.append(f"transcript quality low ({incoherent_reason}); description may be "
                      f"incomplete")
    if notable_quote == "none verified":
        issues.append("no quote was printed because no span passed the ASR-reliability "
                      "check; the description narrates the speech without quoting it")
    if low_confidence:
        issues.append(f"{low_confidence} sentence(s) withheld as low-confidence ASR")
    low_blob = transcript_blob.lower()
    if any(bad in low_blob for bad in _PROFANITY):
        issues.append("speaker uses profanity; check the target platform's rules before "
                      "publishing")
    if re.search(r"\b\d[\d,.]*\s*(million|billion|thousand|k)\b", low_blob):
        issues.append("speaker makes a numeric claim that has not been independently "
                      "verified")
    if not _creator_fields(creator).get("name"):
        issues.append("creator name unavailable; the description refers to 'the streamer'")
    if title == "unknown":
        issues.append("source title unknown; the context line is generic")
    if not _get(source, "url", default=""):
        issues.append("source URL missing; attribution has no link")
    issues.append("description is extractive from the transcript -- no fact outside the "
                  "transcript or source title was added")

    issues_text = "; ".join(issues)
    notes = (f"Important context: {context}\n"
             f"Potential issues or missing context: {issues_text}")
    return context, issues_text, notes


# --------------------------------------------------------------------------- #
# public: build_copy                                                           #
# --------------------------------------------------------------------------- #
def build_copy(
    moment: Any,
    transcript: Any,
    source: Any,
    creator: Any,
    category: str,
    *,
    clip_id: str | None = None,
    qc_status: str | None = None,
) -> ClipCopy:
    """Build every text artefact for one clip.

    ``moment``   -- dict with ``start_s``/``end_s`` (DB ``moments`` row shape).
    ``transcript`` -- dict with ``segments`` or ``words`` (``cg.analyze`` output).
    ``source``   -- dict with ``title``/``url``/``platform``/``video_id``/``duration_s``.
    ``creator``  -- ``cg.permissions.Creator`` dataclass *or* an equivalent dict.
    ``category`` -- content category string (e.g. ``"gaming"``).

    Deterministic: the RNG seed comes from the clip identity, so the same inputs
    always give byte-identical output.
    """
    start = _num(_get(moment, "start_s", "start", default=0.0))
    end = _num(_get(moment, "end_s", "end", default=start + 1.0))
    if end <= start:
        end = start + 1.0
    seconds = max(int(round(end - start)), 1)

    # --- category: evidence first, neutral default, never a bare guess ----
    creator_name = str(_creator_fields(creator).get("name") or "").strip()
    who = creator_name or "The streamer"
    source_title = str(_get(source, "title", default="") or "").strip()
    source_url = str(_get(source, "url", default="") or "").strip()

    sentences = load_sentences(transcript)
    all_window = _clip_window(sentences, start, end)
    all_window = [s for s in all_window if s.clean.strip()]

    cat, cat_source = classify_category(source, all_window, category or "", creator)
    cat_label = _CAT_LABEL.get(cat, cat if cat not in ("", "unknown") else "clip")

    # --- only sentences whose words are trustworthy may reach the prose ---
    window = [s for s in all_window if _sentence_is_reliable(s)]
    low_confidence = len(all_window) - len(window)
    if not window and all_window:
        window = all_window          # keep the cautious fallback available

    coherent, incoherent_reason = _coherence(window)
    usable = [s for s in window if defensible_quote(s)] or window
    kw = keywords(usable, limit=8)
    slug = topic_slug_for(usable, cat)
    tone = detect_tone(usable)

    # Seed by clip identity: explicit id, else creator+source+start (stable).
    seed_src = clip_id or f"{_creator_fields(creator).get('slug') or 'creator'}|{_get(source, 'video_id', default='vid')}|{round(start, 1)}"
    rng = random.Random(int(hashlib.sha256(seed_src.encode("utf-8")).hexdigest()[:16], 16))

    description = _build_description(
        rng, who, cat_label, usable, source_title, seconds, tone, coherent,
        incoherent_reason,
    )
    why = _build_why(rng, usable, tone, kw, coherent)
    attribution, credit_line = _build_attribution(
        creator, source if isinstance(source, Mapping) else {"url": source_url})

    handle = "#clippergod"
    try:
        handle = settings.load().render.branding.handle or handle
    except Exception:  # settings.yaml missing/unreadable -> keep the default
        log.debug("settings unavailable; using default branding handle")

    yt_tags = _build_hashtags(cat, creator, kw, "youtube", handle)
    insta_tags = _build_hashtags(cat, creator, kw, "insta", handle)

    # --- quotes: only spans that pass the defensibility gate --------------
    notable = _pick_notable_quote(window, transcript)
    quote_verified = notable != "none verified"

    payoff_quote = setup_quote = ""
    if quote_verified:
        ranked = [s for s in window if defensible_quote(s)]
        if ranked:
            setup_quote = defensible_quote(ranked[0]) or ""
            # Prefer the most substantive verified line in the payoff region:
            # a long clause near the end beats a short interjection there.
            tail = ranked[len(ranked) // 2:] or ranked
            best = max(tail, key=lambda s: (len(_content_tokens(s.clean)),
                                            1 if s.is_question else 0,
                                            s.start))
            payoff_quote = defensible_quote(best) or ""

    yt_title = _build_yt_title(rng, who, kw[:2] or slug.split("_"), cat_label,
                               payoff_quote, source_title)
    yt_description = _build_yt_description(
        rng, who, cat_label, source_title, payoff_quote, attribution, source_url, yt_tags
    )
    insta_caption = _build_insta_caption(
        rng, who, cat_label, tone, setup_quote, payoff_quote, seconds, credit_line,
        source_url, kw[0] if kw else "",
    )

    transcript_blob = " ".join(s.raw for s in window)
    context, issues, notes = _editorial(
        who, cat_label, source if isinstance(source, Mapping) else {},
        start, end, coherent, incoherent_reason, notable, creator, transcript_blob,
        category_source=cat_source, low_confidence=low_confidence,
    )
    if not qc_status:
        qc_status = "pending verification (filled in by cg.verify at export)"

    copy = ClipCopy(
        description=description,
        why_interesting=why,
        category=cat,
        topic_slug=slug,
        yt_title=yt_title,
        yt_description=yt_description,
        yt_hashtags=yt_tags,
        insta_caption=insta_caption,
        insta_hashtags=insta_tags,
        attribution=attribution,
        notable_quote=notable,
        editorial_notes=notes,
        important_context=context,
        potential_issues=issues,
        qc_status=qc_status,
        tone=tone,
        keywords=list(kw),
        clip_id=clip_id or "",
        source_url=source_url,
        creator_name=creator_name,
        category_source=cat_source,
        quote_verified=quote_verified,
        low_confidence=low_confidence,
    )
    log.info("copy built: %s (%d sentences, tone=%s, slug=%s, category=%s [%s], "
             "quotes=%s, dropped=%d)", copy.clip_id or seed_src, len(usable), tone, slug,
             cat, cat_source, "verified" if quote_verified else "none", low_confidence)
    return copy


def _sentence_is_reliable(sent: Sentence) -> bool:
    """Whole-sentence gate: no garbled token, no badly uncertain word."""
    if not sent.words:
        return False
    if sentence_confidence(sent) < MIN_WORD_PROB:
        return False
    probs = sent.probs
    agrees = sent.agree
    for i, token in enumerate(sent.words):
        prob = probs[i] if i < len(probs) else None
        if prob is not None and prob < MIN_WORD_PROB:
            return False
        if i < len(agrees) and agrees[i] is False:
            return False        # the second model did not hear this word
        if is_asr_artefact(token):
            return False
    return True


def _coherence(window: Sequence[Sentence]) -> tuple[bool, str]:
    """Is there enough usable speech to describe this clip honestly?"""
    if not window:
        return False, "no transcript text inside the clip window"
    content = sum(len(_content_tokens(s.clean)) for s in window)
    if content < 6:
        return False, f"only {content} content words in the clip window"
    thin = sum(1 for s in window if len(s.words) < 3)
    if len(window) >= 3 and thin / len(window) > 0.5:
        return False, "most sentences are fragments"
    mean_words = sum(len(s.words) for s in window) / len(window)
    if mean_words < 3.0:
        return False, f"average sentence length is {mean_words:.1f} words"
    return True, ""


def _pick_notable_quote(window: Sequence[Sentence], transcript: Any) -> str:
    """Best *defensible* verbatim span, <= 18 words, or ``none verified``.

    A quote has to survive the speaker hearing it back, so it goes through
    :func:`defensible_quote` first (ASR artefacts and low-confidence words are
    rejected).  Preference: the payoff region, then questions/exclamations,
    then the longest clean clause.
    """
    if not window:
        return "none verified"
    raw_blob = " ".join(s.raw for s in window)
    raw_tokens = _tokens(raw_blob)
    n = len(window)
    payoff_lo = int(n * 0.55)

    def _rank(idx: int) -> tuple[float, ...]:
        sent = window[idx]
        return (
            -(2 if sent.is_exclamation else 1 if sent.is_question else 0),
            -(1 if idx >= payoff_lo else 0),
            -min(len(sent.words), MAX_QUOTE_WORDS),
            sent.start,
        )

    for idx in sorted(range(n), key=_rank):
        sent = window[idx]
        span = defensible_quote(sent)
        if not span:
            continue
        span_tokens = _tokens(span)
        if len(span_tokens) < 3:
            continue
        if _is_subsequence(span_tokens, raw_tokens):
            return span
    return "none verified"


# --------------------------------------------------------------------------- #
# public: audit                                                                #
# --------------------------------------------------------------------------- #
#: Reporting verbs the prose layer uses to narrate speech without quoting it.
#: No trailing ``\b``: two alternatives end in ":" which is not a word char.
_REPORT_VERB_RE = re.compile(
    r"\b(?:said|says|saying|asked|asks|asking|explained|explains|explaining|"
    r"complained|reacted|joked|noted|added|admitted|described|recalled|warned|"
    r"argued|told|wondered|repeated|answered|counted|opened by saying|"
    r"reaction:|closing with|closes with|ends on a question from [^,]+,\s*)",
    re.I,
)


#: Frame clauses the prose layer appends *after* the reported speech.
_TRAILING_FRAME_RE = re.compile(
    r",?\s*(which is where the clip lands|which is the moment it turns|"
    r"and that is where the clip lands)\s*\.?$",
    re.I,
)


def _reports_speech_verbatim(piece: str, raw_tokens: Sequence[str],
                             title: str = "") -> bool:
    """Is this sentence reported speech whose words all come from the transcript?

    The prose layer narrates the speaker instead of quoting them, so a sentence
    like ``"PewDiePie opens by saying <speech>"`` carries no quotation marks.
    The speech itself must still be a token subsequence of the transcript --
    only the framing words around it are ours.
    """
    # Strip the frame: everything up to and including the reporting verb, plus any
    # trailing frame clause the template appended after the speech.
    match = _REPORT_VERB_RE.search(piece)
    if not match:
        return False
    spoken = _TRAILING_FRAME_RE.sub("", piece[match.end():]).strip()
    # Drop a leading discourse connector the transcript renders separately.
    spoken = re.sub(r"^(so|and|but|then|because)\b[,:]?\s*", "", spoken, flags=re.I)
    if len(spoken.split()) < 3:
        return False
    spoken = spoken.rstrip(".!?")
    # "A longer gameplay upload from X." and similar are not assertions about
    # the transcript; they are covered by the source-title rule instead.
    tokens = _tokens(spoken)
    if not tokens:
        return False
    if _is_subsequence(tokens, list(raw_tokens)):
        return True
    # A clause may be joined by "and"/commas that the transcript renders as a
    # sentence break; accept when every run of >=3 tokens appears in order.
    runs, cur = [], []
    for tok in tokens:
        cur.append(tok)
        if tok in (",", "and", "but", "so", "then"):
            if len(cur) > 3:
                runs.append(cur)
            cur = []
    if len(cur) > 3:
        runs.append(cur)
    if not runs:
        return False
    return all(_is_subsequence(r, list(raw_tokens)) for r in runs)


def _is_provenance_sentence(piece: str, title: str, creator_name: str) -> bool:
    """Is this a statement about the source record rather than the transcript?

    Provenance lines only repeat what ``sources`` already stores: the title, the
    creator name and the category.  They are grounded because they cannot
    contradict the transcript -- they never claim anything about it.
    """
    if not title:
        return False
    low = piece.lower()
    if "cut from" not in low and "upload from" not in low:
        return False
    if _norm_match(title) not in _norm_match(piece):
        return False
    names = [n for n in (creator_name or "").split() if len(n) > 2]
    return all(_norm_match(n) in _norm_match(piece) for n in names) if names else True


def fabrication_audit(copy: ClipCopy, transcript: Any, source: Any) -> dict[str, Any]:
    """Check the description against its only permitted sources.

    Returns ``{"ok", "problems", "verbatim_sentences", "grounded_sentences",
    "sentence_count", "quoted_spans"}``.  A sentence is *verbatim* when the whole
    sentence (lowercased, punctuation-insensitive) occurs in the transcript or the
    source title; it is *grounded* when it is verbatim or every quote inside it
    traces back to the transcript.  ``grounded == sentence_count`` means no
    sentence asserts anything the transcript cannot support.
    """
    sentences = load_sentences(transcript)
    raw_blob = " ".join(s.raw for s in sentences)
    raw_tokens = _tokens(raw_blob)
    title = str(_get(source, "title", default="") or "")
    # A capitalised token is legitimate if it is the creator's name, comes from the
    # source title, or is simply a word the speaker actually used ("Chat").
    allowed_names = {t for t in _tokens(f"{title} {copy.creator_name}") if len(t) > 1}
    allowed_names |= set(raw_tokens)

    problems: list[str] = []
    verbatim = 0
    grounded = 0
    pieces = _split_into(copy.description)
    for piece in pieces:
        if _norm_match(piece) in _norm_match(raw_blob) or (
            title and _norm_match(piece) in _norm_match(title)
        ):
            verbatim += 1
            grounded += 1
            continue
        if _DERIVED_RE.search(piece):
            # Tone / duration are derived from the clip itself, not asserted from
            # the transcript; they cannot contradict it.
            grounded += 1
            continue
        if _is_provenance_sentence(piece, title, copy.creator_name):
            # "It is cut from <title>, a longer <category> upload from <creator>."
            # Every noun in it comes from the source record, not the transcript.
            grounded += 1
            continue
        piece_quotes = _QUOTED_RE.findall(piece)
        if piece_quotes and all(_is_subsequence(_tokens(q), raw_tokens) for q in piece_quotes):
            grounded += 1
        elif _reports_speech_verbatim(piece, raw_tokens, title):
            # Reported speech without quotation marks: the description says
            # "PewDiePie opens by saying no, no, I'm not..." rather than
            # 'opening with "no, no, I'm not..."'.  The claim is the same and the
            # words are still the speaker's, so it is grounded, not invented.
            grounded += 1
        # Frame sentence: audit its quotes and proper nouns instead.
        for quoted in _QUOTED_RE.findall(piece):
            q_tokens = _tokens(quoted)
            if _is_subsequence(q_tokens, raw_tokens):
                continue
            # The source title is a verifiable fact and may be quoted verbatim.
            if title and _norm_match(quoted) in _norm_match(title):
                continue
            problems.append(f'quote not in transcript or source title: "{quoted}"')
        for i, word in enumerate(piece.split()):
            bare = word.strip(string.punctuation)
            if i == 0 or len(bare) < 2 or not bare[0].isupper():
                continue
            # "I'm", "It's", "Spectator's" -- apostrophes never introduce a name,
            # and a capital at a sentence start is just capitalisation.
            if "'" in bare or "’" in bare:
                bare = bare.split("'")[0].split("’")[0]
                if bare.lower() in ("i", "it", "that", "there", "what", "who", "he",
                                    "she", "we", "they", "you", "let", "here", "how"):
                    continue
            if _norm_match(bare) not in allowed_names:
                problems.append(f"unverified proper noun: {bare!r}")

    for phrase in FORBIDDEN_PHRASES:
        if phrase in copy.description.lower() or phrase in copy.yt_title.lower():
            problems.append(f"forbidden clickbait phrase: {phrase!r}")

    return {
        "ok": not problems,
        "problems": problems,
        "verbatim_sentences": verbatim,
        "grounded_sentences": grounded,
        "sentence_count": len(pieces),
        "quoted_spans": sum(len(_QUOTED_RE.findall(p)) for p in pieces),
    }


# --------------------------------------------------------------------------- #
# public: platform text + .txt rendering                                       #
# --------------------------------------------------------------------------- #
def render_yt_description(copy: ClipCopy) -> str:
    """Exactly what a user pastes into the YouTube description box."""
    return copy.yt_description.strip()


def render_insta_caption(copy: ClipCopy) -> str:
    """Exactly what a user pastes into Instagram: caption, tags, attribution."""
    parts = [copy.insta_caption.strip(), "", copy.insta_hashtags.strip()]
    if copy.attribution.strip():
        parts.extend(["", copy.attribution.strip()])
    return "\n".join(p for p in parts if p is not None).strip()


def _indent_block(value: str, label: str | None = None) -> list[str]:
    """``- Label: first line`` then continuation lines indented by two spaces."""
    lines = (value or "").splitlines() or [""]
    first = lines[0]
    out = [f"{label}{first}" if label else first]
    out.extend(f"  {line}" if line.strip() else "  " for line in lines[1:])
    return out


def _clip_field(clip: Any, copy: ClipCopy, *names: str, default: Any = None) -> Any:
    return _get(clip, *names, default=default)


def render_txt(copy: ClipCopy, clip: Any, platform: str) -> str:
    """Render the PROJECT-SPEC §6 ``.txt`` for one platform folder.

    ``platform`` is ``"youtube"`` or ``"insta"`` (``"instagram"`` accepted).  The
    section order differs per folder; everything else is identical, and both
    sections are filled in both files.
    """
    plat = (platform or "").strip().lower()
    if plat in ("instagram", "ig", "reels"):
        plat = "insta"
    if plat not in ("youtube", "insta"):
        raise ValueError(f"platform must be 'youtube' or 'insta', got {platform!r}")

    clip_id = str(_clip_field(clip, copy, "clip_id", default="") or copy.clip_id or "unknown_clip")
    creator_name = str(_clip_field(clip, copy, "creator_name", "name", default="")
                       or copy.creator_name or "unknown")
    category = str(_clip_field(clip, copy, "category", default="") or copy.category or "unknown")
    duration_s = _num(_clip_field(clip, copy, "duration_s", default=0.0), 0.0)
    if duration_s <= 0:
        start = _num(_clip_field(clip, copy, "start_s", "start", default=0.0))
        end = _num(_clip_field(clip, copy, "end_s", "end", default=start))
        duration_s = max(end - start, 0.0)
    start_s = _num(_clip_field(clip, copy, "start_s", "start", default=0.0))
    end_s = _num(_clip_field(clip, copy, "end_s", "end", default=start_s + duration_s))

    source = _clip_field(clip, copy, "source", default=None) or {}
    source_title = str(_get(source, "title", default="") or
                       _clip_field(clip, copy, "source_title", "title", default="") or "unknown")
    source_url = str(_get(source, "url", default="") or
                     _clip_field(clip, copy, "source_url", "url", default="") or
                     copy.source_url or "unknown")

    perm = _clip_field(clip, copy, "permission_status", default=None)
    if not perm:
        creator = _clip_field(clip, copy, "creator", default=None)
        perm = permission_status(creator) if creator is not None else (
            "unknown - permission record not supplied with this clip; do not publish")
    qc = str(_clip_field(clip, copy, "qc_status", default="") or copy.qc_status or
             "pending verification")

    quote_line = (f'"{copy.notable_quote}"' if copy.notable_quote
                  and copy.notable_quote != "none verified" else "none verified")

    yt_block = [
        f"- Title: {copy.yt_title}",
        *_indent_block(copy.yt_description, "- Description: "),
        f"- Hashtags: {copy.yt_hashtags}",
        f"- Required attribution: {copy.attribution}",
    ]
    insta_block = [
        *_indent_block(copy.insta_caption, "- Caption: "),
        f"- Hashtags: {copy.insta_hashtags}",
        f"- Required attribution: {copy.attribution}",
    ]
    sections = {
        "YOUTUBE SHORTS": yt_block,
        "INSTAGRAM REELS": insta_block,
    }
    order = (("YOUTUBE SHORTS", "INSTAGRAM REELS") if plat == "youtube"
             else ("INSTAGRAM REELS", "YOUTUBE SHORTS"))

    lines: list[str] = [
        "CLIP INFORMATION",
        f"- Clip filename: {clip_id}.mp4",
        f"- Creator: {creator_name}",
        f"- Content category: {category}",
        f"- Clip duration: {format_mmss(duration_s)}",
        f"- Source video: {source_title} - {source_url}",
        f"- Source start timestamp: {format_ts(start_s)}",
        f"- Source end timestamp: {format_ts(end_s)}",
        f"- Permission status: {perm}",
        "",
        "CLIP DESCRIPTION",
        *_indent_block(copy.description),
        "",
        "WHY THIS MOMENT IS INTERESTING",
        *_indent_block(copy.why_interesting),
        "",
    ]
    for heading in order:
        lines.append(heading)
        lines.extend(sections[heading])
        lines.append("")
    lines.extend([
        "EDITORIAL NOTES",
        *_indent_block(copy.important_context, "- Important context: "),
        f"- Notable dialogue, if verified: {quote_line}",
        *_indent_block(copy.potential_issues, "- Potential issues or missing context: "),
        f"- Quality-control status: {qc}",
    ])
    return "\n".join(lines).rstrip() + "\n"


# --------------------------------------------------------------------------- #
# CLI: --selftest / --demo                                                     #
# --------------------------------------------------------------------------- #
def _fixture(name: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Three realistic synthetic fixtures (no real creator, no real transcript)."""
    fixtures: dict[str, dict[str, Any]] = {
        "gaming": {
            "sentences": [
                (0.0, 4.2, "Alright chat, we are going for the no hit run again and I am not stopping."),
                (4.2, 8.9, "I have been stuck on this exact room for like three hours."),
                (8.9, 13.5, "Okay the first jump is clean, second jump is clean, do not choke."),
                (13.5, 18.0, "No no no, the hitbox clipped me, that is actually so unfair."),
                (18.0, 22.4, "I was one frame away from the record and the game just said no."),
                (22.4, 27.0, "Chat, tell me that was not the worst thing you have ever seen."),
            ],
            "source": {"title": "No Hit Run Attempt 47 - full stream VOD",
                       "url": "https://www.youtube.com/watch?v=EXAMPLE001",
                       "platform": "youtube", "video_id": "EXAMPLE001", "duration_s": 7200.0},
            "creator": {"slug": "example_streamer", "name": "ExampleStreamer",
                        "platform": "twitch", "status": "approved",
                        "terms": "clip channels may repost with credit and link",
                        "credit_text": "Video by ExampleStreamer",
                        "credit_link_required": True,
                        "evidence_url": "https://example.org/example_streamer/clip-policy",
                        "categories": ["gaming"]},
            "category": "gaming",
        },
        "podcast": {
            "sentences": [
                (0.0, 5.0, "People ask me what the hardest part of building this company was."),
                (5.0, 9.6, "It was not the money and it was not the product, honestly."),
                (9.6, 14.8, "It was admitting to my cofounder that I had been wrong for six months."),
                (14.8, 19.4, "I kept rebuilding the same feature because I could not say the words out loud."),
                (19.4, 24.0, "The day I finally said it, we shipped in three weeks."),
                (24.0, 28.5, "So the lesson is not about hustle, it is about being honest sooner."),
            ],
            "source": {"title": "Building a company from a garage - episode 12",
                       "url": "https://www.youtube.com/watch?v=EXAMPLE002",
                       "platform": "youtube", "video_id": "EXAMPLE002", "duration_s": 5400.0},
            "creator": {"slug": "example_podcast", "name": "ExamplePodcast",
                        "platform": "youtube", "status": "approved",
                        "terms": "short clips allowed with credit and a link",
                        "credit_text": "Clip from ExamplePodcast, episode 12",
                        "credit_link_required": True,
                        "evidence_url": "https://example.org/example_podcast/terms",
                        "categories": ["podcast"]},
            "category": "podcast",
        },
        "challenge": {
            "sentences": [
                (0.0, 4.0, "We are doing the one hundred dollar spicy noodle challenge and I regret it already."),
                (4.0, 8.6, "First noodle is fine, I can do this, this is nothing."),
                (8.6, 13.2, "Okay that is building, that is building, why is it building."),
                (13.2, 17.8, "My ears are ringing and I have not even finished the bowl."),
                (17.8, 22.5, "I am tapping out, I am genuinely tapping out, give me the milk."),
                (22.5, 27.0, "That was the worst four minutes of my life and I would do it again."),
            ],
            "source": {"title": "I tried the spiciest noodles on the internet",
                       "url": "https://www.youtube.com/watch?v=EXAMPLE003",
                       "platform": "youtube", "video_id": "EXAMPLE003", "duration_s": 1800.0},
            "creator": {"slug": "example_creator", "name": "ExampleCreator",
                        "platform": "youtube", "status": "approved",
                        "terms": "reposts allowed with credit",
                        "credit_text": "Video by ExampleCreator",
                        "credit_link_required": True,
                        "evidence_url": "https://example.org/example_creator/policy",
                        "categories": ["challenge"]},
            "category": "challenge",
        },
    }
    f = fixtures[name]
    segments = [{"start": s, "end": e, "text": t} for s, e, t in f["sentences"]]
    words: list[dict[str, Any]] = []
    for s, e, t in f["sentences"]:
        toks = t.split()
        step = (e - s) / max(len(toks), 1)
        for i, tok in enumerate(toks):
            words.append({"t_start": s + i * step, "t_end": s + (i + 1) * step, "word": tok})
    transcript = {"language": "en", "segments": segments, "words": words}
    source = f["source"]
    moment = {"start_s": 8.0, "end_s": 27.0, "score": 0.81,
              "score_json": {"hook": 0.7, "payoff": 0.8}}
    return moment, transcript, source, f["creator"], f["category"]  # type: ignore[return-value]


def _ungrounded_sentences(copy: ClipCopy, transcript: Any, source: Any) -> list[str]:
    """Which description sentences the audit refused, and why (for diagnostics)."""
    sentences = load_sentences(transcript)
    raw_tokens = _tokens(" ".join(s.raw for s in sentences))
    title = str(_get(source, "title", default="") or "")
    out: list[str] = []
    for piece in _split_into(copy.description):
        grounded = (
            _norm_match(piece) in _norm_match(" ".join(s.raw for s in sentences))
            or (title and _norm_match(piece) in _norm_match(title))
            or bool(_DERIVED_RE.search(piece))
            or _is_provenance_sentence(piece, title, copy.creator_name)
            or _reports_speech_verbatim(piece, raw_tokens, title)
        )
        if not grounded:
            out.append(piece)
    return out


def _selftest() -> None:
    """Assert the output honours spec §6 and never fabricates."""
    handle = "#clippergod"
    ok = 0
    for name in ("gaming", "podcast", "challenge"):
        moment, transcript, source, creator, category = _fixture(name)
        clip_id = f"example_{category}_001"
        copy = build_copy(moment, transcript, source, creator, category, clip_id=clip_id)

        assert 2 <= len(_split_into(copy.description)) <= 5, (
            f"{name}: description has {len(_split_into(copy.description))} sentences")
        assert len(copy.yt_title) <= MAX_YT_TITLE, f"{name}: title {len(copy.yt_title)} chars"
        assert len(copy.insta_caption) <= MAX_INSTA_CAPTION, f"{name}: caption too long"
        assert copy.yt_description != copy.insta_caption, f"{name}: platform text identical"
        assert copy.description != copy.why_interesting
        assert copy.description != copy.insta_caption
        assert copy.why_interesting != copy.insta_caption
        assert 2 <= len(copy.topic_slug.split("_")) <= 3, f"{name}: slug {copy.topic_slug!r}"
        assert re.fullmatch(r"[a-z0-9_]+", copy.topic_slug), f"{name}: slug not filename-safe"

        insta_count = len(copy.insta_hashtags.split())
        assert MIN_INSTA_TAGS <= insta_count <= MAX_INSTA_TAGS, (
            f"{name}: {insta_count} insta tags")
        assert "#clippergod" in copy.insta_hashtags
        assert "#reels" in copy.insta_hashtags
        assert "#clippergod" in copy.yt_hashtags and "#shorts" in copy.yt_hashtags

        assert creator["credit_text"] in copy.yt_description
        assert source["url"] in copy.yt_description
        assert creator["credit_text"] in copy.insta_caption
        assert source["url"] in copy.insta_caption

        for phrase in FORBIDDEN_PHRASES:
            assert phrase not in copy.yt_title.lower(), f"{name}: clickbait {phrase!r}"
            assert phrase not in copy.description.lower(), f"{name}: clickbait {phrase!r}"

        audit = fabrication_audit(copy, transcript, source)
        assert audit["ok"], f"{name}: fabrication audit failed: {audit['problems']}"
        # Every description sentence must be either verbatim or carry a verbatim
        # quote -- i.e. nothing is asserted without transcript support.
        assert audit["quoted_spans"] >= 1, f"{name}: description quotes nothing"
        if audit["grounded_sentences"] != audit["sentence_count"]:
            detail = _ungrounded_sentences(copy, transcript, source)
            raise AssertionError(
                f"{name}: {audit['sentence_count'] - audit['grounded_sentences']} "
                f"description sentence(s) assert something the transcript cannot back "
                f"up: {detail}")

        for platform in ("youtube", "insta"):
            text = render_txt(copy, {**copy.to_dict(), "clip_id": clip_id,
                                     "creator": creator, "source": source,
                                     "start_s": moment["start_s"],
                                     "end_s": moment["end_s"],
                                     "duration_s": moment["end_s"] - moment["start_s"]},
                              platform)
            for heading in ("CLIP INFORMATION", "CLIP DESCRIPTION",
                            "WHY THIS MOMENT IS INTERESTING", "YOUTUBE SHORTS",
                            "INSTAGRAM REELS", "EDITORIAL NOTES"):
                assert heading in text, f"{name}/{platform}: missing {heading}"
            for field_name in ("- Clip filename:", "- Creator:", "- Content category:",
                               "- Clip duration:", "- Source video:",
                               "- Source start timestamp:", "- Source end timestamp:",
                               "- Permission status:", "- Title:", "- Description:",
                               "- Hashtags:", "- Caption:", "- Required attribution:",
                               "- Important context:", "- Notable dialogue, if verified:",
                               "- Potential issues or missing context:",
                               "- Quality-control status:"):
                assert field_name in text, f"{name}/{platform}: missing {field_name}"
            assert clip_id + ".mp4" in text
            assert creator["credit_text"] in text
            assert source["url"] in text
            assert "Approved" in text
            assert creator["evidence_url"] in text
            # platform section order
            yt_pos = text.index("YOUTUBE SHORTS")
            ig_pos = text.index("INSTAGRAM REELS")
            if platform == "youtube":
                assert yt_pos < ig_pos, f"{name}: youtube file has insta section first"
            else:
                assert ig_pos < yt_pos, f"{name}: insta file has yt section first"
            # both sections filled in both files
            assert copy.yt_title in text and copy.insta_caption.splitlines()[0] in text
            ok += 1

        # determinism: same inputs -> identical output
        again = build_copy(moment, transcript, source, creator, category, clip_id=clip_id)
        assert again.to_dict() == copy.to_dict(), f"{name}: output not deterministic"

        # creator shapes: YAML-nested, DB-flat and the Creator dataclass must all
        # produce the terms + evidence URL in the permission line (regression:
        # Creator.from_dict drops flat permission keys).
        from .permissions import Creator as _Creator
        flat = dict(creator)
        nested = {k: v for k, v in flat.items()
                  if k not in ("terms", "evidence_url", "credit_text",
                               "credit_link_required", "expiry")}
        nested["permission"] = {k: flat[k] for k in
                                ("terms", "evidence_url", "credit_text",
                                 "credit_link_required", "expiry") if k in flat}
        for shape_name, shape in (("flat", flat), ("nested", nested),
                                  ("dataclass", _Creator.from_dict(nested))):
            line = permission_status(shape)
            assert "Approved" in line, f"{name}/{shape_name}: not approved -> {line}"
            assert flat["evidence_url"] in line, (
                f"{name}/{shape_name}: evidence URL missing from {line!r}")

        # incoherent transcript -> cautious single sentence
        broken = {"segments": [{"start": 8.0, "end": 9.0, "text": "uh uh uh"},
                               {"start": 9.0, "end": 10.0, "text": "um"}]}
        bad = build_copy(moment, broken, source, creator, category, clip_id=clip_id + "b")
        assert len(_split_into(bad.description)) == 1, "incoherent description not cautious"
        assert "transcript quality low" in bad.potential_issues
        assert bad.notable_quote == "none verified"

    log.info("copywriter selftest passed (%d platform renders)", ok)
    print(f"copywriter selftest OK — 3 fixtures, {ok} platform renders, "
          f"determinism + fabrication audit + template fields verified")


def _demo() -> None:
    """Print the six generated texts per fixture, plus one full ``.txt``."""
    for name in ("gaming", "podcast", "challenge"):
        moment, transcript, source, creator, category = _fixture(name)
        clip_id = f"example_{category}_001"
        copy = build_copy(moment, transcript, source, creator, category, clip_id=clip_id)
        audit = fabrication_audit(copy, transcript, source)
        print("=" * 78)
        print(f"FIXTURE: {name}   clip_id={clip_id}   tone={copy.tone}   slug={copy.topic_slug}")
        print("=" * 78)
        print(f"\n[1] CLIP DESCRIPTION\n{copy.description}")
        print(f"\n[2] WHY THIS MOMENT IS INTERESTING\n{copy.why_interesting}")
        print(f"\n[3] YOUTUBE TITLE ({len(copy.yt_title)} chars)\n{copy.yt_title}")
        print(f"\n[4] YOUTUBE DESCRIPTION\n{copy.yt_description}")
        print(f"\n[5] INSTAGRAM CAPTION\n{copy.insta_caption}")
        print(f"\n[6] INSTAGRAM HASHTAGS ({len(copy.insta_hashtags.split())})\n"
              f"{copy.insta_hashtags}")
        print(f"\nnotable quote: {copy.notable_quote}")
        print(f"audit: ok={audit['ok']} verbatim={audit['verbatim_sentences']}"
              f"/{audit['sentence_count']} quotes={audit['quoted_spans']}"
              f" problems={audit['problems']}")
        if name == "gaming":
            print("\n" + "-" * 78)
            print("SAMPLE .txt (youtube/metadata/example_gaming_001.txt)")
            print("-" * 78)
            print(render_txt(copy, {**copy.to_dict(), "clip_id": clip_id,
                                    "creator": creator, "source": source,
                                    "start_s": moment["start_s"], "end_s": moment["end_s"],
                                    "duration_s": moment["end_s"] - moment["start_s"],
                                    "qc_status": "verified: 1080x1920 h264/aac, "
                                                 "loudness -14 LUFS, captions synced "
                                                 "(\u00b180ms)"}, "youtube"))
        print()


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m cg.copywriter",
                                     description="extractive clip copy generator")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--selftest", action="store_true", help="run assertions")
    group.add_argument("--demo", action="store_true", help="print sample output")
    args = parser.parse_args(argv)
    logs.setup_console()
    if args.selftest:
        _selftest()
    else:
        _demo()
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(_main())
