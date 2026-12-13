"""What a prompt says about memory: to leave it out of the session, to bring it back, that a fact was wrong, or that it asks for new work.

A phrase that names memory, notes or Kanerva decides at once. In code a word such as memory mostly means RAM, so a phrase
must also end where it stands: `don't use memory for this` asks for a session without notes, and `don't use memory-mapped
files` does not.

`use everything clean` names nothing and still leaves no doubt, so it decides as well. Other words for a fresh start, such
as `from scratch`, mean a session without notes in a research task and a rewrite in a coding one. They decide nothing here:
the host agent is told, and it has ``memory_pause``.

The phrases are English. A prompt in another language, like a prompt in other words, is the host agent's to read.
"""

from __future__ import annotations

import re

# Where a phrase may end: the end of its clause, or a word that starts a new part of the sentence.
_END = (
    r"(?=\s*(?:$|[.,;:!?)\]\"'»]|[-–—]\s"
    r"|(?:for|here|please|this|that|when|while|and|or|but|unless|until|during|at all|altogether|entirely|completely"
    r"|today|now|plugin|tool|tools|again|back)\b))"
)
_OURS = r"(?:memory|memories|kanerva)"

_PAUSE = re.compile(
    "|".join((
        rf"\b(?:do not|don't|don’t|dont|never|not to|without|stop) (?:use|using|consult|consulting|read|reading|check|checking|search|searching"
        rf"|touch|touching|rely on|relying on|look(?:ing)? (?:at|in|into|up)|pull(?:ing)? from)"
        rf" (?:the |your |any |my |our )?(?:long[- ]term |saved |stored )?{_OURS}{_END}",
        rf"\bwithout (?:the |your |any |my )?{_OURS}{_END}",
        rf"\b(?:ignore|disregard|skip|bypass|leave out|forget about) (?:the |your |all |any |my )?(?:long[- ]term |saved |stored )?{_OURS}{_END}",
        r"\b(?:ignore|disregard|skip|do not use|don't use|don’t use|dont use|without) (?:the |your |all |any )?"
        r"(?:saved notes|remembered notes|memory notes|notes from (?:memory|kanerva|(?:earlier|previous|past|other|prior) sessions))\b",
        rf"\b(?:nothing|not anything|no (?:notes|facts|data|dates?|info|information)) from (?:the |your )?{_OURS}{_END}",
        rf"\b(?:do not|don't|don’t|dont|never) (?:take|pull|use|insert|add|bring|paste|put|include|reuse)"
        rf" (?:anything|any \w+|things|stuff|notes|facts|data|dates?|info|information) from (?:the |your )?{_OURS}{_END}",
        rf"\b(?:turn|switch|shut) (?:the |your )?{_OURS} off\b",
        rf"\b(?:turn|switch|shut) off (?:the |your )?{_OURS}{_END}",
        r"\b(?:disable|pause|mute|silence) (?:the |your )?(?:memory plugin|kanerva)\b",
        rf"\b(?:disable|pause|mute|silence) (?:the |your )?memory{_END}",
        rf"\b{_OURS}[ :]+off\b",
        r"\bno (?:memory|kanerva)\s*(?:$|[.,;:!?)]|please\b|here\b|this time\b|for (?:this|that|now)\b)",
        r"\buse (?:everything|it all|all of it) (?:clean|fresh)\b",
    )),
    re.I,
)

_RESUME = re.compile(
    "|".join((
        rf"\b{_OURS}[ :]+on\b",
        rf"\b(?:turn|switch) (?:the |your )?{_OURS} (?:back )?on\b",
        rf"\b(?:turn|switch) on (?:the |your )?{_OURS}{_END}",
        rf"\b(?:use|enable|resume|unpause|unmute|bring back|restore) (?:the |your )?{_OURS}{_END}",
    )),
    re.I,
)

_FRESH = re.compile(
    "|".join((
        r"\b(?:keep|make|want|with|do) (?:everything|it all|all of it) (?:clean|fresh)\b",
        r"\b(?:clean|fresh|blank) (?:start|slate|look|take|eyes|research|session|context)\b",
        r"\bstart(?:ing|s)? (?:clean|fresh|over|anew|afresh|from scratch|from zero)\b",
        r"\bfrom scratch\b",
        r"\bwithout (?:the |any |your |our )?(?:old|previous|earlier|prior|past) (?:data|results|notes|findings|conclusions|research|knowledge|context)\b",
    )),
    re.I,
)

# Work whose result is wanted new, and words that ask instead for what earlier work gave or for how the work is done here.
_NEW_WORK = re.compile(
    r"\b(?:benchmark\w*|measur(?:e|es|ed|ing|ements?)|profil(?:e|es|ed|ing)|evaluat\w+|experiment\w*|research\w*|investigat\w+|survey\w*"
    r"|stud(?:y|ies|ied|ying)|analy[sz](?:e|es|ed|ing|is)|ablat\w+)\b",
    re.I,
)
_LOOKS_BACK = re.compile(
    r"\b(?:previous\w*|earlier|prior|baseline\w*|histor\w+|regress\w+|trend\w*|(?:than|as|from|did) before|in the past"
    r"|past (?:runs?|results?|benchmarks?|work|research|experiments?|measurements?)"
    r"|last (?:time|run|week|month|year|one|benchmark\w*|results?|experiment\w*|research|measurements?)"
    r"|old (?:results?|numbers?|figures?|data|benchmarks?|runs?|measurements?)|what we (?:found|had|got|measured|saw|did|know)"
    r"|memory says|your memory|notes? (?:say|says|said)|kanerva|remember\w*|recall(?:ed|s)?|did we|have we|we already)\b"
    # a question about the project, where a sentence opens
    r"|(?:^|[.!?:]\s+)[\"'\s]*(?:how (?:do|did|does|should|can|could|would) (?:we|i|you|one)|what(?:'s| is| are| was| were| did| do| does)"
    r"|where (?:is|are|do|does|did)|which (?:command|script|file))\b",
    re.I,
)

_SAID = r"(?:date|year|day|version|number|name|path|command|value|url|link|figure|price|fact|note|memory|answer|info|information|data)"

_CORRECTS = re.compile(
    "|".join((
        r"\b(?:that|this|it|that's|that’s|it's|it’s|you|you're|you’re|youre)(?: (?!not\b)\w+){0,3}?"
        r" (?:wrong|incorrect|inaccurate|outdated|stale|obsolete|out ?of ?date|not (?:right|correct|true|accurate)"
        r"|no longer (?:true|valid|the case|correct|right|accurate))\b",
        rf"\b{_SAID} (?:is|was|looks|seems)(?: \w+)? (?:wrong|incorrect|inaccurate|outdated|stale|old|out ?of ?date|not (?:right|correct|true|accurate))\b",
        rf"\b(?:wrong|incorrect|outdated|stale) {_SAID}\b",
        r"\byou (?:got|have|had|made|are getting) (?:it|that|this|the \w+) wrong\b",
        r"\b(?:you made|that(?:'s|’s| is| was)) (?:a|an) (?:mistake|error)\b",
        r"\bno[,.!]? (?:it|that|this|the \w+|today)(?:'s|’s| is| was| should be| must be)\b",
    )),
    re.I,
)


OWN_WORDS = 2000  # characters read at each end of a long prompt


def _own_words(prompt: str) -> str:
    """The part of a prompt its author wrote. A long prompt is mostly pasted material, and what it asks stands at its start or its end."""
    return prompt if len(prompt) <= 2 * OWN_WORDS else f"{prompt[:OWN_WORDS]}\n{prompt[-OWN_WORDS:]}"


def wants_pause(prompt: str) -> bool:
    """Whether the prompt asks for a session that memory stays out of."""
    return _PAUSE.search(_own_words(prompt)) is not None


def wants_resume(prompt: str) -> bool:
    """Whether the prompt brings memory back. A phrase that also reads as a pause, such as `do not use memory again`, does not."""
    return _RESUME.search(_own_words(prompt)) is not None and not wants_pause(prompt)


def wants_fresh(prompt: str) -> bool:
    """Whether the prompt asks for a fresh start in words that may or may not be about memory."""
    return _FRESH.search(_own_words(prompt)) is not None


def asks_new_work(prompt: str) -> bool:
    """Whether the prompt asks for a benchmark, a measurement or research to be done, and not for what an earlier one gave."""
    words = _own_words(prompt)
    return _NEW_WORK.search(words) is not None and _LOOKS_BACK.search(words) is None


def corrects(prompt: str) -> bool:
    """Whether the prompt says that something the agent said, or was told by a note, is wrong or out of date."""
    return _CORRECTS.search(_own_words(prompt)) is not None
