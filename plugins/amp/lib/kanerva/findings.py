"""Which notes record what earlier work measured or found.

Such a note is history. It answers a question about that work, and it is no material for work of the same kind done anew:
an agent that is asked for a new benchmark and shown the numbers of the last one carries them into the new result. A note
counts when it gives a quantity and reads as an outcome and not as a rule for how the work is done: `the parser took
40 ms at p99` is a finding, and `benchmarks use a 30 s warm-up` is not.

The test is one of wording, so it errs both ways. A note it misses is still covered by what the agent is told: to produce
new results fresh. A note it takes wrongly is still found by a prompt that asks about it.
"""

from __future__ import annotations

import re

_NUMBER = r"\d[\d,.]*\s?"
# A number with a unit of time, rate, share, ratio or size, or a share written out as `0.81` or `235 of 480`.
_MEASURED = re.compile(
    _NUMBER + r"(?:%|percent\b|ms\b|µs\b|ns\b|s\b|sec(?:ond)?s?\b|min(?:ute)?s?\b|hours?\b|[kmgt]i?b\b|x\b|rps\b|qps\b|fps\b|it/s\b|tok/s\b)"
    r"|\b\d+ (?:of|out of) \d+\b|(?<![\w.])0?\.\d{2,}\b",
    re.I,
)
_COUNTED = re.compile(
    _NUMBER + r"(?:tok(?:en)?s?|requests?|queries|items|rows|ops|calls|samples|documents|docs|pages|images|frames|steps|points)\b", re.I,
)
_RESULT = re.compile(
    r"\b(?:benchmark\w*|result\w*|measur\w+|profil\w+|timing\w*|scor\w+|accurac\w+|precision|recall|f1|latenc\w+|throughput|p\d{2}"
    r"|speed-?up|research\w*|finding\w*|experiment\w*|evaluat\w+|ablation\w*|outperform\w*|improv\w+|regress\w+|error rate|win rate)\b",
    re.I,
)
# Words that say a quantity was observed. The first set says so of any measured quantity, the second only of a result.
_OBSERVED = re.compile(
    r"\b(?:took|reach(?:ed|es)|achiev\w+|gave|scored|measured|yield(?:ed|s)|came (?:out|in)|went from|dropped|rose|fast(?:er|est)|slow(?:er|est))\b", re.I,
)
_REPORTED = re.compile(r"\b(?:was|were|got|finished|showed?|found|result(?:s|ed))\b", re.I)
_RULE = re.compile(
    r"\b(?:must|should|always|never|use[sd]?|using|convention|rule|require[sd]?|needs? to|set to|by default|defaults?|wait\w*|retr(?:y|ies)"
    r"|timeouts?|delay\w*|interval|limit\w*|budget\w*|threshold\w*|at most|at least|up to|no more than|maximum|minimum|every)\b",
    re.I,
)


def is_finding(text: str) -> bool:
    """Whether a note records what earlier work measured or found."""
    measured = len(_MEASURED.findall(text))
    quantities = measured + len(_COUNTED.findall(text))
    if not quantities:
        return False
    result, observed = _RESULT.search(text) is not None, _OBSERVED.search(text) is not None
    if (observed and (result or measured)) or (result and _REPORTED.search(text) is not None):
        return True
    return quantities >= 2 and _RULE.search(text) is None and (result or measured >= 2)
