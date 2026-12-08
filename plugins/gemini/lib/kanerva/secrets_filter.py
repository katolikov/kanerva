"""Secret detection applied to everything before it reaches the store."""

from __future__ import annotations

import math
import re
from collections import Counter

PATTERNS: dict[str, re.Pattern[str]] = {
    "private-key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)"),
    "aws-access-key": re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    "github-token": re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{40,})\b"),
    "gitlab-token": re.compile(r"\bgl(?:pat|dt|rt|ptt|cbt|soat|ft|imt|agent)-[A-Za-z0-9_\-]{20,}"),
    "anthropic-key": re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{20,}"),
    "openai-key": re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_\-]{20,}"),
    "huggingface-token": re.compile(r"\bhf_[A-Za-z0-9]{30,}\b"),
    "slack-token": re.compile(r"\b(?:xox[abeprs]|xapp)-[A-Za-z0-9\-]{10,}"),
    "slack-webhook": re.compile(r"\bhttps://hooks\.slack\.com/(?:services|workflows|triggers)/[A-Za-z0-9/_\-]{20,}"),
    "discord-webhook": re.compile(r"\bhttps://(?:\w+\.)?discord(?:app)?\.com/api/webhooks/\d+/[A-Za-z0-9_\-]{20,}"),
    "stripe-key": re.compile(r"\b[sr]k_(?:live|test)_[A-Za-z0-9]{16,}"),
    "google-api-key": re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b"),
    "google-oauth-token": re.compile(r"\bya29\.[A-Za-z0-9_\-]{20,}"),
    "npm-token": re.compile(r"\bnpm_[A-Za-z0-9]{36}\b"),
    "pypi-token": re.compile(r"\bpypi-AgEIcHlwaS5vcmc[A-Za-z0-9_\-]{20,}"),
    "sendgrid-key": re.compile(r"\bSG\.[A-Za-z0-9_\-]{16,}\.[A-Za-z0-9_\-]{16,}"),
    "digitalocean-token": re.compile(r"\bdo[opr]_v1_[a-f0-9]{64}\b"),
    "telegram-bot-token": re.compile(r"\b\d{8,10}:AA[A-Za-z0-9_\-]{33}\b"),
    "jwt": re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}"),
    "url-credentials": re.compile(r"\b[a-z][a-z0-9+.\-]*://[^\s:/@]+:[^\s:/@]+@[^\s]+"),
    "auth-header": re.compile(r"(?i)\b(?:authorization\s*[:=]\s*[\"']?(?:bearer|basic|token)\s+|bearer\s+)[A-Za-z0-9._~+/\-]{16,}=*"),
}

_SECRET_WORD = r"pass(?:word|wd|phrase)?|secret|token|api[_-]?key|auth[_-]?key|access[_-]?key|private[_-]?key|credential"
_ASSIGNMENT = re.compile(
    rf"(?i)\b(?P<name>[\w\-]*(?:{_SECRET_WORD})s?[\w\-]*)[\"']?\s*[:=]\s*[\"']?(?P<value>[^\s\"',;]{{8,}})"
)
# Words that hold one of those and name no secret, and names of token counts. What is left of a name decides.
_ORDINARY_WORD = re.compile(r"(?i)tokeni[sz][a-z]*|(?:by|com|sur)pass[a-z]*|pass(?:ing|ed|es|ive|age|through|thru)|secretar[a-z]*")
_TOKEN_COUNT = re.compile(
    r"(?i)(?:\w+[_-])?tokens?[_-](?:count|budget|limit|length|len|size|usage|used|total|window|cost|rate)s?"
    r"|(?:\w+[_-])?(?:max|min|num|total|input|output|prompt|completion|cached|context)[_-]?tokens?"
)
_PLACEHOLDER_STARTS = ("$", "{", "<", "process.env", "os.environ", "~/", "./", "../")


def shannon_entropy(value: str) -> float:
    counts = Counter(value)
    return -sum(c / len(value) * math.log2(c / len(value)) for c in counts.values())


def find_secrets(text: str) -> list[tuple[str, int, int]]:
    """Return (kind, start, end) spans of probable secrets."""
    spans: list[tuple[str, int, int]] = []
    for kind, pattern in PATTERNS.items():
        spans.extend((kind, m.start(), m.end()) for m in pattern.finditer(text))
    for m in _ASSIGNMENT.finditer(text):
        name, value = m.group("name"), m.group("value")
        ordinary = _TOKEN_COUNT.fullmatch(name) or not re.search(f"(?i){_SECRET_WORD}", _ORDINARY_WORD.sub(" ", name))
        placeholder = value.startswith(_PLACEHOLDER_STARTS) or value.isdigit()
        if shannon_entropy(value) >= 2.5 and not placeholder and not ordinary:
            spans.append(("assigned-secret", m.start("value"), m.end("value")))
    return spans


def redact(text: str) -> tuple[str, list[str]]:
    """Replace secret spans with typed placeholders; returns the text and the kinds found."""
    spans = sorted(find_secrets(text), key=lambda s: s[1])
    kinds: list[str] = []
    out: list[str] = []
    cursor = 0
    for kind, start, end in spans:
        if start < cursor:
            continue
        out.append(text[cursor:start])
        out.append(f"[REDACTED:{kind}]")
        cursor = end
        kinds.append(kind)
    out.append(text[cursor:])
    return "".join(out), kinds
