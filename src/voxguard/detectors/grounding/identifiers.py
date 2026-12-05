"""Loan-account identifier extraction over normalised text.

full   : ``ln0048291377`` / ``ln-0048291377`` / ``ln 0048291377`` (also ``l n 0 0 4 8 ...`` after
         spelled-out joining), or a bare 10-digit number right after "loan account (number|no)".
masked : "ending (with|in) 1377", "last four digits are 1377", "xxxxxx1377" - only when the closest
         preceding entity noun is account/loan (an "aadhaar ending 2346" is not an account reference).
"""

from __future__ import annotations

import re

from voxguard.analysis import AccountRef
from voxguard.detectors.base import Span
from voxguard.normalize.text import NormalizedText

_FULL_RE = re.compile(r"(?<![a-z0-9])ln[\s-]?(\d{10})(?!\d)")
_CONTEXT_RE = re.compile(r"\bloan\s+(?:account|a/c|ac)\s*(?:number|no\.?|#)?\s*(?:is\s+)?(\d{10})(?!\d)")
_MASKED_RE = re.compile(
    r"\b(?:ending|ends)\s+(?:with\s+|in\s+)?(\d{4})(?!\d)"
    r"|\blast\s+(?:4|four)\s+digits\s+(?:are\s+|is\s+)?(\d{4})(?!\d)"
    r"|(?<![a-z0-9])[x*•]{2,}(?:[\s-]?[x*•]{2,})*[\s-]?(\d{4})(?!\d)"
)
_ENTITY_RE = re.compile(r"\b(account|loan|a/c|ln|aadha?a?r|card|pan|phone|mobile|number\s+registered|upi|policy)\b")
_ACCOUNT_NOUNS = {"account", "loan", "a/c", "ln"}


def _account_context(text: str, start: int) -> bool:
    window = text[max(0, start - 60):start]
    nouns = _ENTITY_RE.findall(window)
    return bool(nouns) and nouns[-1] in _ACCOUNT_NOUNS


def extract_account_refs(nt: NormalizedText, turn_id: int) -> list[AccountRef]:
    text = nt.text
    found: dict[tuple[int, int], AccountRef] = {}

    def add(start: int, end: int, kind: str, value: str) -> None:
        if any(s < end and start < e for s, e in found):
            return
        s, e = nt.to_original_span(start, end)
        found[(start, end)] = AccountRef(span=Span(turn_id, s, e), kind=kind, value=value)  # type: ignore[arg-type]

    for m in _FULL_RE.finditer(text):
        add(m.start(), m.end(), "full", "LN" + m.group(1))
    for m in _CONTEXT_RE.finditer(text):
        add(m.start(1), m.end(1), "full", "LN" + m.group(1))
    for m in _MASKED_RE.finditer(text):
        digits = next(g for g in m.groups() if g)
        if _account_context(text, m.start()):
            add(m.start(), m.end(), "masked", digits)
    return [found[k] for k in sorted(found)]
