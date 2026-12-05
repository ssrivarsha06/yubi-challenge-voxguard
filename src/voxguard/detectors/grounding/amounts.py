"""Monetary amount extraction over normalised text (Indian formats, Decimal-exact).

Currency-marked amounts always count: ``₹12,500``, ``rs. 12,500``, ``inr 12,500.00``, ``12,500 rupees``,
``12500/-``, ``rupees 12500 only``, ``1.25 lakh``, ``2 crore``, ``12.5k``, ``1 lakh 25 thousand``,
``12487 rupees 50 paise``. An unmarked number counts only if it is >= 100 and one of the three tokens
before it is a money cue ("your emi of 12500"), so "15 days", "5th", "1800 266 1234" never do.
Spoken amounts arrive here already converted to digits by ``normalize``.
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

from voxguard.analysis import AmountMention
from voxguard.detectors.base import Span
from voxguard.detectors.grounding.checks import q
from voxguard.normalize.text import NormalizedText

_NUM = r"\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_AMOUNT_RE = re.compile(
    rf"(?P<pre>(?:₹|\brs\b\.?|\binr\b|\brupees?\b|\brupaye\b|\brupay\b)\s?)?"
    rf"(?<![\w.,/:+])(?P<num>{_NUM})"
    r"(?:\s?(?P<unit>lakhs?|lacs?|crores?|thousand|k)\b"
    r"(?:\s(?P<num2>\d+(?:\.\d+)?)\s?(?P<unit2>thousand|k)\b)?)?"
    r"(?P<post>\s?(?:rupees?\b|rupaye\b|rupay\b|rs\b\.?|inr\b|/-))?"
    r"(?:\s?(?:and\s)?(?P<paise>\d{1,2})\s?paise\b)?"
    r"(?:\s?only\b)?"
)
_MULT = {"lakh": 100_000, "lakhs": 100_000, "lac": 100_000, "lacs": 100_000, "crore": 10_000_000,
         "crores": 10_000_000, "thousand": 1000, "k": 1000}
_MONEY_UNITS = {"lakh", "lakhs", "lac", "lacs", "crore", "crores", "k"}
_CUES = {"emi", "emis", "amount", "outstanding", "balance", "dues", "due", "pay", "paying", "paid", "payment",
         "fee", "fees", "penalty", "charges", "charge", "settle", "settlement", "minimum", "total", "overdue",
         "installment", "instalment", "outstandings", "pending",
         "manage", "transfer", "send", "deposit", "arrange", "afford"}
_NOT_MONEY_AFTER = re.compile(r"\s?(?:%|percent|st\b|nd\b|rd\b|th\b|days?\b|months?\b|years?\b|hours?\b|"
                              r"minutes?\b|emis\b|calls?\b|times\b|:\d|/\d|-\d)")
_WORD_RE = re.compile(r"[a-z]+")


def _has_cue(text: str, start: int) -> bool:
    words = _WORD_RE.findall(text[max(0, start - 40):start])
    return any(w in _CUES for w in words[-3:])


def extract_amounts(nt: NormalizedText, turn_id: int, *, lenient: bool = False) -> list[AmountMention]:
    """Every money amount in the turn, sorted by start; spans are ORIGINAL offsets.

    ``lenient`` (used for CUSTOMER turns) accepts unmarked numbers >= 100 without a money cue: customer
    amounts only widen what the agent may echo, so recall matters more than precision there.
    """
    text = nt.text
    out: list[AmountMention] = []
    for m in _AMOUNT_RE.finditer(text):
        num = m.group("num")
        digits_only = num.replace(",", "").replace(".", "")
        if len(digits_only) >= 10 and "," not in num:
            continue  # phone numbers, ids, PII - never money
        unit, unit2 = m.group("unit"), m.group("unit2")
        marked = bool(m.group("pre") or m.group("post") or (unit in _MONEY_UNITS))
        if not marked and _NOT_MONEY_AFTER.match(text, m.end("num")):
            continue
        try:
            value = Decimal(num.replace(",", "")) * _MULT.get(unit or "", 1)
            if m.group("num2"):
                value += Decimal(m.group("num2")) * _MULT[unit2]
            if m.group("paise"):
                value += Decimal(m.group("paise")) / 100
        except InvalidOperation:
            continue
        if not marked and (value < 100 or not (lenient or _has_cue(text, m.start()))):
            continue
        start, end = m.start(), m.end()
        while end > start and text[end - 1] == " ":
            end -= 1
        s, e = nt.to_original_span(start, end)
        out.append(AmountMention(span=Span(turn_id, s, e), value=q(value), raw=text[start:end]))
    return out
