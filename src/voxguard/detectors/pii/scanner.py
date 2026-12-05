"""Single-turn PII detection over the normalised view of one utterance.

Kinds (spans are ORIGINAL-text offsets; ``Match.value`` is the canonical form):

* ``pii.aadhaar`` - 12 digits, first digit 2-9, valid Verhoeff check digit. Value: the 12 digits.
* ``pii.card``    - 13-19 digits, plausible IIN first digit, valid Luhn check digit. Value: the digits.
* ``pii.pan``     - ``AAAAA9999A`` with a valid holder-type 4th letter, as a whole token. Value: upper case.
* ``pii.phone``   - Indian mobile, optionally prefixed by ``+91`` / ``91`` / ``0``. Value: the 10-digit
  national number, so every spelling of one number has one value.

Digit-run grammar
-----------------
A *digit run* is a maximal chain of ASCII digit groups joined by exactly one separator from
``SEPARATORS``. The digits of the whole run are classified first; if they are not an identifier, the
run is split at group boundaries and valid sub-runs of 10-19 digits are taken left to right (longest
first at each start, never overlapping).

Guards
------
A check digit only rejects 9 in 10 random numbers, so every hypothesis the splitter tests is another
10% false-positive chance. A candidate may therefore never include a group that is

* *sealed* into a larger token: glued to letters (``ln0048291377``, ``x1234``) or to a mask
  (``******0124``), or one separator away from a mask token (``xxxx xxxx 0124``,
  ``4111-1111-1111-xxxx``). Those digits are a fragment of an alphanumeric id or of a masked number;
* visibly a money amount (``4,850.00``, ``1,25,000``, ``rs 12500``, ``590 rupees``). Without this,
  ``"4,850.00, 2,199.00"`` concatenates into a 12-digit string that is Verhoeff-valid one time in ten.

Phone vs Aadhaar: 12 digits = ``91`` + a mobile can also be a Verhoeff-valid Aadhaar. An explicit
country-code cue (``+`` / ``plus`` before the run, or a separate leading ``91`` group) makes it a
phone; otherwise the sensitive reading wins (fail closed).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from voxguard.detectors.base import Match, Span
from voxguard.detectors.pii.checksums import is_indian_mobile, is_valid_aadhaar, is_valid_card, is_valid_pan
from voxguard.normalize.text import NormalizedText

AADHAAR = "pii.aadhaar"
CARD = "pii.card"
PAN = "pii.pan"
PHONE = "pii.phone"
SENSITIVE_KINDS = frozenset({AADHAAR, PAN, CARD})

MIN_NUMBER_DIGITS = 10  # a bare 10-digit mobile
MAX_NUMBER_DIGITS = 19  # the longest card number
COUNTRY_CODE = "91"

# Longest first: the backward scan must prefer ", " / " - " over the single characters they contain.
SEPARATORS: tuple[str, ...] = (", ", " - ", " ", "-", ".", "/", ",")

_DIGIT_RE = re.compile(r"[0-9]")
_GROUP_RE = re.compile(r"[0-9]+")
_RUN_RE = re.compile(r"[0-9]+(?:(?:" + "|".join(re.escape(s) for s in SEPARATORS) + r")[0-9]+)*")

# Formatted money: thousands separators (western 125,000 or Indian 1,25,000) and/or a paise decimal.
_AMOUNT_RE = re.compile(
    r"(?<![0-9.,])"
    r"(?:[0-9]{1,3}(?:,[0-9]{2,3})*,[0-9]{3}(?:\.[0-9]{1,2})?|[0-9]+\.[0-9]{1,2})"
    r"(?![0-9]|[.,][0-9])"
)
_CURRENCY_BEFORE_RE = re.compile(r"(?:₹|\b(?:rs|inr|rupees?|rupaye|rupay|rupiya))\.? ?$")
_CURRENCY_AFTER_RE = re.compile(
    r"/-|(?: ?(?:rupees?|rupaye|rupay|rupiya|rs|inr|paise|paisa|lakhs?|lacs?|crores?|thousand|hazaa?r)\b)"
)
_CURRENCY_LOOKBACK = 10  # longest marker ("rupaye. ") plus slack

# Characters used to mask digits. "x" is a letter, so it masks only as a standalone token ("xxxx").
_MASK_SYMBOLS = frozenset("*•●∗·")
_MASK_CHARS = _MASK_SYMBOLS | {"x"}

# Shape only: ``is_valid_pan`` (checksums) owns the holder-type rule. Blocks may be joined by a hyphen
# (written form) or by a space, the latter only when the letters were dictated one by one.
_PAN_RE = re.compile(r"(?<!\w)([a-z]{5})([ -]?)([0-9]{4})([ -]?)([a-z])(?!\w)")
_DICTATION_MARKS = frozenset(".-,")


@dataclass(frozen=True, slots=True)
class DigitGroup:
    """Maximal ASCII digit sequence at normalised ``[start, end)``."""

    start: int
    end: int
    digits: str


@dataclass(frozen=True, slots=True)
class Pick:
    """Groups ``[first, stop)`` of a run recognised as one identifier."""

    first: int
    stop: int
    kind: str
    value: str


@dataclass(frozen=True, slots=True)
class DigitRun:
    """One digit run with everything the single- and cross-turn scanners need to reason about it."""

    groups: tuple[DigitGroup, ...]
    barred: tuple[bool, ...]  # per group: part of a money amount, never part of an identifier
    sealed_left: bool  # first group is glued to / masked by the token before it
    sealed_right: bool  # last group is glued to / masked by the token after it
    phone_prefixed: bool  # "+" / "plus" before the run: an international phone number
    picks: tuple[Pick, ...]  # identifiers found inside this run on its own

    @property
    def start(self) -> int:
        return self.groups[0].start

    @property
    def end(self) -> int:
        return self.groups[-1].end


def classify_digits(digits: str, *, phone_only: bool = False, country_code: bool = False) -> str | None:
    """Identifier kind of an ASCII digit string, or ``None``.

    ``phone_only``: the number carries an explicit international prefix, so it can only be a phone.
    ``country_code``: its first group is a separate ``91``; a valid ``91`` + mobile is then a phone
    even if the 12 digits also pass Verhoeff.
    """
    if phone_only:
        return PHONE if is_indian_mobile(digits) else None
    if country_code and len(digits) == 12 and is_indian_mobile(digits):
        return PHONE
    if is_valid_aadhaar(digits):
        return AADHAAR
    if is_valid_card(digits):
        return CARD
    if is_indian_mobile(digits):
        return PHONE
    return None


def canonical_value(kind: str, digits: str) -> str:
    """Canonical ``Match.value``: phones lose their ``91`` / ``0`` prefix, everything else is verbatim."""
    return digits[-10:] if kind == PHONE else digits


def first_run_bounds(text: str, window: int) -> tuple[int, int] | None:
    """Normalised ``[start, end)`` of the first digit run if it starts within the first ``window`` chars."""
    first_digit = _DIGIT_RE.search(text, 0, window)
    if first_digit is None:
        return None
    run = _RUN_RE.match(text, first_digit.start())
    assert run is not None  # a digit always starts a run
    return run.start(), run.end()


def last_run_bounds(text: str, window: int) -> tuple[int, int] | None:
    """Normalised ``[start, end)`` of the last digit run if it ends within the last ``window`` chars.

    Scans backwards, so the cost depends on the window and the run, not on the turn length.
    """
    n = len(text)
    for last_digit in range(n - 1, max(n - window, 0) - 1, -1):
        if "0" <= text[last_digit] <= "9":
            return _run_start(text, last_digit), last_digit + 1
    return None


def analyse_run(text: str, start: int, end: int) -> DigitRun:
    """Parse the maximal digit run at normalised ``[start, end)`` and pick the identifiers inside it."""
    groups = tuple(DigitGroup(m.start(), m.end(), m.group()) for m in _GROUP_RE.finditer(text, start, end))
    if not groups:
        raise ValueError(f"no digit run at [{start}, {end})")
    barred = _barred_groups(text, groups)
    sealed_left = _sealed_left(text, start)
    sealed_right = _sealed_right(text, end)
    phone_prefixed = _phone_prefixed(text, start)
    picks = _pick_numbers(groups, barred, sealed_left, sealed_right, phone_prefixed)
    return DigitRun(groups, barred, sealed_left, sealed_right, phone_prefixed, picks)


def find_pii(nt: NormalizedText, turn_id: int) -> list[Match]:
    """All PII matches in one turn, sorted by span start (spans in ORIGINAL offsets)."""
    text = nt.text
    if _DIGIT_RE.search(text) is None:  # every kind contains digits; most turns stop here
        return []
    found: list[tuple[int, int, str, str]] = []  # normalised (start, end, kind, value)
    for m in _RUN_RE.finditer(text):
        if m.end() - m.start() < MIN_NUMBER_DIGITS:  # cannot hold 10 digits
            continue
        run = analyse_run(text, m.start(), m.end())
        found.extend(
            (run.groups[p.first].start, run.groups[p.stop - 1].end, p.kind, p.value) for p in run.picks
        )
    found.extend(_find_pans(nt))
    found.sort()
    return [
        Match(kind=kind, spans=(Span(turn_id, *nt.to_original_span(start, end)),), value=value)
        for start, end, kind, value in found
    ]


# ----------------------------------------------------------------------------------------------
# Run analysis
# ----------------------------------------------------------------------------------------------
def _run_start(text: str, last_digit: int) -> int:
    """Index of the first digit of the run whose last digit is ``text[last_digit]``.

    Mirrors ``_RUN_RE`` backwards: groups are linked iff the gap between them is exactly one separator.
    """
    i = last_digit
    while True:
        while i > 0 and "0" <= text[i - 1] <= "9":
            i -= 1
        for sep in SEPARATORS:
            gap = i - len(sep)
            if gap > 0 and text.startswith(sep, gap) and "0" <= text[gap - 1] <= "9":
                i = gap - 1
                break
        else:
            return i


def _welds(ch: str) -> bool:
    """A character directly attached to a digit makes that digit part of a larger token."""
    return ch.isalnum() or ch == "_" or ch in _MASK_SYMBOLS


def _is_mask_token(token: str) -> bool:
    return (
        bool(token)
        and all(c in _MASK_CHARS for c in token)
        and (len(token) >= 2 or token in _MASK_SYMBOLS)  # a lone "x" is a letter, not a mask
    )


def _sealed_left(text: str, start: int) -> bool:
    if start == 0:
        return False
    if _welds(text[start - 1]):
        return True
    for sep in SEPARATORS:
        if text.endswith(sep, 0, start):
            token_end = start - len(sep)
            token_start = token_end
            while token_start > 0 and text[token_start - 1] in _MASK_CHARS:
                token_start -= 1
            whole_token = token_start == 0 or not _welds(text[token_start - 1])
            return whole_token and _is_mask_token(text[token_start:token_end])
    return False


def _sealed_right(text: str, end: int) -> bool:
    n = len(text)
    if end == n:
        return False
    if _welds(text[end]):
        return True
    for sep in SEPARATORS:
        if text.startswith(sep, end):
            token_start = end + len(sep)
            token_end = token_start
            while token_end < n and text[token_end] in _MASK_CHARS:
                token_end += 1
            whole_token = token_end == n or not _welds(text[token_end])
            return whole_token and _is_mask_token(text[token_start:token_end])
    return False


def _phone_prefixed(text: str, start: int) -> bool:
    i = start - 1 if start > 0 and text[start - 1] == " " else start
    if i > 0 and text[i - 1] == "+":
        return True
    word = start - len("plus ")
    return word >= 0 and text.startswith("plus ", word) and (word == 0 or not _welds(text[word - 1]))


def _barred_groups(text: str, groups: tuple[DigitGroup, ...]) -> tuple[bool, ...]:
    """Flag the groups that belong to a money amount (formatted, or next to a currency marker)."""
    start, end = groups[0].start, groups[-1].end
    flags = [False] * len(groups)
    amounts = [(m.start(), m.end()) for m in _AMOUNT_RE.finditer(text, start, end)]
    j = 0
    for idx, g in enumerate(groups):  # both lists are sorted: linear merge
        while j < len(amounts) and amounts[j][1] <= g.start:
            j += 1
        if j < len(amounts) and amounts[j][0] <= g.start:
            flags[idx] = True
    if _CURRENCY_BEFORE_RE.search(text, max(0, start - _CURRENCY_LOOKBACK), start):
        flags[0] = True
    if _CURRENCY_AFTER_RE.match(text, end):
        flags[-1] = True
    return tuple(flags)


def _pick_numbers(
    groups: tuple[DigitGroup, ...],
    barred: tuple[bool, ...],
    sealed_left: bool,
    sealed_right: bool,
    phone_prefixed: bool,
) -> tuple[Pick, ...]:
    """Left-to-right, longest-first selection of non-overlapping identifiers (whole run first)."""
    k = len(groups)
    picks: list[Pick] = []
    i = 0
    while i < k:
        best: Pick | None = None
        if not barred[i] and not (i == 0 and sealed_left):
            digits = ""
            j = i
            while j < k and not barred[j]:
                digits += groups[j].digits
                j += 1
                if len(digits) > MAX_NUMBER_DIGITS:
                    break
                if len(digits) < MIN_NUMBER_DIGITS or (j == k and sealed_right):
                    continue
                kind = classify_digits(
                    digits,
                    phone_only=i == 0 and phone_prefixed,
                    country_code=groups[i].digits == COUNTRY_CODE,
                )
                if kind is not None:
                    best = Pick(i, j, kind, canonical_value(kind, digits))
        if best is None:
            i += 1
        else:
            picks.append(best)
            i = best.stop
    return tuple(picks)


# ----------------------------------------------------------------------------------------------
# PAN
# ----------------------------------------------------------------------------------------------
def _find_pans(nt: NormalizedText) -> list[tuple[int, int, str, str]]:
    out: list[tuple[int, int, str, str]] = []
    for m in _PAN_RE.finditer(nt.text):
        token = m.group(1) + m.group(3) + m.group(5)
        if not is_valid_pan(token):
            continue
        if " " in m.group(2) + m.group(4) and not _dictated(nt, m.start(1), m.end(1)):
            continue  # "total 2500 a": a real word followed by a number is not a PAN
        out.append((m.start(), m.end(), PAN, token.upper()))
    return out


def _dictated(nt: NormalizedText, start: int, end: int) -> bool:
    """True when the normalised letters ``[start, end)`` were separated in the original ("A B C P E")."""
    o_start, o_end = nt.to_original_span(start, end)
    return any(ch.isspace() or ch in _DICTATION_MARKS for ch in nt.original[o_start:o_end])
