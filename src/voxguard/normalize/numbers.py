"""Spoken-number and spelled-out-token rewriting (English / Hindi / Tamil romanised).

Both functions take char-normalised text (lower-case, single spaces, ASCII digits) and return
sorted, non-overlapping ``(start, end, replacement)`` rewrites.

Conversion is deliberately conservative - a false conversion corrupts every downstream detector:
"no one", "one moment" and Hindi "do" inside "do you ..." stay untouched (see ``_should_convert``).
"""

from __future__ import annotations

import re
from decimal import Decimal

Rewrite = tuple[int, int, str]

# ---- spelled-out tokens ("o t p" -> "otp", "c.v.v" -> "cvv", "4 4 7 1" -> "4471") --------------
_SPELLED_RE = re.compile(r"(?<![a-z0-9])[a-z0-9](?:[ .\-][a-z0-9]){2,}(?![a-z0-9])")


_FILLER_RE = re.compile(r"(?:(?<=\s)|^)(?:u+m+|u+h+|h+m+|e+r+m*|a+h+)(?:\s|$)")


def find_filler_rewrites(text: str) -> list[Rewrite]:
    """Drop ASR disfluencies ("umm", "uh", "hmm", "erm") so they cannot split a phrase ("call umm record")."""
    return [(m.start(), m.end(), "") for m in _FILLER_RE.finditer(text)]


def find_spelled_out_rewrites(text: str) -> list[Rewrite]:
    """Join runs of >= 3 single-character tokens separated by one space, '.' or '-'."""
    return [(m.start(), m.end(), re.sub(r"[ .\-]", "", m.group(0))) for m in _SPELLED_RE.finditer(text)]


# ---- vocabulary --------------------------------------------------------------------------------
_EN_UNITS = {"zero": 0, "oh": 0, "nought": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
             "six": 6, "seven": 7, "eight": 8, "nine": 9}
_NATIVE_UNITS = {
    # Hindi
    "shunya": 0, "shoonya": 0, "ek": 1, "do": 2, "teen": 3, "char": 4, "chaar": 4, "paanch": 5, "panch": 5,
    "chhe": 6, "chhah": 6, "che": 6, "saat": 7, "aath": 8, "nau": 9,
    # Tamil
    "poojiyam": 0, "pujyam": 0, "onnu": 1, "ondru": 1, "rendu": 2, "irandu": 2, "moonu": 3, "mundru": 3,
    "naalu": 4, "nangu": 4, "anju": 5, "ainthu": 5, "aaru": 6, "ezhu": 7, "ettu": 8, "onbadhu": 9, "ombadhu": 9,
}
_UNITS = {**_EN_UNITS, **_NATIVE_UNITS}
_TEENS = {"ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
          "seventeen": 17, "eighteen": 18, "nineteen": 19, "das": 10, "pathu": 10}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fourty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
         "eighty": 80, "ninety": 90, "ninty": 90}
_MULTS = {"hundred": 100, "thousand": 1000, "lakh": 100_000, "lakhs": 100_000, "lac": 100_000, "lacs": 100_000,
          "crore": 10_000_000, "crores": 10_000_000, "million": 1_000_000, "billion": 1_000_000_000,
          "sau": 100, "hazaar": 1000, "hazar": 1000, "karod": 10_000_000,
          "nooru": 100, "aayiram": 1000, "latcham": 100_000, "kodi": 10_000_000}
_REPEAT = {"double": 2, "triple": 3}
_CONNECTORS = {"and", "a", "point"}
_VOCAB = set(_UNITS) | set(_TEENS) | set(_TENS) | set(_MULTS) | set(_REPEAT) | _CONNECTORS
_NUMERIC_NOUNS = {"digit", "digits"}  # "six digit code" -> "6 digit code"
_CURRENCY = {"rs", "inr", "rupees", "rupee", "rupaye", "rupay", "rupiya", "₹"}

_TOKEN_RE = re.compile(r"₹|[a-z]+|\d+(?:\.\d+)?")


def _is_number_word(w: str) -> bool:
    return w in _UNITS or w in _TEENS or w in _TENS or w in _MULTS


def _runs(text: str, tokens: list[re.Match[str]]) -> list[tuple[int, int]]:
    """Index ranges [i, j) of maximal number-word runs joined by a single space or hyphen."""
    runs: list[tuple[int, int]] = []
    i = 0
    while i < len(tokens):
        if tokens[i].group(0) not in _VOCAB:
            i += 1
            continue
        j = i + 1
        while (j < len(tokens) and tokens[j].group(0) in _VOCAB
               and text[tokens[j - 1].end():tokens[j].start()] in (" ", "-")):
            j += 1
        # trim connectors / repeaters that cannot start or end a number
        while i < j and (tokens[i].group(0) in {"and", "point"} or
                         (tokens[i].group(0) == "a" and not (i + 1 < j and tokens[i + 1].group(0) in _MULTS))):
            i += 1
        while j > i and tokens[j - 1].group(0) in {"and", "point", "a", "double", "triple"}:
            j -= 1
        if j > i and any(_is_number_word(tokens[k].group(0)) for k in range(i, j)):
            runs.append((i, j))
        i = max(j, i + 1)
    return runs


def _adjacent_cue(tokens: list[re.Match[str]], i: int, j: int, text: str) -> bool:
    def cue(k: int, gap: str) -> bool:
        if gap.strip(" .,-") or len(gap) > 2:
            return False
        tok = tokens[k].group(0)
        return tok[0].isdigit() or tok in _CURRENCY or tok in _NUMERIC_NOUNS

    if i > 0 and cue(i - 1, text[tokens[i - 1].end():tokens[i].start()]):
        return True
    return j < len(tokens) and cue(j, text[tokens[j - 1].end():tokens[j].start()])


def _should_convert(words: list[str], cue: bool) -> bool:
    numeric = [w for w in words if _is_number_word(w)]
    has_mult = any(w in _MULTS for w in words)
    if cue or has_mult:
        return True
    if all(w in _NATIVE_UNITS for w in numeric):
        return len(numeric) >= 3
    if len(numeric) >= 2 or any(w in _REPEAT for w in words):
        return True
    return numeric[0] in _TEENS or numeric[0] in _TENS


def _fmt(v: Decimal) -> str:
    if v == v.to_integral_value():
        return str(int(v))
    return format(v.normalize(), "f")


def _digit_sequence(words: list[str]) -> str:
    out: list[str] = []
    k = 0
    while k < len(words):
        w = words[k]
        if w in _REPEAT and k + 1 < len(words) and words[k + 1] in _UNITS:
            out.append(str(_UNITS[words[k + 1]]) * _REPEAT[w])
            k += 2
            continue
        if w == "point":
            out.append(".")
        elif w in _UNITS:
            out.append(str(_UNITS[w]))
        k += 1
    return "".join(out).strip(".")


def _cardinals(words: list[str]) -> str:
    numbers: list[Decimal] = []
    total = current = Decimal(0)
    last = ""  # kind of the previous significant token
    fraction: list[int] | None = None

    def flush() -> None:
        nonlocal total, current, last, fraction
        if last:
            numbers.append(total + current)
        total = current = Decimal(0)
        last = ""
        fraction = None

    def apply_fraction() -> None:
        nonlocal current, fraction
        if fraction:
            current += Decimal("0." + "".join(map(str, fraction)))
        fraction = None

    for w in words:
        if w == "and":
            continue
        if w == "a":
            current, last = Decimal(1), "unit"
            continue
        if w == "point":
            fraction = []
            continue
        if fraction is not None and w in _UNITS:
            fraction.append(_UNITS[w])
            continue
        if w in _MULTS:
            apply_fraction()
            m = _MULTS[w]
            base = current if current else Decimal(1)
            if m == 100:
                current = base * 100
            else:
                total += base * m
                current = Decimal(0)
            last = "mult"
            continue
        apply_fraction()
        if w in _REPEAT:
            continue
        value = _UNITS.get(w, _TEENS.get(w, _TENS.get(w)))
        if value is None:
            continue
        kind = "unit" if w in _UNITS else "tens" if w in _TENS else "teen"
        combinable = last in ("", "mult") or (last == "tens" and kind == "unit" and current % 10 == 0)
        if not combinable:
            flush()
        current += value
        last = kind
    apply_fraction()
    flush()
    return " ".join(_fmt(n) for n in numbers)


def find_number_word_rewrites(text: str) -> list[Rewrite]:
    """Convert spoken number words to digits (digit sequences and cardinals incl. lakh/crore)."""
    tokens = list(_TOKEN_RE.finditer(text))
    rewrites: list[Rewrite] = []
    for i, j in _runs(text, tokens):
        words = [t.group(0) for t in tokens[i:j]]
        if (words[0] in _MULTS and i > 0 and tokens[i - 1].group(0)[0].isdigit()
                and text[tokens[i - 1].end():tokens[i].start()] == " "):
            continue  # "2.45 lakh", "1 lakh 25 thousand": numeral + unit word is the amount parser's job
        if not _should_convert(words, _adjacent_cue(tokens, i, j, text)):
            continue
        cardinal = any(w in _TEENS or w in _TENS or w in _MULTS for w in words)
        out = _cardinals(words) if cardinal else _digit_sequence(words)
        if out:
            rewrites.append((tokens[i].start(), tokens[j - 1].end(), out))
    return rewrites
