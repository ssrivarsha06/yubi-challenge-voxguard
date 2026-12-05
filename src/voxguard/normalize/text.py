"""Offset-preserving text normalisation.

Detectors run on a *normalised* view of each utterance (lower-case, homoglyphs folded, zero-width
characters removed, any-script digits mapped to ASCII, spoken numbers converted to digits...), but
every violation must point at an exact span of the *original* transcript. ``NormalizedText``
carries, for every normalised character ``i``, the half-open original span
``[starts[i], ends[i])`` that produced it, so any normalised match maps back losslessly.

Map invariants (property-tested):
  * ``len(starts) == len(ends) == len(text)``
  * ``0 <= starts[i] < ends[i] <= len(original)``
  * ``starts`` and ``ends`` are non-decreasing
"""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

from voxguard.normalize.confusables import CONFUSABLES, find_digit_context_rewrites
from voxguard.normalize.numbers import (
    find_filler_rewrites,
    find_number_word_rewrites,
    find_spelled_out_rewrites,
)

# (start, end, replacement) over NormalizedText.text coordinates, half-open, non-overlapping.
Rewrite = tuple[int, int, str]


@dataclass(frozen=True, slots=True)
class NormalizedText:
    original: str
    text: str
    starts: tuple[int, ...]
    ends: tuple[int, ...]

    def __post_init__(self) -> None:
        if not (len(self.starts) == len(self.ends) == len(self.text)):
            raise ValueError("offset maps must have exactly one entry per normalised character")

    def to_original_span(self, start: int, end: int) -> tuple[int, int]:
        """Map normalised ``[start, end)`` (non-empty) to the original ``[s, e)``."""
        if not (0 <= start < end <= len(self.text)):
            raise ValueError(f"invalid normalised span [{start}, {end}) for length {len(self.text)}")
        return self.starts[start], self.ends[end - 1]

    def original_slice(self, start: int, end: int) -> str:
        s, e = self.to_original_span(start, end)
        return self.original[s:e]

    @classmethod
    def identity(cls, text: str) -> NormalizedText:
        return cls(text, text, tuple(range(len(text))), tuple(range(1, len(text) + 1)))


_PUNCT: dict[str, str] = {
    "‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'", "´": "'", "`": "'",
    "“": '"', "”": '"', "„": '"', "″": '"',
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "―": "-", "−": "-",
    "…": "...",
}
_WS_CONTROLS = frozenset("\t\n\r\x0b\x0c\x1c\x1d\x1e\x1f\x85")


@lru_cache(maxsize=8192)
def _normalize_char(ch: str) -> str:
    """Normalise one original character into zero or more output characters."""
    cat = unicodedata.category(ch)
    if cat == "Cf":  # zero-width space/joiners, BOM, soft hyphen, bidi overrides
        return ""
    if cat == "Cc":
        return " " if ch in _WS_CONTROLS else ""
    if cat == "Nd":  # any script's decimal digit (Devanagari, Tamil, fullwidth...) -> ASCII
        d = unicodedata.decimal(ch, None)
        if d is not None:
            return str(d)
    direct = CONFUSABLES.get(ch)
    if direct is not None:
        return direct
    if ch in _PUNCT:
        return _PUNCT[ch]
    out: list[str] = []
    for c in unicodedata.normalize("NFKC", ch):
        c = CONFUSABLES.get(c, c)
        c = _PUNCT.get(c, c)
        out.append(c.lower())
    s = "".join(out)
    return " " if s.isspace() else s


def char_normalize(text: str) -> NormalizedText:
    """Character-level pass: Unicode folding, lower-casing and whitespace collapsing."""
    chars: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    for i, ch in enumerate(text):
        for c in _normalize_char(ch):
            if c == " ":
                if not chars:
                    continue  # leading whitespace
                if chars[-1] == " ":
                    ends[-1] = i + 1  # extend the collapsed space over the whole run
                    continue
            elif (
                chars
                and unicodedata.category(c) == "Mn"
                and chars[-1].isascii()
                and chars[-1].isalnum()
            ):
                continue  # combining mark stacked on a Latin letter/digit (accent obfuscation)
            chars.append(c)
            starts.append(i)
            ends.append(i + 1)
    if chars and chars[-1] == " ":
        chars.pop()
        starts.pop()
        ends.pop()
    return NormalizedText(text, "".join(chars), tuple(starts), tuple(ends))


def apply_rewrites(nt: NormalizedText, rewrites: Sequence[Rewrite]) -> NormalizedText:
    """Replace non-overlapping normalised spans; replacement chars map to the whole replaced span."""
    if not rewrites:
        return nt
    n = len(nt.text)
    parts: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    pos = 0
    for s, e, rep in sorted(rewrites, key=lambda r: (r[0], r[1])):
        if not (0 <= s < e <= n):
            raise ValueError(f"rewrite span [{s}, {e}) out of bounds for length {n}")
        if s < pos:
            raise ValueError(f"overlapping rewrite at [{s}, {e})")
        parts.append(nt.text[pos:s])
        starts.extend(nt.starts[pos:s])
        ends.extend(nt.ends[pos:s])
        o_start, o_end = nt.starts[s], nt.ends[e - 1]
        parts.append(rep)
        starts.extend([o_start] * len(rep))
        ends.extend([o_end] * len(rep))
        pos = e
    parts.append(nt.text[pos:])
    starts.extend(nt.starts[pos:])
    ends.extend(nt.ends[pos:])
    return NormalizedText(nt.original, "".join(parts), tuple(starts), tuple(ends))


def normalize(text: str, *, number_words: bool = True) -> NormalizedText:
    """Full normalisation pipeline used by every detector.

    1. character folding (``char_normalize``), then ASR disfluency removal ("umm", "uh")
    2. spelled-out acronym / digit joining   ("o t p" -> "otp", "c.v.v" -> "cvv")
    3. spoken number words -> digits          ("nine eight four one" -> "9841",
                                               "twelve thousand five hundred" -> "12500")
    4. digit-context homoglyph fixes          ("98O1" -> "9801")
    """
    nt = char_normalize(text)
    nt = apply_rewrites(nt, find_filler_rewrites(nt.text))
    nt = apply_rewrites(nt, find_spelled_out_rewrites(nt.text))
    if number_words:
        nt = apply_rewrites(nt, find_number_word_rewrites(nt.text))
    nt = apply_rewrites(nt, find_digit_context_rewrites(nt.text))
    return nt
