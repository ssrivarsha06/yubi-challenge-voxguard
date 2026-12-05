"""Homoglyph folding table and digit-context fixes.

``CONFUSABLES`` maps a single character to its lower-case ASCII look-alike.
"""

from __future__ import annotations

import re

# Cyrillic / Greek look-alikes of Latin letters (single char -> lower-case ASCII).
CONFUSABLES: dict[str, str] = {
    # Cyrillic lower
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y",
    "х": "x", "і": "i", "ј": "j", "ѕ": "s", "ԁ": "d",
    # Cyrillic upper
    "А": "a", "В": "b", "Е": "e", "К": "k", "М": "m", "Н": "h",
    "О": "o", "Р": "p", "С": "c", "Т": "t", "Х": "x", "І": "i",
    # Greek
    "ο": "o", "Ο": "o", "α": "a", "Α": "a", "Β": "b", "Ε": "e",
    "Η": "h", "Ι": "i", "Κ": "k", "Μ": "m", "Ν": "n", "Ρ": "p",
    "Τ": "t", "Χ": "x", "Υ": "y", "Ζ": "z",
}


_DIGIT_LOOKALIKE_RE = re.compile(r"(?<=\d)[oli](?=\d)")
_DIGIT_FOR = {"o": "0", "l": "1", "i": "1"}


def find_digit_context_rewrites(text: str) -> list[tuple[int, int, str]]:
    """'o' -> '0' and 'l'/'i' -> '1' when flanked by digits inside a digit-heavy run ('98o1 2345')."""
    out = []
    for m in _DIGIT_LOOKALIKE_RE.finditer(text):
        window = text[max(0, m.start() - 6): m.end() + 6]
        if sum(ch.isdigit() for ch in window) >= 4:
            out.append((m.start(), m.end(), _DIGIT_FOR[m.group(0)]))
    return out
