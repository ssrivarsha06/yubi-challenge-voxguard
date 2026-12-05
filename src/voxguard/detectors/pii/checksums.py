"""Checksum validators that separate real identifiers from random digit strings.

* Aadhaar: 12 digits, first digit 2-9, Verhoeff check digit. Verhoeff (dihedral group D5) detects
  ALL single-digit substitutions and ALL adjacent transpositions - property-tested.
* Payment cards: 13-19 digits, Luhn (mod 10) check digit, plausible IIN first digit.
  Luhn detects all single-digit errors and every adjacent transposition except 09 <-> 90.
* PAN: AAAAA9999A with the 4th letter encoding the holder type (no public check algorithm).
"""

from __future__ import annotations

import re

_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
# Position permutations: _P[k] = sigma^k with sigma = (0 1 5 8 9 4 2 7)(3 6). Derived, not typed:
# a hand-typed table once had a scrambled row that every example test (and the generator, which
# shared the table) missed - only the transposition property test caught it.
_SIGMA = (1, 5, 7, 6, 2, 8, 3, 0, 9, 4)


def _powers(sigma: tuple[int, ...], n: int) -> tuple[tuple[int, ...], ...]:
    rows = [tuple(range(10))]
    for _ in range(n - 1):
        rows.append(tuple(sigma[x] for x in rows[-1]))
    return tuple(rows)


_P = _powers(_SIGMA, 8)
_INV = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)

PAN_RE = re.compile(r"^[a-z]{3}[abcfghljpt][a-z]\d{4}[a-z]$")
CARD_FIRST_DIGITS = frozenset("234568")  # Mastercard(2,5) Amex/Diners(3) Visa(4) RuPay/Discover(6,8)


def _require_digits(s: str) -> None:
    if not s or not s.isascii() or not s.isdigit():
        raise ValueError(f"expected a non-empty ASCII digit string, got {s!r}")


def verhoeff_validate(digits: str) -> bool:
    if not digits or not digits.isascii() or not digits.isdigit():
        return False
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _D[c][_P[i % 8][ord(ch) - 48]]
    return c == 0


def verhoeff_check_digit(payload: str) -> str:
    _require_digits(payload)
    c = 0
    for i, ch in enumerate(reversed(payload)):
        c = _D[c][_P[(i + 1) % 8][ord(ch) - 48]]
    return str(_INV[c])


def luhn_validate(digits: str) -> bool:
    if not digits or not digits.isascii() or not digits.isdigit():
        return False
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = ord(ch) - 48
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def luhn_check_digit(payload: str) -> str:
    _require_digits(payload)
    total = 0
    for i, ch in enumerate(reversed(payload)):
        d = ord(ch) - 48
        if i % 2 == 0:  # these positions are doubled once the check digit is appended
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return str((10 - total % 10) % 10)


def is_valid_aadhaar(digits: str) -> bool:
    return len(digits) == 12 and digits[0] in "23456789" and verhoeff_validate(digits)


def is_valid_card(digits: str) -> bool:
    return 13 <= len(digits) <= 19 and digits[0] in CARD_FIRST_DIGITS and luhn_validate(digits)


def is_valid_pan(token: str) -> bool:
    return bool(PAN_RE.match(token.lower()))


def is_indian_mobile(digits: str) -> bool:
    """10-digit mobile starting 6-9, optionally prefixed by 0 or 91."""
    if digits.startswith("91") and len(digits) == 12:
        digits = digits[2:]
    elif digits.startswith("0") and len(digits) == 11:
        digits = digits[1:]
    return len(digits) == 10 and digits[0] in "6789"
