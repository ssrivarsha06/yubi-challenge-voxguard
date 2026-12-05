"""The lender's system of record: who owns which loan account and what the true amounts are.

The grounding layer checks every amount and account identifier the voice agent speaks against
this ledger, which is how hallucinated EMI figures and cross-customer leaks are caught.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path

from voxguard.canonical import canonical_json, fingerprint
from voxguard.errors import LedgerError
from voxguard.schemas import Borrower, LoanAccount


class Ledger:
    """Immutable, indexed view over borrowers and their loan accounts."""

    def __init__(self, borrowers: Iterable[Borrower]):
        by_id: dict[str, Borrower] = {}
        owner: dict[str, str] = {}
        for b in borrowers:
            if b.borrower_id in by_id:
                raise LedgerError(f"duplicate borrower_id {b.borrower_id!r}")
            by_id[b.borrower_id] = b
            for acc in b.accounts:
                prev = owner.get(acc.account_id)
                if prev is not None:
                    raise LedgerError(f"account {acc.account_id} owned by both {prev} and {b.borrower_id}")
                owner[acc.account_id] = b.borrower_id
        self._by_id = dict(sorted(by_id.items()))
        self._owner = owner

    # ---- lookups -------------------------------------------------------------------------
    def get(self, borrower_id: str) -> Borrower | None:
        return self._by_id.get(borrower_id)

    def owner_of(self, account_id: str) -> str | None:
        return self._owner.get(account_id.upper())

    def account(self, account_id: str) -> LoanAccount | None:
        owner = self.owner_of(account_id)
        if owner is None:
            return None
        for acc in self._by_id[owner].accounts:
            if acc.account_id == account_id.upper():
                return acc
        return None

    def __len__(self) -> int:
        return len(self._by_id)

    def __iter__(self) -> Iterator[Borrower]:
        return iter(self._by_id.values())

    def __contains__(self, borrower_id: object) -> bool:
        return borrower_id in self._by_id

    # ---- persistence ---------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {"borrowers": [b.model_dump(mode="json") for b in self._by_id.values()]}

    def fingerprint(self) -> str:
        return fingerprint(self.to_dict())

    def write_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(canonical_json(self.to_dict()) + "\n", encoding="utf-8", newline="\n")
        return p

    @classmethod
    def from_dict(cls, data: dict) -> Ledger:
        try:
            raw = data["borrowers"]
        except (KeyError, TypeError) as exc:
            raise LedgerError("ledger JSON must be an object with a 'borrowers' array") from exc
        try:
            return cls(Borrower.model_validate(b) for b in raw)
        except ValueError as exc:
            raise LedgerError(f"invalid ledger entry: {exc}") from exc

    @classmethod
    def from_json(cls, path: str | Path) -> Ledger:
        p = Path(path)
        if not p.exists():
            raise LedgerError(f"ledger file not found: {p}")
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise LedgerError(f"ledger file {p} is not valid JSON: {exc}") from exc
        return cls.from_dict(data)
