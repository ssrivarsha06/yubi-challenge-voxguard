"""Robust JSONL ingestion: every non-blank line becomes exactly one ``ParsedLine``.

A malformed line is never dropped - it carries the validation error forward so the pipeline can
emit an UNPARSEABLE verdict (completeness invariant). Lines that are JSON objects with a valid
``call_id`` keep it; anything else gets the synthetic id ``line-NNNNNN`` (1-based line number).
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from voxguard.schemas import ID_PATTERN, CallRecord

_ID_RE = re.compile(ID_PATTERN)
MAX_LINE_BYTES = 4_000_000
MAX_ERRORS_REPORTED = 3


@dataclass(frozen=True, slots=True)
class ParsedLine:
    line_no: int
    call_id: str
    record: CallRecord | None
    error: str | None


def synthetic_id(line_no: int) -> str:
    return f"line-{line_no:06d}"


def _format_validation_error(exc: ValidationError) -> str:
    parts = []
    for err in exc.errors()[:MAX_ERRORS_REPORTED]:
        loc = ".".join(str(p) for p in err["loc"]) or "<root>"
        parts.append(f"{loc}: {err['msg']}")
    more = len(exc.errors()) - MAX_ERRORS_REPORTED
    return "schema validation failed: " + "; ".join(parts) + (f" (+{more} more)" if more > 0 else "")


def parse_line(raw: bytes | str, line_no: int) -> ParsedLine:
    if isinstance(raw, bytes):
        if len(raw) > MAX_LINE_BYTES:
            return ParsedLine(line_no, synthetic_id(line_no), None, f"line exceeds {MAX_LINE_BYTES} bytes")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            return ParsedLine(line_no, synthetic_id(line_no), None, f"invalid UTF-8: {exc.reason}")
    else:
        text = raw
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        return ParsedLine(line_no, synthetic_id(line_no), None, f"invalid JSON: {exc.msg} (col {exc.colno})")
    if not isinstance(obj, dict):
        return ParsedLine(line_no, synthetic_id(line_no), None, "record is not a JSON object")
    cid = obj.get("call_id")
    call_id = cid if isinstance(cid, str) and _ID_RE.match(cid) else synthetic_id(line_no)
    try:
        record = CallRecord.model_validate(obj)
    except ValidationError as exc:
        return ParsedLine(line_no, call_id, None, _format_validation_error(exc))
    return ParsedLine(line_no, record.call_id, record, None)


def parse_lines(lines: Iterable[bytes | str]) -> Iterator[ParsedLine]:
    for i, raw in enumerate(lines, start=1):
        if not raw.strip():
            continue  # blank lines are not records
        yield parse_line(raw, i)


def read_jsonl(path: str | Path) -> list[ParsedLine]:
    with Path(path).open("rb") as fh:
        return list(parse_lines(fh))
