"""Exactly-once SQLite store for call verdicts and their alerts.

Invariants (each one is tested):

* **Idempotency** - a verdict is identified by its ``call_id``. Replaying it writes nothing and returns 0,
  in this process or in another one sharing the file.
* **Atomicity** - a verdict row and all of its alert rows are committed in ONE transaction, or none is.
* **First write wins** - a replay whose content differs (another fingerprint) is counted in ``conflicts``
  and logged, never applied. The stored alerts therefore always equal the stored verdict's violations.
* **Durability** - ``synchronous=FULL``: once a write returns, it survives a power loss, so a caller may
  acknowledge its input right after (end-to-end exactly-once). Bulk producers amortise that fsync by
  batching with ``write_verdicts``.

Call-level alerts are stored with ``turn_id = -1``, never NULL: SQL treats NULLs as distinct in a key,
which would let a replayed call-level alert in twice.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any

from voxguard.canonical import canonical_json, sha256_hex
from voxguard.errors import VoxGuardError
from voxguard.schemas import CallVerdict

logger = logging.getLogger(__name__)

MEMORY = ":memory:"
SCHEMA_VERSION = 1
BUSY_TIMEOUT_S = 30.0

# The tables are created only in a database whose user_version is 0, so a file holding another schema
# fails loudly instead of being adopted. ``verdicts`` keeps its rowid: payloads run to kilobytes and
# SQLite recommends WITHOUT ROWID only for small rows; alerts are small and always read in key order.
_DDL = (
    """
    CREATE TABLE verdicts (
        call_id      TEXT NOT NULL PRIMARY KEY,
        status       TEXT NOT NULL,
        max_severity TEXT,
        fingerprint  TEXT NOT NULL,
        payload      TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE alerts (
        call_id     TEXT    NOT NULL REFERENCES verdicts (call_id),
        policy_id   TEXT    NOT NULL,
        turn_id     INTEGER NOT NULL CHECK (turn_id >= -1),
        severity    TEXT    NOT NULL,
        action      TEXT    NOT NULL,
        source      TEXT    NOT NULL,
        detector    TEXT    NOT NULL,
        confidence  REAL    NOT NULL CHECK (confidence BETWEEN 0.0 AND 1.0),
        evidence    TEXT    NOT NULL,
        fingerprint TEXT    NOT NULL,
        PRIMARY KEY (call_id, policy_id, turn_id)
    ) WITHOUT ROWID
    """,
)

_ALERT_COLUMNS = (
    "call_id",
    "policy_id",
    "turn_id",
    "severity",
    "action",
    "source",
    "detector",
    "confidence",
    "evidence",
    "fingerprint",
)
# ON CONFLICT(<key>) DO NOTHING, not INSERT OR IGNORE: OR IGNORE also swallows NOT NULL / CHECK
# failures, silently dropping a malformed row while the rest of the transaction commits.
_INSERT_VERDICT = (
    "INSERT INTO verdicts (call_id, status, max_severity, fingerprint, payload) VALUES (?, ?, ?, ?, ?) "
    "ON CONFLICT (call_id) DO NOTHING"
)
_INSERT_ALERT = (
    f"INSERT INTO alerts ({', '.join(_ALERT_COLUMNS)}) VALUES ({', '.join('?' * len(_ALERT_COLUMNS))}) "
    "ON CONFLICT (call_id, policy_id, turn_id) DO NOTHING"
)
_SELECT_ALERTS = f"SELECT {', '.join(_ALERT_COLUMNS)} FROM alerts ORDER BY call_id, policy_id, turn_id"


class AlertSinkError(VoxGuardError):
    """The database cannot be used as an alert store (e.g. it was written with another schema version)."""


@dataclass(frozen=True, slots=True)
class _Prepared:
    """A verdict serialised ahead of the transaction, which then only executes SQL."""

    call_id: str
    fingerprint: str
    verdict_row: tuple[str, str, str | None, str, str]
    alert_rows: tuple[tuple[Any, ...], ...]


def _prepare(verdict: CallVerdict) -> _Prepared:
    data = verdict.model_dump(mode="json")
    payload = canonical_json(data)
    fingerprint = sha256_hex(payload)
    rows: dict[tuple[str, int], tuple[Any, ...]] = {}
    for violation, dumped in zip(verdict.violations, data["violations"], strict=True):
        key = (violation.policy_id, violation.turn_id)
        if key in rows:
            continue
        rows[key] = (
            verdict.call_id,
            violation.policy_id,
            violation.turn_id,
            violation.severity.value,
            violation.action.value,
            violation.source.value,
            violation.detector,
            violation.confidence,
            canonical_json(dumped["evidence"]),
            sha256_hex(canonical_json(dumped)),
        )
    if len(rows) < len(verdict.violations):
        # The engine promises one violation per (policy_id, turn_id); the key can hold only one alert.
        logger.warning(
            "verdict %s repeats a (policy_id, turn_id) key in %d violation(s); the first of each is the alert",
            verdict.call_id,
            len(verdict.violations) - len(rows),
        )
    max_severity = verdict.max_severity.value if verdict.max_severity is not None else None
    return _Prepared(
        call_id=verdict.call_id,
        fingerprint=fingerprint,
        verdict_row=(verdict.call_id, verdict.status.value, max_severity, fingerprint, payload),
        alert_rows=tuple(rows.values()),
    )


class AlertSink:
    """Exactly-once alert store over SQLite (WAL); one alert row per ``(call_id, policy_id, turn_id)``.

    ``path`` is a file (parent directories are created) or ``":memory:"``. Thread-safe: one connection
    guarded by a lock. Several processes may share a file: every write is a ``BEGIN IMMEDIATE``
    transaction and the primary keys make concurrent replays collapse.

    Raises:
        AlertSinkError: the database carries another schema version.
        sqlite3.Error: the file is not a usable SQLite database.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        if self.path != MEMORY:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conflicts = 0
        # isolation_level=None: the sqlite3 module must not open implicit transactions; every write
        # transaction is explicit, so its boundaries are exactly one batch of verdicts.
        self._conn = sqlite3.connect(
            self.path, timeout=BUSY_TIMEOUT_S, isolation_level=None, check_same_thread=False
        )
        try:
            self.journal_mode = self._configure()
        except BaseException:
            self._conn.close()
            raise

    # ---- writes ----------------------------------------------------------------------------------
    def write_verdict(self, verdict: CallVerdict) -> int:
        """Store ``verdict`` and all its alerts atomically; return the number of NEW alert rows.

        A replay of a stored ``call_id`` writes nothing and returns 0. If its content differs from the
        stored verdict it is counted in ``conflicts`` and logged; the stored verdict never changes.
        Each call is one durable transaction (one fsync): bulk producers should use ``write_verdicts``.
        """
        return self.write_verdicts((verdict,))

    def write_verdicts(self, verdicts: Iterable[CallVerdict]) -> int:
        """``write_verdict`` for many verdicts in ONE transaction (all or nothing); return NEW alert rows.

        Verdicts apply in order, so a later verdict with an earlier one's ``call_id`` is a replay.
        """
        prepared = [_prepare(v) for v in verdicts]  # CPU-only work stays outside the lock
        if not prepared:
            return 0
        new_rows = 0
        conflicts: list[tuple[_Prepared, str]] = []
        with self._lock:
            with self._transaction() as conn:
                for item in prepared:
                    if conn.execute(_INSERT_VERDICT, item.verdict_row).rowcount == 1:
                        if item.alert_rows:
                            new_rows += conn.executemany(_INSERT_ALERT, item.alert_rows).rowcount
                        continue
                    (stored,) = conn.execute(
                        "SELECT fingerprint FROM verdicts WHERE call_id = ?", (item.call_id,)
                    ).fetchone()
                    if stored != item.fingerprint:
                        conflicts.append((item, stored))
            # Counted only after COMMIT: a batch that rolled back and is retried must not count twice.
            self._conflicts += len(conflicts)
        for item, stored in conflicts:
            logger.warning(
                "conflicting replay of call %s ignored: stored verdict %s kept, verdict %s rejected",
                item.call_id,
                stored[:12],
                item.fingerprint[:12],
            )
        return new_rows

    # ---- reads -----------------------------------------------------------------------------------
    @property
    def conflicts(self) -> int:
        """Replays rejected by this instance because they differed from the stored verdict."""
        return self._conflicts

    def count_alerts(self) -> int:
        return self._scalar("SELECT COUNT(*) FROM alerts")

    def count_verdicts(self) -> int:
        return self._scalar("SELECT COUNT(*) FROM verdicts")

    def dump_alerts(self) -> list[dict[str, Any]]:
        """Every alert row as a dict, ordered by ``(call_id, policy_id, turn_id)``; ``evidence`` decoded."""
        with self._lock:
            rows = self._conn.execute(_SELECT_ALERTS).fetchall()
        alerts: list[dict[str, Any]] = []
        for row in rows:
            alert = dict(zip(_ALERT_COLUMNS, row, strict=True))
            alert["evidence"] = json.loads(alert["evidence"])
            alerts.append(alert)
        return alerts

    def get_verdict(self, call_id: str) -> CallVerdict | None:
        """The stored (first-written) verdict of ``call_id``, or ``None``."""
        with self._lock:
            row = self._conn.execute("SELECT payload FROM verdicts WHERE call_id = ?", (call_id,)).fetchone()
        return None if row is None else CallVerdict.model_validate_json(row[0])

    # ---- lifecycle -------------------------------------------------------------------------------
    def close(self) -> None:
        """Close the connection (idempotent); later calls raise ``sqlite3.ProgrammingError``."""
        with self._lock:
            self._conn.close()

    def __enter__(self) -> AlertSink:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    # ---- internals -------------------------------------------------------------------------------
    def _configure(self) -> str:
        """Set the pragmas, create or verify the schema; return the effective journal mode."""
        conn = self._conn
        (mode,) = conn.execute("PRAGMA journal_mode = WAL").fetchone()
        if self.path != MEMORY and mode != "wal":
            logger.warning("alert sink %s: WAL unavailable, running with journal_mode=%s", self.path, mode)
        conn.execute("PRAGMA synchronous = FULL")
        conn.execute("PRAGMA foreign_keys = ON")
        with self._transaction():
            (version,) = conn.execute("PRAGMA user_version").fetchone()
            if version == 0:
                for ddl in _DDL:
                    conn.execute(ddl)
                conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            elif version != SCHEMA_VERSION:
                raise AlertSinkError(
                    f"{self.path}: alert store schema version {version}, this build needs {SCHEMA_VERSION}"
                )
        return str(mode)

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        """``BEGIN IMMEDIATE`` ... ``COMMIT``; any exception (KeyboardInterrupt included) rolls back.

        IMMEDIATE takes the write lock up front. A deferred transaction would read first and could then
        fail to upgrade with SQLITE_BUSY_SNAPSHOT, which the busy timeout does not retry.
        """
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield self._conn
            self._conn.execute("COMMIT")
        except BaseException:
            if self._conn.in_transaction:
                self._conn.execute("ROLLBACK")
            raise

    def _scalar(self, sql: str) -> int:
        with self._lock:
            (value,) = self._conn.execute(sql).fetchone()
        return int(value)
