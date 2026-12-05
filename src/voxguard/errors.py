"""Exception hierarchy. Library code raises these; ingestion converts them into verdicts."""

from __future__ import annotations


class VoxGuardError(Exception):
    """Base class for all VoxGuard errors."""


class InvalidCallError(VoxGuardError, ValueError):
    """A call record is structurally invalid (-> UNPARSEABLE verdict, never a silent drop)."""


class PolicyConfigError(VoxGuardError):
    """The policy YAML is invalid (unknown predicate, bad regex, wrong params...)."""


class LedgerError(VoxGuardError):
    """The ledger file is missing or inconsistent (e.g. an account owned by two borrowers)."""


class ModelArtifactError(VoxGuardError):
    """A model artifact is missing, corrupted (checksum mismatch) or built by another library version."""


class JudgeUnavailableError(VoxGuardError):
    """The optional LLM judge cannot be used (SDK not installed, no credentials...)."""
