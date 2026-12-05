"""Interfaces of the monitor layer (implemented in ``voxguard.monitors.suite``)."""

from __future__ import annotations

from typing import Protocol, TypeAlias

from voxguard.analysis import ReviewFinding, TurnAnalysis, WarningFinding
from voxguard.schemas import Violation

Finding: TypeAlias = Violation | ReviewFinding | WarningFinding


class CallMonitor(Protocol):
    """All policy monitors of one call. Methods are called in order:
    ``on_start`` once, ``on_turn`` once per turn in ascending ``turn_id``, ``on_end`` once."""

    def on_start(self) -> list[Finding]: ...

    def on_turn(self, ta: TurnAnalysis) -> list[Finding]: ...

    def on_end(self) -> list[Finding]: ...
