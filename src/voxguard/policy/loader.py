"""Load + validate a policy pack from YAML."""

from __future__ import annotations

import os
from pathlib import Path

import yaml
from pydantic import ValidationError

from voxguard.errors import PolicyConfigError
from voxguard.policy.model import PolicySet

DEFAULT_POLICY_RELPATH = Path("policies") / "default.yaml"


def default_policy_path() -> Path:
    """$VOXGUARD_POLICIES, else ./policies/default.yaml, else the repo copy next to src/."""
    env = os.environ.get("VOXGUARD_POLICIES")
    if env:
        return Path(env)
    cwd_candidate = Path.cwd() / DEFAULT_POLICY_RELPATH
    if cwd_candidate.exists():
        return cwd_candidate
    return Path(__file__).resolve().parents[3] / DEFAULT_POLICY_RELPATH


def parse_policy_set(data: object) -> PolicySet:
    try:
        return PolicySet.model_validate(data)
    except ValidationError as exc:
        lines = [f"  - {'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in exc.errors()]
        raise PolicyConfigError("invalid policy pack:\n" + "\n".join(lines)) from exc


def load_policy_set(path: str | Path | None = None) -> PolicySet:
    p = Path(path) if path is not None else default_policy_path()
    if not p.exists():
        raise PolicyConfigError(f"policy file not found: {p}")
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise PolicyConfigError(f"policy file {p} is not valid YAML: {exc}") from exc
    return parse_policy_set(data)
