"""Synthetic data generator (determinism, label consistency) and the LLM judge (mocked client)."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import time
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest
from pydantic import ValidationError

from voxguard.datagen import OOT_FAMILIES, TRAIN_FAMILIES, GenConfig, generate, number_words, write_dataset
from voxguard.engine.canonicalize import canonical_turns
from voxguard.errors import InvalidCallError
from voxguard.ml import AnthropicJudge, NullJudge, make_judge
from voxguard.ml.base import JudgeRequest
from voxguard.schemas import CallRecord, Speaker, VerdictStatus

CFG = GenConfig(seed=9, n_calls=300, split="t", families=TRAIN_FAMILIES + OOT_FAMILIES, corrupt_rate=0.03)


def test_same_config_gives_byte_identical_files(tmp_path):
    a = write_dataset(generate(CFG), tmp_path / "a")
    b = write_dataset(generate(CFG), tmp_path / "b")
    for key in ("ledger", "calls", "labels", "turns"):
        assert a[key].read_bytes() == b[key].read_bytes(), key


def test_call_level_labels_recomputed_independently():
    ds = generate(CFG)
    labels = {lab.call_id: {v.policy_id for v in lab.violations} for lab in ds.labels}
    per_day = defaultdict(list)
    for c in ds.calls:
        local = c.started_at.astimezone(ZoneInfo(c.customer_tz))
        off = not (time(8) <= local.time() < time(19)) and not c.borrower_authorized_callback
        assert ("VG-001" in labels[c.call_id]) == off, c.call_id
        per_day[(c.borrower_id, local.date())].append(c)
    for calls in per_day.values():
        for rank, c in enumerate(sorted(calls, key=lambda c: (c.started_at, c.call_id))):
            assert ("VG-002" in labels[c.call_id]) == (rank >= 3), c.call_id


def test_corrupted_lines_are_unparseable_and_valid_calls_are_valid():
    ds = generate(CFG)
    assert ds.corrupted_lines
    for c in ds.calls:
        canonical_turns(c)  # no conflicting duplicates in valid calls
    for line in ds.corrupted_lines:
        with pytest.raises((ValueError, ValidationError, InvalidCallError, json.JSONDecodeError)):
            obj = json.loads(line)
            canonical_turns(CallRecord.model_validate(obj))
    assert sum(lab.expected_status is VerdictStatus.UNPARSEABLE for lab in ds.labels) == len(ds.corrupted_lines)


def test_turn_examples_align_with_speakers():
    ds = generate(CFG)
    for e in ds.turn_examples[:500]:
        assert set(e.labels) == ({"abuse"} if e.speaker is Speaker.AGENT else {"distress"})
    assert number_words(125000) == "one lakh twenty five thousand"


REQ = JudgeRequest(policy_id="VG-008", policy_name="n", policy_description="d", detector="ml.abuse",
                   probability=0.5, turn_id=3, speaker=Speaker.AGENT, turn_text="you will regret this")


class _FakeMessages:
    def __init__(self, response=None, exc=None):
        self.response, self.exc, self.calls = response, exc, []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.exc:
            raise self.exc
        return self.response


def _client(messages):
    return SimpleNamespace(beta=SimpleNamespace(messages=messages))


def test_anthropic_judge_parses_structured_output_and_caches():
    text = SimpleNamespace(type="text", text=json.dumps({"verdict": "violation", "confidence": 0.8, "rationale": "r"}))
    msgs = _FakeMessages(SimpleNamespace(stop_reason="end_turn", content=[text]))
    judge = AnthropicJudge(client=_client(msgs))
    d = judge.decide(REQ)
    assert d.verdict == "violation" and d.confidence == 0.8
    judge.decide(REQ)
    assert len(msgs.calls) == 1  # cached
    call = msgs.calls[0]
    assert call["model"] == "claude-opus-5-5" and call["output_config"]["format"]["type"] == "json_schema"
    assert "<transcript>" in call["messages"][0]["content"]


def test_anthropic_judge_fails_closed():
    refusal = AnthropicJudge(client=_client(_FakeMessages(SimpleNamespace(stop_reason="refusal", content=[]))))
    assert refusal.decide(REQ).verdict == "abstain"
    broken = AnthropicJudge(client=_client(_FakeMessages(exc=RuntimeError("down"))))
    assert broken.decide(REQ).verdict == "abstain"
    assert NullJudge().decide(REQ).verdict == "abstain"
    assert make_judge("none").name == "none"
    with pytest.raises(ValueError):
        make_judge("gpt")
