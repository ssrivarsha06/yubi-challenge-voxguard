"""INVARIANT - completeness: every record in yields exactly one verdict out. Nothing is silently dropped.

Malformed input -> UNPARSEABLE (with the reason); engine failure -> ERROR (fail closed);
identical re-sent records collapse into one verdict (idempotent), and are counted as duplicates.
"""

from __future__ import annotations

import json

from hypothesis import given, settings
from hypothesis import strategies as st

from voxguard.engine import audit_lines
from voxguard.ingest.jsonl import parse_lines
from voxguard.schemas import VerdictStatus

from ..helpers import corpus, dataset_lines, engine_for

_json_values = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False) | st.text(max_size=20),
    lambda kids: st.lists(kids, max_size=4) | st.dictionaries(st.text(max_size=10), kids, max_size=4),
    max_leaves=12,
)
_garbage_line = st.one_of(
    st.text(max_size=300),
    _json_values.map(json.dumps),
    st.fixed_dictionaries({"call_id": st.text(max_size=12), "turns": st.just([])}).map(json.dumps),
)


def test_every_record_yields_exactly_one_verdict(tmp_path):
    ds = corpus()
    lines = dataset_lines(ds, tmp_path)
    res = audit_lines(engine_for(ds), parse_lines(lines))
    nonblank = [ln for ln in lines if ln.strip()]
    ids = [v.call_id for v in res.verdicts]
    assert res.n_records == len(nonblank)
    assert len(ids) == len(set(ids)), "verdict ids must be unique"
    assert len(res.verdicts) + res.n_duplicates == res.n_records
    assert {lab.call_id for lab in ds.labels} <= set(ids), "every labelled call/line must have a verdict"


def test_corrupted_lines_become_unparseable_with_a_reason(tmp_path):
    ds = corpus()
    verdicts = {v.call_id: v for v in audit_lines(engine_for(ds), parse_lines(dataset_lines(ds, tmp_path))).verdicts}
    expected = [lab for lab in ds.labels if lab.expected_status is VerdictStatus.UNPARSEABLE]
    assert expected, "the corpus must contain corrupted lines"
    for lab in expected:
        v = verdicts[lab.call_id]
        assert v.status is VerdictStatus.UNPARSEABLE, (lab.call_id, v.status)
        assert v.error


@settings(max_examples=60)
@given(garbage=st.lists(_garbage_line, max_size=15))
def test_arbitrary_garbage_is_counted_never_crashes(garbage):
    ds = corpus()
    valid = [c.model_dump_json() for c in ds.calls[:4]]
    lines = valid + [g.replace("\n", " ").replace("\r", " ") for g in garbage]
    res = audit_lines(engine_for(ds), list(parse_lines(lines)))
    nonblank = [ln for ln in lines if ln.strip()]
    assert res.n_records == len(nonblank)
    assert len(res.verdicts) + res.n_duplicates == len(nonblank)
    assert len({v.call_id for v in res.verdicts}) == len(res.verdicts)


def test_engine_failure_fails_closed_as_error(tmp_path, monkeypatch):
    ds = corpus()
    engine = engine_for(ds)

    def boom(*_a, **_k):
        raise RuntimeError("simulated detector crash")

    monkeypatch.setattr(engine.suite, "start_call", boom)
    lines = [c.model_dump_json() for c in ds.calls[:10]]
    res = audit_lines(engine, parse_lines(lines))
    assert len(res.verdicts) == len({c.call_id for c in ds.calls[:10]})
    assert all(v.status is VerdictStatus.ERROR for v in res.verdicts)
    assert all("simulated detector crash" in (v.error or "") for v in res.verdicts)
