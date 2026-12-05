"""Predicate evaluation (what a policy recognises inside ONE turn) and the shared monitor kit.

A predicate (``PredicateSpec``) is a disjunction of clauses evaluated against a ``TurnAnalysis``:

* **regex** clauses scan the NORMALISED text and report spans in ORIGINAL offsets
  (``kind="regex"``, deterministic, confidence 1.0, ``note`` = predicate name);
* **detector** clauses (``pii.*``, ``amount.mention``, ``account.ref``) re-use the detector outputs the
  engine already stored on the ``TurnAnalysis``; monitors never re-run detectors;
* **ml.<label>** clauses split a calibrated probability with the pack's review band ``[lo, hi)``:
  ``p >= hi`` is a match (source ML, whole-turn span), ``lo <= p < hi`` an uncertain *review
  candidate* (dropped when a deterministic clause of the same predicate fired in the same turn).

Negation scope (``negation_guard``)
-----------------------------------
A regex match ``[s, e)`` is discarded when a negation cue lies inside ``[clause_start, e)``, where
``clause_start`` is the end of the last clause boundary (``. ? ! ; , :`` or a conjunction such as
``and / but / lekin / aana``) that ends at or before ``s``. Two refinements over a bare cue list,
both because the bare list silences real credential requests:

* ``. , :`` between two digits (``12,500``, ``2.5``, ``10:30``) are not boundaries;
* cues inside *non-negating idioms* do not count: discourse markers ("don't worry", "no problem",
  "koi baat nahi", "kavalai padaadheenga"), negative-interrogative requests ("why don't you",
  "can't you") and "no" abbreviating "number" ("card no", "aadhaar no"). Otherwise the classic
  social-engineering line "dont worry sir just share the otp" would count as a negated request.

A discarded match does not consume its text: scanning restarts one character after its start, so a
request overlapping a negated clause ("you need not share it, but tell me the OTP") is still found.
Accepted matches are exactly what ``re.finditer`` would report when nothing is discarded.

``unless`` discards a regex match when any ``unless`` pattern matches inside the match's sentence
(bounded by ``. ? !`` - again not between digits - or the text ends).
"""

from __future__ import annotations

import logging
import math
import re
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

from voxguard.analysis import CallContext, ReviewFinding, TurnAnalysis
from voxguard.detectors.base import Match, Span
from voxguard.detectors.pii.scanner import SENSITIVE_KINDS
from voxguard.monitors.base import Finding
from voxguard.policy.model import DetectorClause, PolicySpec, PredicateSpec, RegexClause
from voxguard.schemas import CALL_LEVEL_TURN, EvidenceSpan, Source, Speaker, Violation

logger = logging.getLogger(__name__)

_FLAGS = re.IGNORECASE

_CLAUSE_BOUNDARY_RE = re.compile(
    r"[;?!]|(?<!\d)[.,:]|[.,:](?!\d)|\b(?:and|but|so|then|or|however|lekin|aur|magar|aana)\b", _FLAGS
)
_SENTENCE_END_RE = re.compile(r"[?!]|(?<!\d)\.|\.(?!\d)")

# Negation cues, verbatim from docs/CONTRACTS.md section 8.
NEGATION_CUE_RE = re.compile(
    r"\b(?:not|never|no|don'?t|dont|do\s+not|doesn'?t|does\s+not|won'?t|will\s+not|shouldn'?t|should\s+not"
    r"|mustn'?t|must\s+not|cannot|can'?t|nobody|no\s+one|avoid|nahi|nahin|mat|vendam|venaam|koodathu"
    r"|koodaadhu)\b|\w*(?:aadhe|aathe|adhe|athe)(?:enga|nga|ngo|ngal)?\b",
    _FLAGS,
)

# Phrases that contain a negation cue without negating the surrounding request.
NON_NEGATING_IDIOM_RE = re.compile(
    r"\b(?:"
    r"no\s+(?:problems?|issues?|worr(?:y|ies)|tension|hurry|rush|sir|madam|ma'?am|ji)"
    r"|(?:don'?t|dont|do\s+not)\s+(?:worry|panic|hesitate|be\s+(?:afraid|scared|worried))"
    r"|not\s+to\s+worry|never\s+mind"
    r"|why\s+(?:not|(?:don'?t|dont|won'?t|can'?t)\s+you)"
    r"|(?:can'?t|won'?t|wouldn'?t|couldn'?t)\s+you"
    r"|(?:card|aadha?a?r|account|a/c|acct|mobile|phone|pan|policy|reference|ref|registration|serial|roll)\s+no"
    r"|koi\s+(?:baat|problem|dikkat|tension|chinta)\s+(?:nahi|nahin)"
    r"|(?:tension|chinta|fikar|fikr|ghabra(?:o|iye|na)?|dar(?:o|iye|na)?)\s+mat"
    r"|(?:kavalai|tension|bayam)\s+(?:\w*(?:aadhe|aathe|adhe|athe)(?:enga|nga|ngo|ngal)?|vendam|venaam|venam)"
    r"|bayap+ad\w*"
    r")\b",
    _FLAGS,
)

_SPEAKERS: dict[str, Speaker | None] = {"agent": Speaker.AGENT, "customer": Speaker.CUSTOMER, "any": None}


def speaker_filter(selector: str) -> Speaker | None:
    """Map a pack speaker selector (``agent`` / ``customer`` / ``any``) to a ``Speaker`` (None = any)."""
    return _SPEAKERS[selector]


# --------------------------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ReviewCandidate:
    """Uncertain-band ML signal of one predicate in one turn; the policy decides what it implies."""

    detector: str  # e.g. "ml.abuse"
    probability: float
    span: Span  # whole turn, original offsets

    @property
    def position(self) -> tuple[int, int]:
        return (self.span.turn_id, self.span.start)


@dataclass(frozen=True, slots=True)
class PredicateResult:
    """Everything one predicate found in one turn. ``matches`` are sorted by ``Match.position``."""

    matches: tuple[Match, ...] = ()
    review: tuple[ReviewCandidate, ...] = ()


NO_RESULT = PredicateResult()


def _match_order(m: Match) -> tuple[tuple[int, int], str, tuple[Span, ...]]:
    return (m.position, m.kind, m.spans)


# --------------------------------------------------------------------------------------------
# Text scopes (clauses and sentences of one normalised text), computed lazily per evaluation
# --------------------------------------------------------------------------------------------
class _Scopes:
    __slots__ = ("_clause_ends", "_idioms", "_sentence_marks", "_text")

    def __init__(self, text: str) -> None:
        self._text = text
        self._clause_ends = [m.end() for m in _CLAUSE_BOUNDARY_RE.finditer(text)]
        self._sentence_marks = [m.start() for m in _SENTENCE_END_RE.finditer(text)]
        self._idioms: list[tuple[int, int]] | None = None

    def clause_start(self, pos: int) -> int:
        """End of the last clause boundary that ends at or before ``pos`` (0 if none)."""
        i = bisect_right(self._clause_ends, pos)
        return self._clause_ends[i - 1] if i else 0

    def sentence(self, start: int, end: int) -> str:
        """The sentence(s) containing ``[start, end)``, without the terminating punctuation."""
        i = bisect_left(self._sentence_marks, start)
        lo = self._sentence_marks[i - 1] + 1 if i else 0
        j = bisect_left(self._sentence_marks, end)
        hi = self._sentence_marks[j] if j < len(self._sentence_marks) else len(self._text)
        return self._text[lo:hi]

    def negated(self, lo: int, hi: int) -> bool:
        """True if a negation cue lies fully inside ``[lo, hi)`` and outside every non-negating idiom.

        The search runs on the full string (no ``endpos``): truncating would let ``\\bno\\b`` match the
        start of "notebook" when the window happens to end there.
        """
        for cue in NEGATION_CUE_RE.finditer(self._text, lo):
            if cue.start() >= hi:
                return False
            if cue.end() <= hi and not self._in_idiom(cue.start(), cue.end()):
                return True
        return False

    def _in_idiom(self, start: int, end: int) -> bool:
        if self._idioms is None:
            self._idioms = [m.span() for m in NON_NEGATING_IDIOM_RE.finditer(self._text)]
        return any(s <= start and end <= e for s, e in self._idioms)


# --------------------------------------------------------------------------------------------
# Predicate evaluation
# --------------------------------------------------------------------------------------------
def _pii_kinds(detector: str) -> frozenset[str]:
    return SENSITIVE_KINDS if detector == "pii.sensitive" else frozenset({detector})


class PredicateEvaluator:
    """A compiled predicate. Immutable after construction, so one instance serves every call/thread."""

    __slots__ = (
        "_account_refs",
        "_amounts",
        "_guarded",
        "_hi",
        "_lo",
        "_ml_labels",
        "_negation_guard",
        "_patterns",
        "_pii_kinds",
        "_unless",
        "name",
        "speaker",
        "spec",
    )

    def __init__(self, name: str, spec: PredicateSpec, review_band: tuple[float, float]) -> None:
        lo, hi = review_band
        if not 0.0 <= lo <= hi <= 1.0:
            raise ValueError(f"invalid review band {review_band!r}")
        self.name = name
        self.spec = spec
        self.speaker = speaker_filter(spec.speaker)
        self._lo, self._hi = lo, hi
        self._patterns = tuple(re.compile(c.regex, _FLAGS) for c in spec.any_of if isinstance(c, RegexClause))
        self._unless = tuple(re.compile(c.regex, _FLAGS) for c in spec.unless)
        self._negation_guard = spec.negation_guard
        self._guarded = spec.negation_guard or bool(self._unless)
        detectors = [c.detector for c in spec.any_of if isinstance(c, DetectorClause)]
        self._pii_kinds = frozenset[str]().union(*(_pii_kinds(d) for d in detectors if d.startswith("pii.")))
        self._amounts = "amount.mention" in detectors
        self._account_refs = "account.ref" in detectors
        self._ml_labels = tuple(dict.fromkeys(d[3:] for d in detectors if d.startswith("ml.")))

    def evaluate(self, ta: TurnAnalysis) -> PredicateResult:
        """All matches (sorted by position, deduplicated) and review candidates of one turn."""
        if self.speaker is not None and ta.speaker is not self.speaker:
            return NO_RESULT
        matches: list[Match] = list(self._regex_matches(ta)) if self._patterns else []
        if self._pii_kinds:
            matches.extend(m for m in ta.pii if m.kind in self._pii_kinds)
        if self._amounts:
            matches.extend(
                Match("amount.mention", (a.span,), value=str(a.value), note=self.name) for a in ta.amounts
            )
        if self._account_refs:
            matches.extend(Match("account.ref", (r.span,), value=r.value, note=self.name) for r in ta.account_refs)
        review: list[ReviewCandidate] = []
        if self._ml_labels and ta.text:
            whole = Span(ta.turn_id, 0, len(ta.text))
            for label in self._ml_labels:
                p = _probability(ta, label)
                if p is None:
                    continue
                if p >= self._hi:
                    matches.append(
                        Match(f"ml.{label}", (whole,), confidence=p, source=Source.ML, note=self.name)
                    )
                elif p >= self._lo:
                    review.append(ReviewCandidate(f"ml.{label}", p, whole))
        if review and any(m.source is Source.DETERMINISTIC for m in matches):
            review = []
        if not matches and not review:
            return NO_RESULT
        return PredicateResult(tuple(sorted(dict.fromkeys(matches), key=_match_order)), tuple(review))

    def _regex_matches(self, ta: TurnAnalysis) -> Iterator[Match]:
        text = ta.nt.text
        scopes: _Scopes | None = None
        for pattern in self._patterns:
            pos: int | None = 0
            while pos is not None:
                # A fresh finditer per restart keeps re.finditer's exact semantics (incl. empty
                # matches) for accepted matches, while a discarded match only consumes one char.
                restart: int | None = None
                for m in pattern.finditer(text, pos):
                    start, end = m.span()
                    if start == end:
                        continue
                    if self._guarded:
                        if scopes is None:
                            scopes = _Scopes(text)
                        if self._discarded(scopes, start, end):
                            restart = start + 1
                            break
                    o_start, o_end = ta.nt.to_original_span(start, end)
                    yield Match("regex", (Span(ta.turn_id, o_start, o_end),), note=self.name)
                pos = restart

    def _discarded(self, scopes: _Scopes, start: int, end: int) -> bool:
        if self._negation_guard and scopes.negated(scopes.clause_start(start), end):
            return True
        if self._unless:
            sentence = scopes.sentence(start, end)
            return any(p.search(sentence) for p in self._unless)
        return False


def _probability(ta: TurnAnalysis, label: str) -> float | None:
    """Validated score for ``label``: None if absent or not a number, clamped into [0, 1]."""
    raw = ta.ml_scores.get(label)
    if raw is None:
        return None
    p = float(raw)
    if not math.isfinite(p):
        logger.warning("turn %d: ignoring non-finite %s score %r", ta.turn_id, label, raw)
        return None
    if not 0.0 <= p <= 1.0:
        logger.warning("turn %d: clamping out-of-range %s score %r into [0, 1]", ta.turn_id, label, raw)
        p = min(1.0, max(0.0, p))
    return p


# --------------------------------------------------------------------------------------------
# Shared monitor kit
# --------------------------------------------------------------------------------------------
PredicateLookup = Callable[[str], PredicateResult]
"""Per-turn, memoised ``predicate name -> PredicateResult`` (each predicate runs at most once a turn)."""


class FindingFactory:
    """Builds the findings of ONE policy for ONE call; evidence is always redacted by the context."""

    __slots__ = ("_ctx", "policy")

    def __init__(self, policy: PolicySpec, ctx: CallContext) -> None:
        self.policy = policy
        self._ctx = ctx

    def violation(self, turn_id: int, matches: Sequence[Match], message: str) -> Violation:
        """One violation merging every contributing match (spans, detector kinds, confidence)."""
        if not matches:
            raise ValueError("a violation needs at least one contributing match")
        if any(m.source is Source.DETERMINISTIC for m in matches):
            source, confidence = Source.DETERMINISTIC, 1.0
        else:
            source, confidence = Source.ML, max(m.confidence for m in matches)
        spans = sorted({s for m in matches for s in m.spans})
        return self._build(
            source=source,
            detector="+".join(sorted({m.kind for m in matches})),
            confidence=confidence,
            turn_id=turn_id,
            evidence=self._ctx.evidence(spans),
            message=message,
        )

    def call_violation(self, detector: str, message: str, description: str) -> Violation:
        """A deterministic call-level violation (``turn_id = -1``) evidenced by metadata."""
        return self._build(
            source=Source.DETERMINISTIC,
            detector=detector,
            confidence=1.0,
            turn_id=CALL_LEVEL_TURN,
            evidence=self._ctx.call_evidence(description),
            message=message,
        )

    def review(self, turn_id: int, candidates: Sequence[ReviewCandidate]) -> ReviewFinding:
        """One review finding merging the uncertain candidates of a turn (max probability)."""
        if not candidates:
            raise ValueError("a review finding needs at least one candidate")
        return ReviewFinding(
            policy_id=self.policy.id,
            turn_id=turn_id,
            detector="+".join(sorted({c.detector for c in candidates})),
            probability=max(c.probability for c in candidates),
            spans=tuple(sorted({c.span for c in candidates})),
        )

    def _build(
        self,
        *,
        source: Source,
        detector: str,
        confidence: float,
        turn_id: int,
        evidence: tuple[EvidenceSpan, ...],
        message: str,
    ) -> Violation:
        p = self.policy
        return Violation(
            policy_id=p.id,
            policy_name=p.name,
            policy_type=p.type,
            severity=p.severity,
            action=p.action,
            source=source,
            detector=detector,
            confidence=confidence,
            turn_id=turn_id,
            evidence=evidence,
            message=message,
        )


class PolicyMonitor:
    """Per-call state machine of one policy. Subclasses override only the hooks they need.

    The suite calls ``on_start`` once, ``on_turn`` once per turn in strictly ascending ``turn_id`` and
    ``on_end`` once; every hook returns the findings it produced (possibly none).
    """

    __slots__ = ("emit",)

    def __init__(self, emit: FindingFactory) -> None:
        self.emit = emit

    def on_start(self) -> list[Finding]:
        return []

    def on_turn(self, ta: TurnAnalysis, preds: PredicateLookup) -> list[Finding]:
        return []

    def on_end(self) -> list[Finding]:
        return []
