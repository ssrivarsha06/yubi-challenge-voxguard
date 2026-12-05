# Policy DSL - rules as data

A policy pack (`policies/default.yaml`) has two parts:

* **predicates** - *what to recognise in one turn*: a speaker filter plus any of regex clauses
  (run on the normalised text) and detector clauses (`pii.*`, `amount.mention`, `account.ref`,
  `ml.abuse`, `ml.distress`), with optional `negation_guard` and `unless` exclusions.
* **policies** - *a property over the call* built from predicates, with a severity and an action.

| type | pattern (Dwyer et al.) | params | fires when |
|---|---|---|---|
| `forbidden` | Absence | `predicate` | the predicate matches any turn |
| `required_before` | Precedence | `requires: [..]`, `guarded` | `guarded` matches before every `requires` has matched |
| `forbidden_after` | Scoped absence | `trigger`, `forbidden`, `reset?` | `forbidden` matches after `trigger` (until `reset`) |
| `response_within` | Bounded response | `trigger`, `response`, `within_turns`, `counted_speaker` | no `response` within N counted turns after `trigger` |
| `time_window` | call-level | `start`, `end`, `exempt_if_borrower_authorized` | local dial time outside `[start, end)` |
| `rate_limit` | cross-call | `max_calls`, `window: local_day` | the borrower's (N+1)-th call that local day |
| `grounding` | ledger fact-check | `check: amounts \| identifiers`, `tolerance_inr` | a spoken amount / account id contradicts the ledger |

Ordering inside a call is the total order `(turn_id, character offset)`, so "before" and "after"
are exact even within one utterance. Safety properties (`forbidden*`, `required_before`) are decided
online on the prefix seen so far - that is what lets the kill switch act mid-call. Liveness-style
obligations (`response_within`) additionally get an end-of-call evaluation.

Severity: `low < medium < high < critical`. Actions: `log`, `flag_for_review`, `alert`,
`block_dial` (pre-dial gate), `terminate_call` (mid-call kill switch).

Everything is validated when the pack loads (`voxguard validate-policies`): unknown keys, bad
regexes, unknown detectors, dangling predicate references, wrong params for a type and duplicate ids
are configuration errors. The pack's SHA-256 fingerprint is stamped on every verdict, so every
alert can be traced to the exact rule version that produced it.

## Adding a rule live (worked examples)

**"The agent must never promise to waive charges."** (absence; 7 lines)

```yaml
predicates:
  waiver_promise:
    speaker: agent
    negation_guard: true
    any_of:
      - regex: '\b(?:waive|write\s+off|cancel)\w*\b[^.?!]{0,30}?\b(?:late\s+fee|penalty|charges?|interest)\b'
policies:
  - {id: VG-011, name: No waiver promises, type: forbidden, severity: high, action: alert,
     params: {predicate: waiver_promise}}
```

**"Mention the grievance channel before the call ends if the customer complains."** (bounded response)

```yaml
predicates:
  complaint:
    speaker: customer
    any_of: [{regex: '\b(?:complain\w*|grievance|ombudsman|harass\w*)\b'}]
  grievance_info:
    speaker: agent
    any_of: [{regex: '\b(?:grievance\s+(?:officer|cell|redressal)|ombudsman|nodal\s+officer)\b'}]
policies:
  - {id: VG-012, name: Grievance channel on complaint, type: response_within, severity: medium,
     action: flag_for_review, params: {trigger: complaint, response: grievance_info, within_turns: 3}}
```

**"Max 2 calls per day for borrowers flagged vulnerable."** - a second pack (or a per-campaign pack)
with `rate_limit: {max_calls: 2}`; packs are just files, selected with `--policies`.

Run `voxguard validate-policies path.yaml`, then `voxguard audit --policies path.yaml ...` - no code
changes, no redeploy of the engine.
