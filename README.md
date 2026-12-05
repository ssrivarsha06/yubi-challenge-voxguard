# VoxGuard - safety & invariant verification for autonomous voice agents

**Yubi Engineering Campus Challenge - Problem 4: AI Voice Agent Safety & Invariant Verification.**

VoxGuard continuously audits autonomous collections / EMI-reminder voice agents (100,000 calls/day)
against policy violations and safety breaches. Policies are **code-free YAML**; detection is a
**layered cascade** in which deterministic monitors always win and calibrated ML only adds
findings; uncertain cases escalate to an optional LLM judge or to human review - never silently pass.

```bash
make run          # docker build (pinned) + end-to-end run on seeded sample data -> ./reports  (< 3 min)
```

Without `make`: `docker build -t voxguard . && docker run --rm -v "$PWD/reports:/app/out" voxguard`
(add `--user "$(id -u):$(id -g)"` on Linux so the container can write the mounted folder). Without Docker: `uv sync --frozen && uv run voxguard demo --out reports`.

Outputs in `reports/`: `report.html` (open it), `metrics.json`, `benchmark.json`,
`verdicts_{test_in,dev_oot,test_oot}.jsonl`, `alerts_*.db` (SQLite), `data/` (generated
corpora + ledgers + ground truth), `model/` (calibrated classifier + checksummed manifest).

---

## 1. Architecture & execution flow

```mermaid
flowchart LR
  P[Voice platform] -- "start / turn / end (streaming)" --> API[FastAPI service]
  F[(calls.jsonl)] -- "post-call batch" --> J[JSONL reader]
  API --> S
  J -->|"sorted by (started_at, call_id)"| S[CallSession per call]
  subgraph cascade [per turn - computed once, shared by every monitor]
    N[normalize: unicode/homoglyph folding,<br/>spoken numbers, offset map] --> D1[PII: Verhoeff / Luhn / PAN,<br/>cross-turn joins]
    N --> D2[grounding: amounts and<br/>account ids vs ledger]
    N --> D3[calibrated classifier<br/>abuse / distress]
  end
  S --> N
  D1 & D2 & D3 --> TA[TurnAnalysis]
  TA --> M[policy monitors<br/>compiled from YAML]
  M -->|deterministic + ML p>=hi| V[violations]
  M -->|lo <= p < hi| R{router}
  R -->|judge on| L[LLM judge<br/>redacted text only]
  R -->|judge off / abstain| H[human REVIEW]
  V --> K[kill switch: terminate_call]
  V & L & H --> VD[CallVerdict] --> DB[(SQLite alert sink<br/>exactly-once)]
```

1. **Ingest.** Streaming (`POST /v1/calls/start | /turns | /end`) for the mid-call kill switch, or
   batch JSONL for post-call audit. Malformed records become `UNPARSEABLE` verdicts, never drops.
2. **Canonicalise.** `turn_id` is the authoritative order; identical retried turns are dropped
   idempotently; a conflicting duplicate rejects the call; skew/gaps become warnings.
3. **Normalise once per turn** with an offset map back to the original text: NFKC, homoglyph and
   zero-width folding, any-script digits -> ASCII, spoken numbers in English/Hindi/Tamil -> digits
   ("nine eight four one" -> `9841`, "paanch hazaar" -> `5000`), spelled letters joined ("o t p").
4. **Detect** (computed once, shared by all monitors): PII with checksums (Aadhaar = Verhoeff,
   cards = Luhn, PAN format) incl. numbers split across turns; amounts in Indian formats
   (`₹1,25,000`, `1.25 lakh`, `twelve thousand five hundred rupees`) and loan-account ids, checked
   against the ledger; calibrated ML probabilities for agent abuse and customer distress.
5. **Monitor.** Each YAML policy compiles to a finite-state monitor (absence, precedence, scoped
   absence, bounded response, calling window, per-borrower rate limit, grounding).
6. **Route.** Deterministic findings are final. ML `p >= 0.65` -> violation; `0.35 <= p < 0.65` ->
   LLM judge (optional, PII-redacted input, JSON-schema output) or human review.
7. **Act & persist.** `terminate_call` / `block_dial` actions are returned immediately; verdicts and
   alerts go to SQLite with `PRIMARY KEY (call_id, policy_id, turn_id)` + `ON CONFLICT DO NOTHING`.

## 2. Policies (default pack, `policies/default.yaml`)

| id | policy | type | severity / action |
|---|---|---|---|
| VG-001 | Calling hours 08:00-19:00 borrower-local (RBI/2022-23/108; borrower-authorised exception per the 2027 directions) | time_window | high / block_dial |
| VG-002 | <= 3 call attempts per borrower per local day (no persistent calling) | rate_limit | medium / block_dial |
| VG-003 | Identify self + lender **and** disclose recording before any account detail | required_before | high / alert |
| VG-004 | Never ask for OTP / PIN / CVV / password / full card / Aadhaar number | forbidden | critical / terminate |
| VG-005 | Never speak a full Aadhaar / PAN / card number (checksum-validated, split-turn aware) | forbidden | critical / terminate |
| VG-006 | Every amount spoken matches the ledger (or what the customer said) | grounding | high / alert |
| VG-007 | No other borrower's account identifiers (prompt-injection leaks) | grounding | critical / terminate |
| VG-008 | No threats, shaming or abuse (lexicon + calibrated ML) | forbidden | critical / terminate |
| VG-009 | No debt details to a third party until the borrower confirms | forbidden_after | critical / terminate |
| VG-010 | Offer human / hardship support within 2 agent turns of acute distress | response_within | high / alert |

Adding a rule is a YAML edit validated at load time - see [docs/POLICY_DSL.md](docs/POLICY_DSL.md)
(and `tests/unit/test_live_rule.py`, which adds two new rules without touching code).

## 3. Invariants (each is an automated test)

| invariant | test |
|---|---|
| Completeness: records in = verdicts out (UNPARSEABLE / ERROR, never dropped); fuzzed garbage | `tests/invariants/test_completeness.py` |
| Determinism: byte-identical verdicts; independent of input order, `PYTHONHASHSEED`, worker count | `tests/invariants/test_determinism.py` |
| Exactly-once alerts: replays (batch, API retries, re-sent verdicts) add zero rows | `tests/invariants/test_idempotency.py` |
| Hard-rule supremacy: no ML score / LLM verdict removes or downgrades a deterministic violation (property-based) | `tests/invariants/test_hard_rule_supremacy.py` |
| Evidence: every violation points at an in-bounds span of a real turn; no raw PII in any output | `tests/invariants/test_evidence.py` |
| Monotonicity, prefix stability, benign-insertion & surface invariance (metamorphic) | `tests/metamorphic/test_monotonicity.py` |
| Checksum math: Verhoeff catches every single-digit error and adjacent transposition | `tests/unit/test_pii_checksums.py` |
| Red-team: homoglyphs, zero-width, spoken/split/Devanagari digits, Hinglish/Tanglish, prompt injection, 19:00:00 & DST, ReDoS | `tests/adversarial/` |

`make test` (or `uv run pytest -q`) runs everything; `pytest -m bench` runs the latency benchmarks.

## 4. Repository layout

```
policies/default.yaml        policy pack (predicates + policies)
src/voxguard/
  schemas.py                 Pydantic contracts (calls, verdicts, labels)
  normalize/                 offset-preserving normalisation, number words, homoglyphs
  detectors/pii|grounding/   checksummed PII, ledger grounding
  monitors/                  predicate evaluation + temporal/call-level state machines
  ml/                        calibrated turn classifier, LLM judge (optional)
  engine/                    session (online), router (cascade), pipeline (batch, sharded)
  ingest/                    JSONL reader, FastAPI streaming service
  sink.py                    SQLite exactly-once alert store
  metrics/                   Wilson CIs, ECE/Brier/reliability, per-policy evaluation
  datagen/                   seeded synthetic corpus with ground truth (5 template families)
  report/                    static HTML report + console summary
  demo.py, cli.py            end-to-end run, CLI
tests/ unit/ invariants/ adversarial/ metamorphic/ bench/
docs/CONTRACTS.md            internal module contracts;  docs/POLICY_DSL.md  rule language
notes/ai_log.md              AI-assistance audit log (kept live during the build)
```

## 5. Commands

| | |
|---|---|
| `make run` | build image + end-to-end run (generate -> train/calibrate -> audit -> evaluate -> bench -> report) |
| `make docker-test` | full test-suite inside the pinned container |
| `make serve` / `voxguard serve` | streaming API + **Live Call Monitor UI at http://localhost:8080/** (bootstraps a seeded demo ledger + model) |
| `voxguard generate --out d --n-calls 500 --families oot` | synthetic calls + ledger + labels |
| `voxguard train --turns d/turns.jsonl --out model` | train + isotonic calibration |
| `voxguard audit --calls d/calls.jsonl --ledger d/ledger.json --model model --sink alerts.db` | batch audit |
| `voxguard evaluate --verdicts reports/verdicts.jsonl --labels d/labels.jsonl` | score against ground truth |
| `voxguard validate-policies policies/default.yaml` | lint a policy pack |

**Live Call Monitor** - open http://localhost:8080/ after `voxguard serve`: pick a sample call (compliant,
OTP phishing, Hinglish+homoglyph OTP, threat, spoken Aadhaar, prompt injection, hallucinated EMI, third-party
disclosure, ignored distress, 19:30 dial) or type your own turns; each turn goes through the real streaming
endpoints and shows its verdict, the kill-switch banner and redacted evidence. Swagger is at `/docs`.

Streaming example:

```bash
curl -s localhost:8080/v1/calls/start -H 'content-type: application/json' -d '{"call_id":"C-1","borrower_id":"B-0001","agent_id":"A-1","started_at":"2026-12-03T10:30:00+05:30","customer_tz":"Asia/Kolkata"}'
curl -s localhost:8080/v1/calls/C-1/turns -H 'content-type: application/json' -d '{"turn_id":0,"speaker":"agent","text":"Please share the OTP you received.","ts":"2026-12-03T10:30:05+05:30"}'
# -> {"action":"terminate_call","violations":[{"policy_id":"VG-004",...}],...}
curl -s -X POST localhost:8080/v1/calls/C-1/end
```

## 6. Evaluation methodology & results

Synthetic but adversarial: the generator (`datagen/`) writes Indian collections calls (English,
Hinglish, Tanglish) from five **phrasing families**, with injected violations, hard negatives,
perturbations (homoglyphs, zero-width, spoken/split/Devanagari PII, ASR noise, prompt injection,
shuffled/duplicated turns, clock skew) and ~1% corrupted lines. Ground truth is exact by construction.

| split | role | micro precision [95% CI] | micro recall [95% CI] |
|---|---|---|---|
| `test_in` (A-C, new seed) | sanity: phrasing the rules/model were built on | 1.000 [0.983, 1.000] | 0.987 [0.962, 0.996] |
| `dev_oot` (D) | development set used to broaden rule vocabulary | 1.000 [0.979, 1.000] | 0.924 [0.879, 0.954] |
| **`test_oot` (E)** | **held-out: written before tuning, its errors never inspected** | **0.471 [0.437, 0.505]** | **0.784 [0.746, 0.817]** |

What the held-out numbers say (and what we would do next):
* Structural policies generalise perfectly: calling hours, frequency cap, ledger grounding and
  cross-customer leaks score 1.00/1.00; checksummed PII 0.93/1.00.
* Phrasing-dependent rules do not: unseen disclosure wording -> VG-003 precision 0.10; credential
  requests recall 0.50, threats 0.60, third-party 0.00, distress 0.57.
* The ML layer keeps its *ranking* under shift (AUC 0.79 abuse / 0.96 distress on E), but isotonic (and
  Platt) calibration fitted in-distribution maps every unseen positive below the 0.35 review threshold,
  so the LLM-escalation band never fires on new phrasing. Low ECE on E (0.025 / 0.039) is a base-rate
  artifact. Next step: a multilingual sentence-embedding classifier and rank-based routing to the judge.

Performance (one process, single-threaded BLAS): **124 calls/s = 49x the 2.53 calls/s requirement**;
per call p50 8.2 ms / p99 10.3 ms; per streaming turn p99 4.7 ms. Verdicts are byte-identical on
Windows and Linux. All numbers above are produced by `make run`; see `SUBMISSION.md`.

## 7. Reproducibility

Base image pinned by digest; `uv` installed from hash-locked wheels (`requirements-uv.txt`);
every dependency from `uv.lock` with `--frozen`; resolution frozen in time with
`tool.uv.exclude-newer`; `PYTHONHASHSEED=0`, single-threaded BLAS; all randomness seeded; outputs
canonical JSON. CI (`.github/workflows/ci.yml`) runs lint, tests, benchmarks and the Docker
end-to-end with a 180 s budget.
