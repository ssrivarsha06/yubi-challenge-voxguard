**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification
**Candidate Name:** Srivarsha
**Institution & Roll Identifier:** Vellore Institute of Technology | 23BCE1978
**GitHub Repository Link:** https://github.com/ssrivarsha06/yubi-challenge-voxguard
**Target Commit Hash:** e4b643fc524a2544062e46696888f5e643434edd

## 1. Problem Definition
Collections voice agents place ~100k calls/day. Each call must be audited, online and post-call, for calling hours, disclosure, credential phishing, PII leaks, hallucinated amounts, cross-customer leakage, threats, third-party disclosure and distress handling. The auditor must itself be provably correct: never drop a call, never double-alert, never let a model override a hard rule, never leak the PII it finds.

## 2. Solution Approach
1. Compliance writes rules as **YAML predicates + policies** (absence, precedence, bounded response, calling window, per-borrower cap, ledger grounding), validated at load.
2. Mid-call, `/turns` returns `continue` or `terminate_call` (kill switch); `/start` gates dialling.
3. Post-call, batch audit emits one verdict per record with redacted evidence; alerts are stored exactly once.

Trade-off: deterministic rules are the auditable floor; ML only **adds** findings; the uncertain band goes to an optional Claude judge (redacted text, JSON schema) or human review. The judge is off by default, so `make run` is offline and deterministic.

## 3. User Interface
**Live Call Monitor** (`voxguard serve`, then `/`): replays calls through the streaming API, flagging each turn live. **`report.html`**: KPIs, invariants, per-policy precision/recall with Wilson CIs, calibration, latency, redacted evidence. Plus a CLI.

## 4. Architecture & Technical Approach
Per turn, once: **offset-preserving normalisation** (homoglyph/zero-width folding, Devanagari digits, English/Hindi/Tamil spoken numbers, disfluencies), so findings map to exact original characters; **checksummed PII** (Verhoeff, Luhn, PAN; split across turns); **Indian amount/account parsing** in `Decimal` against the ledger; **TF-IDF + logistic regression, isotonic-calibrated** for abuse/distress. Policies compile to finite-state monitors ordered by `(turn_id, char offset)`; sharding is by `borrower_id`.

## 5. Invariants & Edge Conditions
All automated (241 tests: Hypothesis, metamorphic, red-team); the demo re-checks three live (15/15 pass).
- Completeness: N records give N verdicts; fuzzed garbage gives UNPARSEABLE; an engine crash gives ERROR (fail closed).
- Byte-identical verdicts across reruns, input order, `PYTHONHASHSEED`, worker count and **Windows vs Linux**.
- Exactly-once alerts: `PRIMARY KEY(call_id, policy_id, turn_id)`, with `turn_id=-1`, never NULL.
- Random ML scores or a "compliant" LLM never remove a deterministic violation.
- Evidence spans are in bounds, and no raw Aadhaar, PAN or card number appears in any output or judge prompt.
- Monotonicity and prefix stability: the kill switch never needs the future.

Edge cases: 19:00:00 vs 18:59:59, DST, consented callbacks, "PIN code" (postal code), English/Hinglish/Tanglish negation, prompt injection, homoglyphs, spoken/split/Devanagari PII, conflicting duplicates, ReDoS.

## 6. Empirical Benchmarks
Seeded synthetic data, five phrasing families: train A–C, dev D (used to broaden rules), held-out E (written before tuning; errors never inspected). Windows 11, Python 3.11.5, one process, single-threaded BLAS; Linux (Python 3.11.18) gives identical verdicts.

| split | micro precision [95% CI] | micro recall [95% CI] |
|---|---|---|
| in-template (A–C) | 1.000 [0.983, 1.000] | 0.987 [0.962, 0.996] |
| dev (D) | 1.000 [0.979, 1.000] | 0.924 [0.879, 0.954] |
| **held-out (E)** | **0.471 [0.437, 0.505]** | **0.784 [0.746, 0.817]** |

On E, structural policies (VG-001/002/006/007) score 1.00/1.00 and PII (VG-005) scores 0.93/1.00. Phrasing-dependent rules don't generalize: disclosure precision is 0.10, and recall is 0.50 for credentials, 0.60 for threats, 0.00 for third-party and 0.57 for distress. Calibration ECE is 0.025 vs 0.233 uncalibrated, but the AUC on E is 0.79/0.96 and no E positive reaches p ≥ 0.35, so the low ECE is a base-rate artifact. Throughput is **124 calls/s on one core (49× the 2.53 calls/s requirement)**; latency per call is p50 8.2 ms, p99 10.3 ms; per turn p99 4.7 ms. Online replay: the kill switch fired on the exact labelled turn in 138/214 cases. The demo run takes ~40 s; the Docker build was not timed locally (no Docker), and CI enforces 180 s.

## 7. Trade-Offs & Scalability
Regex rules: precise and explainable, brittle to paraphrase (see E). Char n-grams: fast, no semantics. SQLite: simple exactly-once. At 10× (25 calls/s, ~250 turns/s) CPU fits ~2 cores; bottlenecks are in-process cap state, SQLite's single writer and judge cost. Remedy: Kafka partitioned by `borrower_id`, Redis cap store, Postgres alerts, a multilingual embedding classifier (ONNX) and rank-based judge routing.

## 8. AI Assistance Audit Log
Tools: Claude Code (Claude Opus 5.5) plus parallel sub-agents; an earlier chat plan. Full log: `notes/ai_log.md`.
- **Verhoeff table:** typed from model memory with a scrambled row. The generator shared it, so every example test passed while real Aadhaar numbers would have failed. A property test of the transposition guarantee caught it; the table is now derived.
- **Distress monitor:** a sub-agent's version let an ML trigger absorb a rule trigger. The supremacy property test caught it.
- **Planning advice:** "partition by call_id" breaks the per-borrower cap; we partition by `borrower_id`.
