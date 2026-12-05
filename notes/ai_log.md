# AI assistance audit log (kept live during the build)

Tools: Claude Code (Claude Opus 5.5) as the lead engineer + parallel Claude sub-agents per module;
an earlier ChatGPT-style planning answer (pasted into the session) for the initial plan.

Format: what the AI proposed -> why it was wrong -> how it was caught -> fix.

1. **Partition key for horizontal scaling (planning answer).** The plan proposed "Kafka partitioned by
   `call_id`". The frequency-cap policy (VG-002, <= 3 calls per borrower per local day) is a *cross-call*
   stateful rule: with `call_id` partitioning, a borrower's calls land on different workers and each
   worker sees count = 1, so the cap can never fire. Caught while designing the rate limiter.
   Fix: partition by `borrower_id` (all of a borrower's calls on one partition, per-call order kept
   inside it); invariant test: 1 worker vs N workers produce identical verdicts.
2. **Calling-hours rule text (planning answer).** "8 AM-7 PM" was stated with a "verify before citing"
   caveat. Verified against RBI/2022-23/108 (12 Aug 2022) and the 2027 recovery-conduct directions,
   which add an exception for borrower-authorised calls -> implemented as `borrower_authorized_callback`
   exemption; boundary semantics fixed as half-open [08:00, 19:00) and tested at 18:59:59 / 19:00:00.
3. **"PIN" regex false positive (lead, during predicate design).** A naive `\bpin\b` credential pattern
   flags "please confirm your PIN code" - in India "PIN code" is the postal code. Caught by a hard-negative
   smoke test; fixed with a `pin\b(?!\s?code)` lookahead.
4. **Verhoeff permutation table (lead, typed from model memory).** Row 4 of the position-permutation
   table had three entries scrambled. Every example test passed and the evaluation was perfect, because
   the synthetic-data generator computed check digits with the same wrong table - generator and
   validator agreed with each other, not with UIDAI. In production, real Aadhaar numbers would have
   failed validation -> silent false negatives on PII leaks. Caught by a Hypothesis property test of the
   algorithm's mathematical guarantee ("detects every adjacent transposition"). Fix: derive all eight
   rows as powers of the generating permutation; exhaustive check up to 6 digits now finds 0 misses.
   Lesson: example tests can't catch a shared wrong constant - test the invariant, not the examples.
5. **Bounded-response monitor merged obligations across sources (sub-agent code).** The distress ->
   escalation monitor kept one pending obligation; an earlier *ML-detected* distress turn absorbed a later
   *rule-detected* one, so the violation was re-attributed to the ML turn and the deterministic finding
   disappeared. Caught by the hard-rule-supremacy property test (random ML scores, seed=1). Fix:
   obligations are tracked per source class; ML can only add findings.
6. **Generator perturbation order (lead).** "Retry duplicate" copied a turn, then "clock skew" shifted
   one copy's timestamp - producing a conflicting duplicate that the engine (correctly) rejected as
   UNPARSEABLE while the label expected a VG-005 hit. Caught in per-policy error analysis. Fix: skew
   before duplicating.
7. **Spoken-number normaliser over-converted (lead).** "2.45 lakh" became "2.45 100000" because a lone
   multiplier word was converted even after a numeral -> wrong grounded amount. Caught by an extraction
   smoke test; fix: a multiplier directly after a numeral is left to the amount parser.
8. **Cross-turn PII false join (sub-agent scanner + lead joiner).** "...due on 22 November" + next agent
   turn "LN4315523265..." joined into a 12-digit Verhoeff-valid string (1-in-10 chance) -> false
   critical PII alert. Fix: fragments must be dictated groups of >= 4 digits and not glued to letters.
9. **Cross-platform byte-determinism (lead).** "Same input -> byte-identical verdicts" held on each OS but
   NOT across OSes: `Path.write_text` translates "\n" to "\r\n" on Windows, and float32 BLAS results
   differ in the last bits. Caught by running the same `uv.lock` on Windows and Linux (WSL) and comparing
   sha256 of every output. Fix: `newline="\n"` on every writer; model probabilities rounded to 6 dp where
   they enter the engine. Result: verdicts and generated data are byte-identical on both platforms.
10. **Unverified number in a write-up (lead).** The cost model was first labelled "measured prompt size"
    although the token counts were assumed. Caught on review; relabelled as an explicit estimate.

Finding (not an AI bug, recorded because it changed the design narrative): under phrasing shift the
classifier's *ranking* survives (dev AUC 0.99/0.96) but both isotonic and Platt calibration map every
out-of-template positive below the review band (p < 0.35), so the LLM escalation band never fires on
unseen phrasing. Low ECE there is a base-rate artifact (~2% positives).
