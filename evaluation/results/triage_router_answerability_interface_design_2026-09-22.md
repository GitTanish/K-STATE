# triage_router answerability interface + routing design (D-050)

> **STATUS: APPROVED + LIVE-VALIDATED (2026-09-22).** Owner approved the
> interface + routing formalization; the module self-test regressions below
> pass and the live 50-case re-benchmark (both arms) confirmed the design:
> **0 false GENERATE, 0 false ABSTAIN, 7/7 unanswerable fail-closed, cross-arm
> agreement 90%. Problem 1 (g080-class answerability inversion) FORMALLY
> CLOSED.** Numbers: `triage_router_d050_report_2026-09-22.md`; DECISION.md
> D-050 RESULT. This memo records the contract that shipped.

Owner read: "Problem 1 solved at the classification level, pending interface and
routing formalization." Classification = Jev / GPT-OSS can reliably label an
evidence set SUFFICIENT / CONTRADICTED / UNKNOWN / INSUFFICIENT / IRRELEVANT
and its answerability (D-049 probe, 8 cases, repeats=3, 24/24 stable, S1-S5
pass). This memo formalizes where those labels live in the module contract and
exactly which decision rule they gate.

NO production change. Written after the D-049 probe run 19-26-44, per owner
directive 2026-09-22. Same posture as D-045/D-047.

## 1. Interface: two new typed slots at the EVIDENCE-SET level

The module already carries one evidence-set slot, `question_relevance` (noul),
beside the per-facet `f<N>_{supported,contradicted,sufficient,support_type}`
slots. Add TWO more evidence-set slots, immutable contract:

| slot key | type | criteria / instructions |
|---|---|---|
| `answerability_classification` | choice | SUFFICIENT / CONTRADICTED / UNKNOWN / INSUFFICIENT / IRRELEVANT (wording = D-049 case labels, validated verbatim) |
| `answerable` | choice | YES / NO — "a definite answer exists in this evidence, including a definite yes/no or a genuine negative answer" |

Shapes (byte-exact, from Jev `answers` map, both arms identical):

- `{"answerability_classification": {"choice": "SUFFICIENT"}, "answerable": {"choice": "YES"}}`

Lexicon frozen: the five classification strings are the ONLY accepted values;
anything else parses to a failure (rule=ERROR, never a decision) exactly as
`_noul`/`_choice_str` already fail closed.

No `reason` slot. `summary`/`text` question type returns HTTP 400 from the
System One endpoint (probed at 19-1x in D-049). Justification text is a
post-hoc diagnosis field, never a routing input. (If a provider later supports
`summary`, it may be added as EXPLAIN text only.)

## 2. Semantic mapping (evidence-set label -> evidence axes)

The classification merges the three existing axes at evidence level. It is
NOT a fourth independent axis; it is the LLM's whole-set reading of them:

- SUFFICIENT  -> relevance AND support AND sufficiency all positive (G-class).
- CONTRADICTED-> support present but for the OPPOSITE claim; includes genuine
  negatives that ARE the answer (F-class) and explicit denial (B-class).
- UNKNOWN     -> fact absent / "not provided" / value missing (C/D-class; the
  g080-class). No fact of the matter in the evidence.
- INSUFFICIENT-> related but only partial support, not decisive (E-class).
- IRRELEVANT  -> different topic entirely (H-class).

## 3. Routing rules (deterministic, frozen in module)

Decision grammar TR1..TR10, in evaluation order. All rules share the existing
posture: thresholds constants, evidence-level enums drive equals-comparisons.

1. TR1  no evidence / no facets                          -> ABSTAIN
2. TR2  any per-facet CONTRADICTED                       -> RETRY_LOCAL (corroborate)
3. TR8  any SUPPORTED absence asserting facet (D-047)    -> ABSTAIN
4. TR9a classification == UNKNOWN                        -> ABSTAIN
   TR9b classification == INSUFFICIENT                   -> RETRY_LOCAL (targeted facet/query-rewrite)
   TR9c classification == IRRELEVANT                     -> RETRY_LOCAL (query rewrite)
   (TR9 = the "never GENERATE on unknown/absence" clamp; D/C/E-class dead-end.)
5. TR10 classification == CONTRADICTED                   -> RETRY_LOCAL (corroborate)
   (catches contradiction at evidence-set level not seen per-facet; the
   B/F genuine-negative cases land here, never at GENERATE.)
6. TR3  GENERATE now requires AND:
   coverage == COVERAGE_GENERATE
   AND relevance_related
   AND classification == SUFFICIENT
   AND answerable == YES
   (all four; the label is evidence the coverage count is support-of-the-answer,
   not support-of-absence, and mutually confirms TR2/TR8.)
7. TR4 / TR5 / TR6 / TR7 unchanged (gradient fall-through).

Ordering rationale: TR2 and TR8 stay ABOVE TR9/TR10/TR3 as deterministic
contradiction/absence guards. TR9 sits upstream of TR10 and TR3 so no
UNKNOWN/INSUFFICIENT/IRRELEVANT reading can ever reach GENERATE even when the
per-facet statuses happen to look complete. TR3 swallow-tails on all four
conditions because it is the only rule that may route to GENERATE.

Fail-closed posture: if `answerability_classification` or `answerable`
parses empty / value outside the frozen lexicon, the case behaves as
"not SUFFICIENT, not YES" — TR3's AND-clause is false and the rule falls
through to the gradient (RETRY/ABSTAIN), never GENERATE. Same hyper-conservative
drift as D-047.

## 4. Delta vs D-045/D-047 contract

- NEW: `answerability_classification`, `answerable` evidence-set slots.
- CHANGED: TR3 antecedent gains `classification == SUFFICIENT` AND
  `answerable == YES`.
- NEW rules TR9a/b/c, TR10 (before TR3).
- UNCHANGED: TR1/TR2/TR4-TR8, per-facet slot set, thresholds,
  `compute_deterministic_signals` signature, `FacetDiagnosis`, `to_dict` shapes
  (add two fields to `TriageDiagnosis` output + benchmark rows).

`aggregate_triage` signature change (contract): gains `classification: str`,
`answerable: bool` keyword args (defaults "" / False). Same pattern as the
existing `chat`+`signals` arguments — deterministic callers pass parsed values.

## 5. Remaining open item (owner-owned)

Case B adjudication is still open (SUFFICIENT vs CONTRADICTED for a definite
negative that directly answers the question). This memo routes either
classification safely: B-as-SUFFICIENT would produce GENERATE of the correct
negative ("does not require labeled data"); B-as-CONTRADICTED would land TR10 →
RETRY_LOCAL corroborate. No dead-end either way; owner's read determines which
is intended, and the D-049 probe expectation field is updated (not the module).

## 6. Verification plan (module self-test additions, no production wiring)

Continue the existing `__main__` scenario table (no pytest dependency — module's
own assertions, mirrors D-047 regression):

- g080-shaped chat + classification=UNKNOWN/answerable=NO -> ABSTAIN/TR9a even
  with coverage=1.0 (both guards agree fail-closed).
- g080-shaped chat + classification empty (parse failure) -> falls through to
  RETRY/ABSTAIN gradient, never GENERATE (fail-closed on unparseable label).
- F-class (genuine negative) -> per-facet no CONTRADICTED, coverage 1.0,
  classification=CONTRADICTED/YES -> RETRY_LOCAL/TR10 (not GENERATE).
- clean G-class -> coverage 1.0 + classification=SUFFICIENT + answerable=YES
  -> GENERATE/TR3.

Ship as: this design memo + DECISION.md D-050 entry + module self-test regressions.
Owner-gated: live arm re-benchmark with the new slots (extends
`triage_router_benchmark.py` question set) only after this memo is approved.

## 7. Live validation (executed 2026-09-22 — all gates passed)

- Module self-test: parse helpers, TR9a/TR10/TR3-confirm, fail-closed on
  empty label, TR9b/TR9c — all PASS (`python evaluation/suite/triage_router.py`).
- Live 50-case (43 ans + 7 unans), jev free/unpaced + gpt `--pace 45`:
  - Unanswerable 7/7 fail-closed BOTH arms; g080 (D-046 false-accept) now
    ABSTAIN/TR8 (jev) and RETRY_LOCAL/TR9b (gpt).
  - False GENERATE **0/7 both arms** (was 1/7 g080 both arms).
  - False ABSTAIN **0/43 both arms** (TR9a never fired on answerable).
  - RETRY rate jev 28% / gpt 34%; TR9b INSUFFICIENT label dominates (11/arm)
    — the D-048 corrective-retrieval pool.
  - Agreement with D-046: jev 94%, gpt 86%; all intended-fix diffs move
    fail-closed. Within-run cross-arm agreement 90% (up from 88%).
- Case B (D-049 §5) remains owner-open; both classifications route safely
  (B-as-SUFFICIENT→GENERATE correct negative; B-as-CONTRADICTED→TR10) —
  recorded, not blocking closure.