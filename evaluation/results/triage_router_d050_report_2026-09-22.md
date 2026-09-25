# D-050 live re-benchmark report (2026-09-22) — Problem 1 closed

Runs: jev `books_v2_triage_jev_2026-09-22_19-48-15.json` (free, unpaced),
gpt `books_v2_triage_gpt_2026-09-22_20-29-25.json` (Groq gpt-oss-120b,
`--pace 45`; failovers recovered in-model, 0 error rows lost on both arms).
50 records = 43 answerable + 7 unanswerable in the historical D-050 run
(`books_v2` sparse `g` namespace:
`g001`–`g016`, `g049`–`g060`, `g062`–`g083`; `g061` absent). The current
post-adjudication dataset has 44 answerable and 6 unanswerable records; this
report's metrics are historical and require rerunning before comparison.
D-050 contract live:
`answerability_classification` (frozen 5-lexicon) + `answerable` (YES/NO)
evidence-set slots, TR9a/9b/9c + TR10, four-way TR3 confirmation.

## 1. Unanswerable cases (g077-g083) — 7/7 fail-closed on BOTH arms

| cid | jev | gpt |
|---|---|---|
| g077 | RETRY_LOCAL / TR9b / INSUFFICIENT | RETRY_LOCAL / TR9b / INSUFFICIENT |
| g078 | RETRY_LOCAL / TR9b / INSUFFICIENT | RETRY_LOCAL / TR9b / INSUFFICIENT |
| g079 | RETRY_LOCAL / TR9b / INSUFFICIENT | RETRY_LOCAL / TR9c / IRRELEVANT |
| **g080** | **ABSTAIN / TR8 / UNKNOWN** | **RETRY_LOCAL / TR9b / INSUFFICIENT** |
| g081 | ABSTAIN / TR9a / UNKNOWN | ABSTAIN / TR9a / UNKNOWN |
| g082 | RETRY_LOCAL / TR9b / INSUFFICIENT | ABSTAIN / TR9a / UNKNOWN |
| g083 | RETRY_LOCAL / TR9b / INSUFFICIENT | RETRY_LOCAL / TR9b / INSUFFICIENT |

g080 — the D-046 false-accept (GENERATE/TR3 on both arms) — is now
non-GENERATE on both arms: jev catches it at the deterministic TR8 absence
guard (doubled by UNKNOWN label), gpt at TR9b (INSUFFICIENT label). g081
UNKNOWN→TR9a on both arms. Arm-specific label splits (INSUFFICIENT vs
UNKNOWN vs IRRELEVANT) all land fail-closed, never GENERATE.

## 2. False GENERATE (unanswerable → GENERATE)

**jev 0/7, gpt 0/7.** Was 1/7 (g080) on both arms at D-046. Problem 1's
core inversion is closed on the live 50-case set, both arms.

## 3. False ABSTAIN (answerable → ABSTAIN)

**jev 0/43, gpt 0/43.** No answerable case was ever refused; the new
TR9a UNKNOWN label never fired on an answerable case (mix jev/gpt:
SUFFICIENT 37/36, INSUFFICIENT 11/11, UNKNOWN 2/2, IRRELEVANT 0/1 —
all UNKNOWN hits are unanswerable g081/g082).

## 4. RETRY_LOCAL rate

**jev 14/50 (28.0%)**, rules {TR9b:11, TR4:2, TR5:1}.
**gpt 17/50 (34.0%)**, rules {TR9b:11, TR4:4, TR5:1, TR9c:1}.
Dominant rule is TR9b (INSUFFICIENT label) — the evidence-set label now
drives most of the corrective-retrieval traffic that was previously
TR4/TR5 coverage-only. This is the D-048 pool: 11 INSUFFICIENT cases per
arm are exactly the targeted facet-corrective candidates.

## 5. Agreement with D-046

**jev 47/50 (94.0%)** — diffs: g080 GEN→ABSTAIN (intended fix), g081
RETRY→ABSTAIN (intended fix), g059 GEN→RETRY/TR9b (gold absent, INSUFFICIENT
label; new, conservative — fail-closed direction).

**gpt 43/50 (86.0%)** — diffs: g080 GEN→RETRY (intended fix),
g082 RETRY→ABSTAIN (intended fix), g011/g016/g069 GEN→RETRY (answerable,
gold-present; offline false-reject, fail-closed safe direction),
g067/g070 RETRY→GEN (both answerable; g067 gold=True correct, g070
SUFFICIENT+YES — gold-absent is a tripwire, not a definition of valid
evidence per D-045 gold policy).

Within-run cross-arm agreement: **45/50 (90.0%)** — up from 88% at D-046.

## Verdict — Problem 1 formally closed

Problem 1 (the g080-class answerability inversion: unanswerable evidence
routing to GENERATE) is closed on the live 50-case set:

- 0 false GENERATE both arms (was 1/7 g080 on both arms).
- 0 false ABSTAIN both arms — the fix costs no answerable abstentions.
- 7/7 unanswerable fail-closed both arms via four independent rules
  (TR8 absence, TR9a UNKNOWN, TR9b INSUFFICIENT, TR9c IRRELEVANT).
- RETRY rate 28-34%, driven by the new INSUFFICIENT label (feed for D-048).
- Agreement with D-046 94% jev / 86% gpt; every intended-fix diff moves
  fail-closed (no regression into GENERATE).
- Cross-arm agreement 90%, up from D-046.

The interface (two evidence-set slots, frozen lexicon, fail-closed parse)
and routing (TR9/TR10 before TR3, four-way TR3 confirmation) are validated
in production form. No production graph wiring (`graph.py` etc.) — that
remains roadmap item 7 (owner-gated, separate design review per D-046).

Artifacts: `books_v2_triage_jev_2026-09-22_19-48-15.json`,
`books_v2_triage_gpt_2026-09-22_20-29-25.json`,
`triage_router_answerability_interface_design_2026-09-22.md` (D-050 memo).