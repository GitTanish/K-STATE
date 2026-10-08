# The "6 genuine residual omissions" are mostly not omissions

Recorded 2026-10-07. Rs 0, no model calls. Script:
`evaluation/suite/audit_unprompted_scope.py`. Inputs:
`unprompted_fact_adjudication_2026-10-07.json`, the nemotron-550b generation
artifact, and `books_v2.json`.

## What was claimed

Hand adjudication of the 32 LLM-flagged `not_asked` facts concluded: "the LLM audit
was ~83% false positive. 6 of 35 flagged facts are genuinely unprompted," with the
generator-failure count standing at ~15. A follow-up brief described the 6 as sharing
one signature — **"the model stated the first element of a pair and stopped"** — and
proposed an atomic-pairing enumerate prompt to recover them.

## What the evidence shows

The 6 were re-derived from independent evidence rather than by re-reading the
adjudication's reasoning. Two tests, both objective:

- **T1 — does the dataset's own `reference_answer` state the fact?** If the gold
  answer omits it, the generator cannot be faulted for omitting it either.
- **T3 — did the generator actually state it?** Read the real answer text.

| bucket | out of scope | weak | in scope |
|---|---|---|---|
| `unprompted` (6) | 3 | 2 | **1** |
| `borderline` (6) | 0 | 5 | 1 |

**The "6 genuine omissions" figure does not survive. The generator did not omit them.**

### The decisive case: g050

Adjudicated `unprompted` as *"asks the train/test difference; parameter count is
unrelated."* The generator's answer, point 4:

> **Parameters become fixed**: During training, four parameters are learned for each
> batch-normalized layer: γ (scale), β (offset), μ (mean), and σ (standard
> deviation). At test time, μ and σ become fixed constants (the running averages),
> while only γ and β remain as learned parameters.

That is the fact, stated completely and correctly. It was scored as an omission.

### The `borderline` bucket is the real signal

Three of six have the generator stating the fact **and** the dataset's own
`reference_answer` covering it — so these are judge false negatives, not omissions:

| fact | generator said it | `reference_answer` covers it |
|---|---|---|
| g083-f02 | **1.00** | **1.00** |
| g066-f02 | 0.80 | 0.80 |
| g065-f01 | 0.67 | 0.67 |

g083-f02 is exact. The generator's point 6 reads: *"one can train the smaller model
only on the original training points, but train it to copy other features of the model,
such as its posterior distribution over the incorrect classes (Hinton et al., 2014,
2015)."* The reference answer is *"A student model is trained on outputs from a larger
teacher model and can copy the teacher's posterior distribution over incorrect
classes."* Same content, scored as not-stated.

### Where the original adjudication was right

Its **scope** reasoning holds for 3 of the 6, and those are genuine non-omissions:

- **g003-f02** (`robustness = low outlier sensitivity`) restates the premise of a
  question that already says "robust to outliers". The `reference_answer` omits it too.
- **g068-f03** (`fixed hyperparameter before training`) was never requested by a
  question asking *which probability* applies to hidden units.
- **g050-f03** is the flip: correctly adjudicated as out of scope, but the generator
  stated it anyway, so it is a success scored as a failure.

## Consequence: the atomic-pairing prompt does not target these failures

The pairing hypothesis is **refuted by the data it was proposed for**. Zero of the 6
show the paired-truncation signature. The prompt targets "the model stated the first
element of a pair and stopped"; these are facts that are either single-element,
restate the premise, or sit outside the question entirely. A sentence demanding
"state each side as its own sentence, do not stop at the first" cannot recover a fact
the model has no prompt to state.

## Update: the pairing arm was run anyway, and it confirms the null

A 50-case NIM run of the pairing prompt completed (`gen_nemotron550b_pairing_k20_2026-10-07.json`).
It was launched outside this audit; this section scores it rather than assuming.

**First, the run is partly broken and must be scored like-for-like.** 9 of 50 cases
(`g004`, `g006`, `g014`, `g015`, `g016`, `g050`, `g052`, `g069`, `g074`) wrote the literal
string `"Generation error fallback channel triggered."` — a 44-character stub, not an
answer. Every one of them failed identically:

> `RuntimeError: Model matrix failed to resolve channel path for streaming: FINAL`

That is a routing fault at the FINAL stage, not rate limiting (latencies were a
uniform ~3.7 s against a ~10 s baseline — a fast failure, not a slow timeout). The
baseline arm had **0** such fallbacks. Comparing all 110 answerable facts would
therefore compare a real run against 9 error strings and produce a meaningless
`-0.134`. The `g050-f03` case that mattered most is one of the broken nine, so it
cannot be measured at all.

Excluding every case invalid in either arm, 89 answerable facts remain comparable:

| | baseline | pairing | delta |
|---|---|---|---|
| macro lexical fact coverage | 0.6698 | 0.6870 | **+0.0172** |

7 facts improved, 6 regressed. On the 6 adjudicated `unprompted` facts that survive
clean comparison: `g003-f02` +0.00, `g066-f03` +0.00, `g068-f03` +0.00, `g071-f02` +0.00,
`g071-f03` **−0.25**. **`g050-f03` is unavailable** (routing failure).

**Verdict: no evidence pairing recovers the omissions it was built for.** The +0.017
macro gain comes entirely from unrelated facts (`g067-f01/f02`, `g053-f01`, `g076-f01`),
and it is well inside lexical-noise range on 89 facts. The specific target — paired
facts truncated after the first element — moved by **zero** on 4 of 5 measurable cases
and went *backwards* on the fifth.

## Root cause of the routing failures

Traced to first principles; it is arithmetic in this repo, not an NIM outage.

1. `graph.py` streams `Stage.FINAL` through `router.astream_text`.
2. `_get_stage_permutations` (model_router.py:169) builds the sweep from **provider
   keys**. NIM has exactly one `NVIDIA_API_KEY`, so `len(perms) == 1`.
3. `max_attempts = len(perms) * 2 = 2` — two attempts on the *same* key. With one key
   there is nothing to rotate to; "two sweeps across the provider/key matrix" is a
   1-element matrix.
4. Backoff is 1s then 2s = **3.0s of sleep**, plus two fast HTTP rejections. Observed
   fallback latencies: min 3.62, max 4.08, mean 3.74s. That is the retry budget
   exhausted, not a timeout. Baseline cases ranged 1.25–69.91s.
5. All 9 booked `{"prompt": 0, "completion": 0, "total": 0}` — no generation occurred.

### Two bugs, not one

**Error masking.** `astream_text` discarded `last_error` and raised a generic
`"Model matrix failed to resolve channel path for streaming: FINAL"`. The sibling
`ainvoke_stage` correctly re-raises `last_error`. The real 429 never reached the log,
which is why this looked like a routing fault.

**Silent corruption.** `graph.py` wrote the stub into the normal `answer` field with
only `reason: "generation_error"`. It is non-empty, so any filter on answer presence
counts it as a real answer that omitted every fact. That is what turned 9 provider
errors into an apparent `-0.134`.

### Fixes applied

Diagnostic correctness (the incident was misleading without these):

- `model_router.py` `astream_text`: tracks `last_error` and re-raises it; logs
  `perms` length and the exception type/message; raises a 30s backoff cap instead of
  8s when `len(perms) < 2`, since no rotation exists to fall back on.
- `graph.py`: sets `answer_valid` explicitly (True on success, False on both stub
  paths) and logs the case id.
- `atomic_fact_judge.py`: skips any answer with `answer_valid is False` or
  `generation_fallback`, prints them, and records `skipped_invalid_answers` in the
  output. A stub is now counted as *no answer produced*, never as an answer that
  omitted every fact.

Rate-limit resilience (the actual prevention):

- `config.py` gains `provider_rpm`, parsed from `KSTATE_PROVIDER_RPM`
  (`"nvidia=30,groq=60"`). Default `nvidia=30` against NIM's 40 RPM ceiling.
- `model_router.py` gains `_Pacer`: a per-provider minimum-interval gate that
  serialises only the *decision* to send, not the I/O, so concurrent callers still
  overlap. Wired into both `ainvoke_stage` and `astream_text`, ahead of the request
  and inside the retry loop so retries are paced too. Unlisted providers are
  unthrottled.

Backoff reacts after a refusal; pacing stops the request being made. With one key
there is nothing to rotate to, so the second is the only real defence.

Measured: 5 concurrent streams at a 10 RPM ceiling produced inter-request gaps of
0.109–0.125s (0.1s floor), i.e. the burst is serialised into the target rate rather
than fired together.

- `tests/test_model_router_unit.py`: 5 new regression tests — 429 surfaces as a 429;
  single-key backoff cap; `_parse_rpm_map` drops malformed entries instead of raising
  at import; `_Pacer` enforces its interval; only listed providers are paced; and an
  end-to-end case where a provider 429s on sub-ceiling spacing and all 4 concurrent
  streams still succeed because pacing prevents the collision.
  **Full suite: 308 passed** (was 301).

Applied to the corrupt artifact, the guard changes the denominator: 44 scorable
cases → **35 genuinely scorable**, 9 skipped, 6 gate-blocked.

### Not a quality result

The `+0.017` was measured on a subset selected by excluding invalid cases, and the
cleanest facts recovered were unrelated to the hypothesis. **It must not be reported
as an improvement from the pairing prompt.** The win here is evaluation integrity:
a provider failure is no longer counted as a fact-omitting answer.

## What follows

1. **The hypothesis is dead.** Do not iterate on this prompt. Re-run only to measure
   it properly, never as an attempt to recover these 6.
2. **Pacing is now in place**, so a small real-NIM burn-in under the 30 RPM ceiling
   can validate the integration without a long paid campaign. A ~500-query
   infrastructure burn-in does not need the API — the failure mode is now covered by
   mocked deterministic tests.
3. This is filed as a **failure-injection / provider rate-limit handling** finding,
   not a model-quality result.

## What the evidence actually supports

The judge is **over-reporting omissions**, not the generator dropping pairs:

1. `unprompted_fact_audit` flagged 35 facts; the LLM pass was ~83% false positive.
2. Hand adjudication cut that to 6 + 6 borderline.
3. This audit finds **at least 4 of those 12 are judge false negatives** (g050-f03,
   g083-f02, g066-f02, g065-f01), because the generator stated them and the gold
   `reference_answer` agrees.

**Fix the judge's fact-matching before optimising the generator against it.**
Otherwise prompt work is being steered by a noisy score.

## Caveats on this audit

- The lexical-grounding test (T2) is **unreliable and was effectively discarded**: it
  returned 0.00 for g065-f03, where "probabilistic responsibilities" appear verbatim
  in the question. Its 0.34 thresholds are heuristic. **Trust T1 (`reference_answer`
  coverage) and T3 (reading the answer), not T2.**
- The audit script's first run was wrong and said so loudly: it printed empty fact
  statements and `6/6 OUT OF SCOPE`. Cause: `books_v2.required_facts` is a plain list
  of **strings**, while the statement text lives only in `fact_manifest.json`, and the
  first version let a statement-less dict overwrite the good entry. Fixed by reading
  the manifest first and asserting coverage (`missing for books_v2 anchors: none`).
  An all-or-nothing result on a heuristic test is a reason to distrust the test, not
  to accept it.
- Coverage numbers are lexical, not semantic. They agree with direct reading on every
  case cited above, but they are not a substitute for reading.
- This audit did **not** re-verify the ~9 generator failures outside these 12. The
  "~15 real failures" figure is untouched by this work.
- The pairing-arm comparison uses the same lexical coverage metric as the rest of this
  document, so it inherits its limits. It is used here only for a **directional** call
  on whether the target facts moved, and the 4-of-5 exact-zero result is strong enough
  for that. The +0.017 macro delta should not be quoted as an effect size.
