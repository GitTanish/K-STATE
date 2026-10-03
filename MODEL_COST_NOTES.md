# Model cost notes — candidate grader/generator swaps

Recorded 2026-10-03. Reference only; **no model has been changed.** Nothing here
is wired into `policy.py`.

## The two candidates

| | Meta: Muse Spark 1.2 Contributor | OpenAI: GPT-4.1 Nano |
|---|---|---|
| model id | `meta/muse-spark-1.2-contributor` | `openai/gpt-4.1-nano` |
| context | 1.0M | 1.0M |
| input / 1M | $0.100 — **₹10.12** | $0.100 — **₹10.12** |
| cached / 1M | $0.0020 — **₹0.20** | $0.025 — **₹2.53** |
| output / 1M | $0.200 — **₹20.24** | $0.400 — **₹40.48** |

**Input is identical.** The differences are output (Muse 2× cheaper) and cached
input (Muse **12.6×** cheaper).

Muse Spark 1.2 Contributor is described by the provider as a reasoning model on
the *contributor* tier, aimed at developers starting at lower cost. Contributor
tiers normally carry tighter rate limits and are not the provider's strongest
tier — a real risk if it is ever promoted to gate *production* refusals.

## Cost against our actual measured workload

Token counts are **estimates from measured characters** (~4 chars/token), because
the frozen production artifact records `usage.prompt/completion/total` as **0** —
the known `stream_usage` gating issue (`architecture_audit.md` #9). Treat these
as ±25%, not as measured figures.

| | Muse Spark 1.2 | GPT-4.1 nano |
|---|---|---|
| doc-grading call (2,850 in / 250 out) | ₹0.0339 | ₹0.0390 |
| generation call (1,514 in / 450 out) | ₹0.0244 | ₹0.0335 |
| **per query (both calls)** | **₹0.0583** | **₹0.0725** |
| **× 44 benchmark cases** | **₹2.57** | **₹3.19** |

Reference point: the frozen baseline's **generation stage alone** measured
₹0.037/call → ₹1.63 for 44 cases. Adding a second call is not free: the grading
call costs roughly as much as generation, because it is input-heavy and the
context is large.

### Cached input is the number that matters for verify→repair

Re-sending a 2,850-token context on a repair pass:

| Muse Spark 1.2 | ₹0.00057 |
| GPT-4.1 nano | ₹0.00721 |

12.6× apart. Any two-pass design (verify→repair, corrective merge, re-judging)
re-sends substantially the same context, so **cached tier is the deciding
metric**, not headline input price.

## Why this is on the list: the correlated-error problem

All five production stages currently run **one** model,
`aicredits:openai/gpt-4o-mini` (`policy.py:26`). The DOC_GRADING stage that
decides CORRECT / AMBIGUOUS / INCORRECT and therefore gates refusal uses the same
weights as the FINAL stage that writes the answer.

It is **not** self-grading — the grading prompt is `{question, chunks}`
(`graph.py:511`), never the answer, and runs before generation. The problem is
**correlated error**: one representation failing to read a paraphrase as support
will both (a) drop the chunk at grading and (b) fail to state the fact at
generation. Measured on the frozen run, **13 of 28 judged-missing facts had no
gold anchor in the context at all** — dropped by grading, not ignored by the
generator.

A second model for grading would break that shared representation.

## Blocking caveat before any swap

The frozen baseline (**0.5682** full-fact coverage / **0.6932** CRAG,
`EVALUATION.md` §0.2) was produced with 4o-mini as the DOC_GRADING stage.
**Changing the grader changes the instrument, so that baseline stops being
comparable.** A swap requires re-running the production arm to establish a new
reference before any of these numbers can be read as an improvement or a
regression. Budget that re-baseline first; treat it as the cost of the
experiment, not an afterthought.

Second caveat: routing to `meta/...` or `openai/...` style ids requires a
provider that serves them. `model_router.py` currently has no such provider
registered (groq, mistralai, nvidia, morph, opencode, aicredits), and the
mistral/morph entries are dead under the pinned policy. Adding one is a
non-trivial change, not a `WORKFLOW_POLICY` string edit.