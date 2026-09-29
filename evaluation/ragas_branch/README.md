# RAGAS branch — isolated

Deliberately separate from `evaluation/results/`. Nothing on the main track reads
anything in this directory, and nothing here reads or writes shared evaluation
artifacts or config beyond *reading* frozen benchmark inputs.

## Why this exists

RAGAS integration is an experiment on one borrowed metric, not a dependency of
the evaluation harness. Keeping its outputs apart is what stops a WIP metric from
being mistaken for a current result — the exact stale-artifact confusion this
project has been eliminating.

## Status: BLOCKED, ₹0 spent

`answer_relevancy` is the only RAGAS metric worth adopting, and it is unmeasured.
Blocker is async-client detection through RAGAS's instructor layer:

1. `BaseRagasLLM` subclass — rejected, collections metrics validate for `InstructorLLM`
2. `LangchainEmbeddingsWrapper` — rejected for the same reason; `LocalModernEmbeddings` over the project's own `HuggingFaceEmbeddings` is **accepted** and keeps embeddings free and offline
3. `llm_factory` + raw client — fails, `llm_factory` does not apply instructor's structured-output patch to a pre-built client
4. `instructor.from_openai` + `llm_factory` — fails, factory infers async from the client *type* and the instructor wrapper is no longer an `AsyncOpenAI`
5. `InstructorLLM(..., is_async=True)` — unwraps the client again, back to (3)

Usage metering by wrapping `create()` was abandoned: instructor patches that method
and calls it synchronously, so a wrapper returns a coroutine where a
`ChatCompletion` is expected. Cost is capped by call count instead.

**All 264 calls raised `TypeError` inside the client wrapper before any HTTP
request was issued. Spend: ₹0.**

## Next step, narrow

Get the client through `llm_factory` in a form ragas recognises as async — most
likely by checking what its `adapter` parameter accepts, or by upgrading past
0.4.3, where the collections validation is known to be looser.

## Files

| File | Role |
|---|---|
| `ragas_llm_adapter.py` | LLM binding + `LocalModernEmbeddings` (works; the async wrapper does not) |
| `run_ragas_relevancy.py` | six configured arms, locked-metric comparison, call-count ceiling |
| `ragas_dataset_2026-09-26.json` | `EvaluationDataset` for two arms, chunk-aligned |
| `ragas_answer_relevancy_2026-09-27.json` | empty — the run produced no scores |

Both scripts currently live in `evaluation/suite/` for import convenience. If this
branch ever merges, move them to `evaluation/ragas_branch/` first so the shared
harness surface does not carry a blocked experiment.

## Metric verdicts (decided, not pending)

| RAGAS metric | Verdict |
|---|---|
| `answer_relevancy` | adopt — the one genuine gap: nothing measures whether the answer addresses the *question* |
| `context_precision` | **declined on cost** — ~₹4.70 via an LLM; measures what deterministic R@10/MRR already measures, better and free |
| `context_recall` | not supported — RAGAS wants gold *contexts*; this project holds gold *anchors* (chunk ids + pages) |
| `faithfulness` | **declined as a downgrade** — RAGAS self-decomposes claims with no gold facts; we judge 123 adjudicated facts |
