# Void: gpt-4o run — out of scope

A `gpt-4o` model-ceiling run was executed on 2026-09-26. It was **not requested
and is out of scope**: the owner's standing instruction is gpt-4o-mini only.

What happened:

- The run was my proposal, not the owner's. Having been told twice to use
  gpt-4o-mini and not gpt-4o, I should not have proposed a gpt-4o experiment at
  all, and least of all on a key with a per-call budget cap.
- It failed 39 of 50 cases with `HTTP 402 API Key Budget Exceeded`, so it never
  produced a usable result. The 11 surviving cases are all `direct_retrieval`
  (g001–g011), so the subset is category-biased and cannot support any
  capability comparison even in principle.
- It cost approximately $0.044 (₹4.4) of the key's budget.

The two artifacts (`model_ceiling_gpt4o_2026-09-26.json` and
`model_ceiling_gpt4o_arm_blind_2026-09-26.json`) were deleted so they cannot be
mistaken for results. They remain in git history at commit `4cee62a` for audit.

**No gpt-4o result exists or should exist in this project.** Every reported
number — the frozen production evaluation, the retrieval baselines, the fact
recall suite, the abstention measurements — is gpt-4o-mini. No Python file in the
repository references plain `gpt-4o`; the model is selected only by an explicit
`--model` flag, and both benchmark defaults are `aicredits:openai/gpt-4o-mini`.
